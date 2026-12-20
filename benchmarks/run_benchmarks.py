#!/usr/bin/env python3
"""Benchmark runner for the Arabic AI Research Platform.

Aggregates, in one reproducible pass:

* **retrieval / RAG** — Recall@1, Recall@3, MRR, keyword-F1 and abstention
  accuracy for the keyword, TF-IDF and BM25 systems on the demo QA set;
* **dialect** — accuracy of the built-in lexicon heuristic on the labelled
  demo documents (and of the sibling Naive-Bayes classifier when present);
* **OCR** — exact-match rate and character accuracy of post-correction on
  synthetic corrupted/expected pairs, before vs. after correction;
* **speech** — aggregate WER/CER over synthetic reference/hypothesis pairs
  (metric-code demonstration; no ASR model is bundled);
* **timing** — ms/op for corpus stats, dialect, RAG, OCR and evaluation.

Outputs ``results.json`` (full detail) and ``results.md`` (summary table).

Honest scope: every dataset here is a tiny hand-written *demo* set.  These
numbers verify that the plumbing works and let researchers compare their
own plugged-in systems on identical inputs; they are **not** comparable to
published Arabic NLP benchmarks and support no state-of-the-art claim.
No foundation model is trained anywhere in this platform.

Usage:
    python3 benchmarks/run_benchmarks.py [--out DIR] [--iterations N]
                                         [--json-only] [--quiet]
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

# Make the src/ layout importable without installation.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from arabic_ai import cli  # noqa: E402  (path setup above)


# ---------------------------------------------------------------------------
# Individual benchmark sections
# ---------------------------------------------------------------------------

def bench_retrieval_rag() -> dict[str, Any]:
    """Per-system retrieval + RAG metrics on the demo QA set."""
    evaluation = cli.evaluate_all()
    return {
        "dataset": cli.DEMO_LABEL,
        "questions": len(cli.DEMO_QA),
        "leaderboard": evaluation["leaderboard"],
        "note": evaluation["note"],
    }


def bench_dialect() -> dict[str, Any]:
    """Dialect accuracy on the labelled demo documents.

    The built-in heuristic is always measured; the sibling classifier
    (``arabic_ai.dialect``) is measured too when it can be imported.
    Documents labelled ``msa`` are included — a heuristic that never says
    "msa" should be visible in the numbers, not hidden.
    """
    labelled = [d for d in cli.DEMO_CORPUS if d.get("dialect")]
    rows: list[dict[str, Any]] = []
    correct = 0
    for doc in labelled:
        result = cli.detect_dialect(doc["text"], use_adapter=False)
        ok = result["dialect"] == doc["dialect"]
        correct += 1 if ok else 0
        rows.append({"id": doc["id"], "gold": doc["dialect"],
                     "predicted": result["dialect"],
                     "confidence": result["confidence"], "correct": ok})
    section: dict[str, Any] = {
        "dataset": cli.DEMO_LABEL,
        "documents": len(labelled),
        "builtin_heuristic": {
            "accuracy": round(correct / len(labelled), 4) if labelled else 0.0,
            "correct": correct,
            "rows": rows,
        },
    }
    # Sibling classifier, when available, on the same documents.
    module, name, _err = cli._import_sibling("dialect")
    identify = getattr(module, "identify_dialect", None) if module else None
    if callable(identify):
        sib_correct = 0
        sib_rows = []
        for doc in labelled:
            try:
                pred = identify(doc["text"])
                label = getattr(pred, "dialect", None) or str(pred)
            except Exception as exc:  # sibling failure must not kill the run
                label = f"error: {type(exc).__name__}"
            ok = label == doc["dialect"]
            sib_correct += 1 if ok else 0
            sib_rows.append({"id": doc["id"], "gold": doc["dialect"],
                             "predicted": label, "correct": ok})
        section["sibling_classifier"] = {
            "module": name,
            "accuracy": round(sib_correct / len(labelled), 4) if labelled else 0.0,
            "correct": sib_correct,
            "rows": sib_rows,
            "note": "Trained on its own bundled demo examples; the demo "
                    "documents here are not its training set, but both are "
                    "tiny hand-written sets — treat as a smoke test.",
        }
    return section


def bench_ocr() -> dict[str, Any]:
    """OCR post-correction: exact match + CER before vs. after."""
    rows: list[dict[str, Any]] = []
    exact_before = exact_after = 0
    cer_before = cer_after = 0.0
    for corrupted, expected in cli.DEMO_OCR_PAIRS:
        result = cli.ocr_correct(corrupted, use_adapter=False)
        corrected = result["corrected"]
        before = cli.char_error_rate(expected, corrupted)["cer"]
        after = cli.char_error_rate(expected, corrected)["cer"]
        exact_before += 1 if corrupted == expected else 0
        exact_after += 1 if corrected == expected else 0
        cer_before += before
        cer_after += after
        rows.append({"corrupted": corrupted, "expected": expected,
                     "corrected": corrected,
                     "exact": corrected == expected,
                     "cer_before": before, "cer_after": after,
                     "corrections": len(result["corrections"])})
    n = max(len(cli.DEMO_OCR_PAIRS), 1)
    return {
        "dataset": cli.DEMO_LABEL,
        "pairs": len(cli.DEMO_OCR_PAIRS),
        "engine": "built-in demo dictionary corrector",
        "exact_match_before": round(exact_before / n, 4),
        "exact_match_after": round(exact_after / n, 4),
        "mean_cer_before": round(cer_before / n, 4),
        "mean_cer_after": round(cer_after / n, 4),
        "rows": rows,
    }


def bench_speech() -> dict[str, Any]:
    """Aggregate WER/CER over the synthetic demo speech pairs."""
    metrics = cli.speech_demo_metrics()
    section = {k: metrics[k] for k in
               ("dataset", "pairs", "wer", "cer", "note")}
    # Cross-check with the sibling speech_eval module when present: the two
    # independent implementations should agree on the same pairs.
    module, name, _err = cli._import_sibling("speech")
    corpus_wer = getattr(module, "corpus_wer", None) if module else None
    if callable(corpus_wer):
        try:
            raw = corpus_wer(cli.DEMO_SPEECH_PAIRS)
            value = raw.get("micro", raw.get("wer")) if isinstance(raw, dict) else raw
            section["sibling_check"] = {
                "module": name,
                "corpus_wer": round(float(value), 4),
                "note": "Independent sibling implementation on identical "
                        "pairs; small differences can come from different "
                        "normalization choices.",
            }
        except Exception as exc:
            section["sibling_check"] = {"module": name,
                                        "error": f"{type(exc).__name__}: {exc}"}
    return section


def bench_corpus() -> dict[str, Any]:
    """Corpus statistics snapshot (built-in engine, deterministic)."""
    stats = cli.corpus_stats(cli.DEMO_CORPUS)
    return {k: stats[k] for k in (
        "dataset", "documents", "tokens", "types", "type_token_ratio",
        "avg_tokens_per_document", "dialects", "domains")}


def collect_results(iterations: int = 30) -> dict[str, Any]:
    """Run every section and assemble the full results document."""
    started = time.perf_counter()
    results: dict[str, Any] = {
        "platform": "arabic-ai-research",
        "version": cli.VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "scope": (
            "Research platform on tiny hand-written demo datasets. "
            "No foundation model is trained; numbers are smoke-test / "
            "regression signals, not published-benchmark results."
        ),
        "modules": cli.module_status()["areas"],
        "corpus": bench_corpus(),
        "retrieval_rag": bench_retrieval_rag(),
        "dialect": bench_dialect(),
        "ocr": bench_ocr(),
        "speech": bench_speech(),
        "timing": cli.run_benchmarks(iterations),
    }
    results["wall_seconds"] = round(time.perf_counter() - started, 3)
    return results


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def render_markdown(results: dict[str, Any]) -> str:
    """Render the headline numbers as a Markdown table document."""
    lines: list[str] = []
    lines.append("# Arabic AI Research Platform — benchmark results")
    lines.append("")
    lines.append(f"- Generated: `{results['generated_at']}` "
                 f"(Python {results['environment']['python']})")
    lines.append(f"- Scope: {results['scope']}")
    lines.append(f"- Wall time: {results['wall_seconds']} s")
    lines.append("")
    corpus = results["corpus"]
    lines.append("## Corpus (demo)")
    lines.append("")
    lines.append(f"{corpus['documents']} documents, {corpus['tokens']} tokens, "
                 f"{corpus['types']} types, TTR {corpus['type_token_ratio']}, "
                 f"avg {corpus['avg_tokens_per_document']} tokens/doc.")
    lines.append("")
    lines.append("## Retrieval / RAG leaderboard (demo QA set)")
    lines.append("")
    lines.append("| system | Recall@1 | Recall@3 | MRR | keyword F1 | abstention acc |")
    lines.append("|---|---|---|---|---|---|")
    for row in results["retrieval_rag"]["leaderboard"]:
        lines.append(
            f"| {row['system']} | {row['recall_at_1']:.3f} | "
            f"{row['recall_at_3']:.3f} | {row['mrr']:.3f} | "
            f"{row['keyword_f1']:.3f} | "
            f"{(row['abstention_accuracy'] or 0):.3f} |")
    lines.append("")
    lines.append(f"_{results['retrieval_rag']['note']}_")
    lines.append("")
    dialect = results["dialect"]
    lines.append("## Dialect identification (labelled demo documents)")
    lines.append("")
    lines.append("| engine | accuracy | correct / total |")
    lines.append("|---|---|---|")
    heur = dialect["builtin_heuristic"]
    lines.append(f"| built-in lexicon heuristic | {heur['accuracy']:.3f} | "
                 f"{heur['correct']} / {dialect['documents']} |")
    if "sibling_classifier" in dialect:
        sib = dialect["sibling_classifier"]
        lines.append(f"| sibling `{sib['module']}` | {sib['accuracy']:.3f} | "
                     f"{sib['correct']} / {dialect['documents']} |")
    lines.append("")
    ocr = results["ocr"]
    lines.append("## OCR post-correction (synthetic demo pairs)")
    lines.append("")
    lines.append("| metric | before | after |")
    lines.append("|---|---|---|")
    lines.append(f"| exact match | {ocr['exact_match_before']:.3f} | "
                 f"{ocr['exact_match_after']:.3f} |")
    lines.append(f"| mean CER | {ocr['mean_cer_before']:.3f} | "
                 f"{ocr['mean_cer_after']:.3f} |")
    lines.append("")
    speech = results["speech"]
    lines.append("## Speech metrics (synthetic demo pairs, no ASR model)")
    lines.append("")
    lines.append(f"- Pairs: {speech['pairs']}  ·  WER: {speech['wer']:.3f}  ·  "
                 f"CER: {speech['cer']:.3f}")
    if "sibling_check" in speech and "corpus_wer" in speech["sibling_check"]:
        check = speech["sibling_check"]
        lines.append(f"- Sibling `{check['module']}` corpus WER on the same "
                     f"pairs: {check['corpus_wer']:.3f}")
    lines.append(f"- _{speech['note']}_")
    lines.append("")
    lines.append("## Timing (demo engines)")
    lines.append("")
    lines.append("| operation | ms/op | ops/s | iterations |")
    lines.append("|---|---|---|---|")
    for name, row in results["timing"].items():
        if isinstance(row, dict) and "ms_per_op" in row:
            lines.append(f"| {name} | {row['ms_per_op']:.3f} | "
                         f"{row['ops_per_second']} | {row['iterations']} |")
    lines.append("")
    lines.append("## Sibling modules")
    lines.append("")
    lines.append("| area | module |")
    lines.append("|---|---|")
    for area, info in results["modules"].items():
        state = f"`{info['module']}`" if info["available"] \
            else "missing — demo fallback"
        lines.append(f"| {area} | {state} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_benchmarks",
        description="Run all demo benchmarks; write results.json + results.md")
    parser.add_argument("--out", metavar="DIR",
                        default=str(Path(__file__).resolve().parent),
                        help="output directory (default: benchmarks/)")
    parser.add_argument("--iterations", type=int, default=30,
                        help="timing iterations per operation (default 30)")
    parser.add_argument("--json-only", action="store_true",
                        help="write only results.json")
    parser.add_argument("--quiet", action="store_true",
                        help="do not print the Markdown summary")
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")

    results = collect_results(args.iterations)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    written = [str(json_path)]
    markdown = render_markdown(results)
    if not args.json_only:
        md_path = out_dir / "results.md"
        md_path.write_text(markdown, encoding="utf-8")
        written.append(str(md_path))
    if not args.quiet:
        print(markdown)
    print("wrote: " + ", ".join(written), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
