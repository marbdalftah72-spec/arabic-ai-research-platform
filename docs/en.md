# Arabic AI Research Platform — Documentation (English)

## 1. What this is, and what it is not

This project is a **research workbench** for Arabic natural-language
processing, written in pure Python (standard library only) with a static
web dashboard. It exists so that Arabic-NLP ideas — corpus handling,
dialect identification, retrieval, extractive question answering,
evaluation, OCR post-correction, speech metrics — can be prototyped,
measured and compared behind stable interfaces.

It is **not**:

- a foundation model, and it does not train one;
- a production system (no serving hardening, no auth, no scaling story);
- a source of benchmark claims. All bundled data is tiny and
  hand-written; every number the tools print is labelled with the demo
  dataset it came from. Treat results as smoke tests and regression
  signals. To make a real claim you must plug in a real, documented
  dataset, keep train/test separation, and report dataset size and
  provenance — the evaluation code is built to make that easy, but the
  demo numbers themselves prove nothing about the wider world.

## 2. Components

### 2.1 Command-line interface (`src/arabic_ai/cli.py`)

Run as `PYTHONPATH=src python3 -m arabic_ai <command>`. Commands:

| Command | Purpose | Key options |
|---|---|---|
| `corpus stats` | Documents, tokens, types, TTR, length and dialect/domain distributions, top terms | `--corpus FILE`, `--json` |
| `dialect TEXT` | Classify MSA / Egyptian / Levantine / Gulf / Maghrebi / Iraqi with confidence, scores and evidence | `--file FILE`, `--json` |
| `rag ask QUESTION` | Retrieve passages (keyword / TF-IDF / BM25) and answer extractively with `[doc-id]` citations; abstains when evidence is weak | `--system`, `--top-k`, `--corpus FILE`, `--json` |
| `eval run` | Leaderboard over the three retrieval systems on the demo QA set: Recall@1/@3, MRR, keyword F1, abstention accuracy | `--system all\|keyword\|tfidf\|bm25`, `--corpus FILE`, `--json` |
| `ocr correct TEXT` | Post-correct common Arabic OCR errors (ة/ه, ى/ي, hamza forms), explaining each change | `--file FILE`, `--json` |
| `bench` | Time corpus stats, dialect, RAG per system, OCR and evaluation | `--iterations N`, `--json` |
| `modules` | Report which sibling research modules were found | `--json` |
| `serve` | Serve the static dashboard locally | `--host`, `--port` |

Human output is bilingual (Arabic + English labels); `--json` gives the
same content machine-readably, including an `engine` field naming what
actually produced the result and a `dataset` field naming the data.

User corpora: `.jsonl` or `.json` records with a `text` field (optional
`id`, `title`, `dialect`, `domain`, `keywords`), or `.txt` split into
documents by blank lines.

### 2.2 Built-in demo engines

`cli.py` is self-contained. If no sibling module is available it still
provides:

- **Normalization/tokenization** — diacritic and tatweel removal, alef
  unification, optional ة→ه / ى→ي folding for indexing (lossy, opt-in).
- **Corpus statistics** over an 18-document hand-written demo corpus
  (13 MSA documents across NLP topics, one everyday-speech document per
  dialect).
- **Dialect heuristic** — transparent per-dialect marker lexicons with
  weights; returns scores and the exact marker words that fired, and
  `unknown` rather than a forced guess when nothing fires. On the
  labelled demo documents it scores 10/18 — the MSA documents are the
  hard part for a marker lexicon, which is precisely why the sibling
  Naive-Bayes classifier exists. The benchmark prints both numbers.
- **Retrieval** — keyword overlap, TF-IDF cosine and BM25, sharing one
  tokenizer/stopword list so comparisons are apples-to-apples.
- **Extractive RAG** — best-sentence selection from the top passages,
  citations, and abstention below an evidence threshold. No generative
  model is involved; the answer text always comes from the corpus.
- **Evaluation** — a 16-question demo QA set (14 answerable with gold
  document + expected keywords, 2 deliberately unanswerable).
- **OCR correction** — dictionary fixes for known confusions plus a
  conservative unique-confusable-letter pass that prefers silence over a
  wrong guess.
- **Speech metrics** — WER/CER with substitution/deletion/insertion
  breakdown via Levenshtein alignment, over synthetic demo pairs. No
  ASR model is bundled; these tools evaluate external systems.

### 2.3 Sibling modules and graceful adapters

The package contains focused research modules (`corpus`, `dialect`,
`rag`, `retrieval`, `embeddings`, `chunking`, `morphology`,
`normalize`, `tokenize`, `sentiment`, `finetune_data`, `eval_harness`,
`metrics`, `ocr_correct`, `speech_eval`). The CLI imports them
*gracefully*: each area is probed through a small adapter that validates
the result shape; any failure falls back to the demo engine. In
practice, with all modules present:

- `corpus stats` uses `corpus.corpus_stats` (its own labelled demo set);
- `dialect` uses `dialect.identify_dialect` (Naive Bayes over word/char
  features + marker prior, trained on bundled demo examples);
- `rag ask` (default TF-IDF, demo corpus) uses
  `rag.load_bundled_engine().ask` over `data/rag_docs.jsonl`;
- `ocr correct` uses `ocr_correct.correct_with_report`
  (lexicon + bigram beam search);
- the benchmark runner cross-checks speech WER against
  `speech_eval.corpus_wer` and dialect accuracy against the sibling
  classifier.

`eval run` deliberately always measures the three built-in retrieval
systems on the CLI demo QA set, so the leaderboard is comparable across
machines regardless of which sibling modules happen to be installed.

### 2.4 Dashboard (`web/`)

Static `index.html` / `app.js` / `styles.css`; open the file or use
`serve`. Arabic RTL by default, English LTR toggle, dark theme, six
tabs (corpus, dialects, RAG, leaderboard, OCR, speech), canvas bar
charts and an SVG donut drawn from embedded data, and interactive
mini-engines (dialect, RAG, OCR, WER/CER) mirroring the Python logic.
Embedded numbers are the measured demo results, labelled as such. No
network calls, no external fonts or libraries.

### 2.5 Benchmark runner (`benchmarks/run_benchmarks.py`)

Aggregates corpus statistics, retrieval/RAG leaderboard, dialect
accuracy (heuristic and sibling), OCR exact-match/CER before vs. after,
speech WER/CER (with sibling cross-check), timings and module status
into `results.json` (full detail) and `results.md` (tables). Options:
`--out DIR`, `--iterations N`, `--json-only`, `--quiet`.

## 3. Metrics reference

- **Recall@k** — fraction of answerable questions whose gold document
  is in the top k retrieved passages.
- **MRR** — mean reciprocal rank of the first correct passage.
- **Keyword F1** — F1 between extractive-answer content tokens and the
  expected answer keywords (substring-tolerant for Arabic clitics).
- **Abstention accuracy** — fraction of unanswerable questions the
  system correctly refused.
- **WER / CER** — (substitutions + deletions + insertions) / reference
  units, at word and character level. CER does not fold ة/ه or ى/ي by
  default, because those are exactly the errors OCR/ASR evaluation must
  see; pass `fold=True` for a lenient variant.
- **TTR** — type-token ratio of the corpus.

## 4. Extending the platform

- **Your own corpus**: pass `--corpus` to `corpus stats`, `rag ask` or
  `eval run`. For evaluation on your data, build a QA list in the
  `DEMO_QA` shape (`q`, `gold`, `keywords`) and call
  `cli.evaluate_system(system, qa, docs)` from Python.
- **Your own engine**: implement the sibling-module function shapes the
  adapters probe (e.g. `identify_dialect(text)` returning an object
  with `as_dict()`, `correct_with_report(text)` returning
  `(corrected, report)`, `load_bundled_engine().ask(question)`), or call
  the `cli` functions directly — they are importable and typed.
- **Real datasets/models**: keep the measurement interfaces, replace
  the data, and document provenance, size, licence and train/test
  separation in your results. Do not carry demo numbers into claims.

## 5. Limitations

- Demo datasets are tiny; confidence values (dialect, retrieval scores)
  are heuristic, not calibrated probabilities.
- The dialect heuristic and OCR dictionary cover common cases only;
  they will miss or mishandle real-world text.
- Extractive RAG can only quote the corpus; it cannot synthesize,
  reason across documents, or answer in a different language than the
  source sentences (English questions retrieve via keyword fields but
  the quoted evidence remains Arabic).
- Timing numbers depend heavily on machine load; use them for relative
  comparison on one machine, not as absolute performance claims.
