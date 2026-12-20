"""Corpus loading, cleaning, statistics and splitting (pure stdlib).

Honest scope
------------
Student-research plumbing for Arabic corpora: load ``.txt`` / ``.jsonl`` /
``.json`` / ``.csv``, deduplicate (exact on the canonical form, near via
word-shingle Jaccard), filter low-quality documents, compute descriptive
statistics (tokens, types, type-token ratio, hapax, a log-log Zipf fit),
make stratified train/dev/test splits, and export JSONL.

The bundled :data:`DEMO_CORPUS` is a tiny hand-written set of sentences,
labelled as demo data everywhere it surfaces.  It exists so the platform
runs end-to-end without downloads; it is *not* a benchmark corpus and no
statistic computed on it should be quoted as a finding about Arabic.

Near-deduplication is O(n^2) in the worst case; an inverted index over
shingles prunes pairs that share no shingle, which keeps it practical for
the corpus sizes a student project handles (thousands of documents).
Production corpora would use MinHash/LSH — noted, not implemented.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .normalize import arabic_ratio, canonical_form, count_diacritics, normalize
from .tokenize import split_sentences, word_tokenize

__all__ = [
    "Document",
    "DEMO_LABEL",
    "DEMO_CORPUS",
    "demo_corpus",
    "coerce_document",
    "load_txt",
    "load_jsonl",
    "load_json",
    "load_csv",
    "load_corpus",
    "export_jsonl",
    "write_jsonl",
    "export_csv",
    "shingles",
    "jaccard",
    "dedupe_exact",
    "near_duplicate_pairs",
    "dedupe_near",
    "deduplicate",
    "QualityConfig",
    "assess_quality",
    "filter_quality",
    "quality_report",
    "clean_corpus",
    "token_frequency",
    "type_token_ratio",
    "zipf_fit",
    "label_distribution",
    "corpus_stats",
    "stats",
    "summarize",
    "stratified_split",
    "train_test_split_stratified",
]

DEMO_LABEL = "demo dataset (tiny, hand-written; not a benchmark corpus)"

DocLike = "Document | Mapping[str, Any] | str"


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------


@dataclass
class Document:
    """One corpus document.  ``label`` doubles as dialect/domain/class."""

    id: str
    text: str
    label: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("Document.text must be str")
        self.id = str(self.id)

    @property
    def tokens(self) -> list[str]:
        return word_tokenize(self.text)

    @property
    def dialect(self) -> str:
        return str(self.metadata.get("dialect") or self.label or "unknown")

    @property
    def domain(self) -> str:
        return str(self.metadata.get("domain") or "unknown")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"id": self.id, "text": self.text}
        if self.label is not None:
            data["label"] = self.label
        if self.source is not None:
            data["source"] = self.source
        if self.metadata:
            data["metadata"] = dict(self.metadata)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_id: str = "doc") -> "Document":
        if "text" not in data:
            raise ValueError("document record has no 'text' field")
        metadata = dict(data.get("metadata") or {})
        # Promote common sibling-module fields into metadata so nothing is
        # lost when other platform modules hand us their record shape.
        for key in ("dialect", "domain", "title", "keywords"):
            if key in data and key not in metadata:
                metadata[key] = data[key]
        label = data.get("label") or data.get("dialect") or data.get("domain")
        return cls(
            id=str(data.get("id") or default_id),
            text=str(data["text"]),
            label=str(label) if label is not None else None,
            source=str(data["source"]) if data.get("source") else None,
            metadata=metadata,
        )


def coerce_document(item: Any, *, default_id: str = "doc") -> Document:
    """Accept a Document, a mapping with ``text``, or a bare string."""
    if isinstance(item, Document):
        return item
    if isinstance(item, str):
        return Document(id=default_id, text=item)
    if isinstance(item, Mapping):
        return Document.from_dict(item, default_id=default_id)
    raise TypeError(f"cannot coerce {type(item).__name__} to Document")


def _coerce_all(docs: Iterable[Any]) -> list[Document]:
    return [
        coerce_document(d, default_id=f"doc-{i:04d}")
        for i, d in enumerate(docs, 1)
    ]


# ---------------------------------------------------------------------------
# Demo corpus (labelled; hand-written; not a benchmark)
# ---------------------------------------------------------------------------

_DEMO_ROWS: tuple[tuple[str, str, str], ...] = (
    ("demo-01", "msa", "اللغة العربية لغة غنية بالمفردات والتراكيب، ويتحدث بها مئات الملايين حول العالم."),
    ("demo-02", "msa", "يدرس الطالب الذكاء الاصطناعي في الجامعة، ويبني نماذج لمعالجة اللغة الطبيعية."),
    ("demo-03", "egyptian", "إزيك عامل إيه النهارده؟ أنا رايح الجامعة بدري عشان عندي محاضرة مهمة."),
    ("demo-04", "egyptian", "الأكل المصري مشهور، والكشري والفول والطعمية من أشهر الأطباق الشعبية."),
    ("demo-05", "levantine", "شو أخبارك اليوم؟ بدي روح عالسوق اشتري خضرة وفواكه طازجة."),
    ("demo-06", "gulf", "شلونك اليوم؟ الجو حار وايد، بس بنروح البحر بعد العصر إن شاء الله."),
    ("demo-07", "msa", "تطورت نماذج اللغة الكبيرة بسرعة، وأصبحت قادرة على الترجمة والتلخيص والإجابة عن الأسئلة."),
    ("demo-08", "msa", "تحتاج معالجة العربية إلى التعامل مع التشكيل والهمزات والتاء المربوطة والألف المقصورة."),
    ("demo-09", "egyptian", "العربية الفصحى بتتدرس في المدارس، بس الناس بتتكلم بالعامية في حياتها اليومية."),
    ("demo-10", "msa", "جمع الباحث مدونة نصية من المقالات والكتب، ثم نظفها وأزال النصوص المكررة منها."),
    ("demo-11", "levantine", "القهوة العربية إلها طقوس خاصة، وبتتقدم للضيوف مع التمر والحلويات."),
    ("demo-12", "msa", "يقاس أداء النموذج بالدقة والاستدعاء، ويقارن دائما بخط أساس بسيط قبل ادعاء أي تقدم."),
)

DEMO_CORPUS: list[Document] = [
    Document(
        id=doc_id,
        text=text,
        label=dialect,
        source=DEMO_LABEL,
        metadata={"dialect": dialect, "domain": "demo", "dataset": DEMO_LABEL},
    )
    for doc_id, dialect, text in _DEMO_ROWS
]


def demo_corpus() -> list[Document]:
    """Fresh copies of the labelled demo documents."""
    return [
        Document(d.id, d.text, d.label, d.source, dict(d.metadata))
        for d in DEMO_CORPUS
    ]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_txt(path: str | Path, *, split: str = "paragraph") -> list[Document]:
    """Load a text file; ``split`` is paragraph | line | document."""
    raw = Path(path).read_text(encoding="utf-8")
    if split == "paragraph":
        chunks = [c.strip() for c in re.split(r"\n\s*\n", raw) if c.strip()]
    elif split == "line":
        chunks = [line.strip() for line in raw.splitlines() if line.strip()]
    elif split == "document":
        chunks = [raw.strip()] if raw.strip() else []
    else:
        raise ValueError(f"unknown split mode: {split!r}")
    stem = Path(path).stem
    return [
        Document(id=f"{stem}-{i:04d}", text=chunk, source=str(path))
        for i, chunk in enumerate(chunks, 1)
    ]


def load_jsonl(path: str | Path) -> list[Document]:
    """Load JSON Lines; each line is ``{"text": ..., "label": ...}`` or a str."""
    docs: list[Document] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            try:
                docs.append(
                    coerce_document(record, default_id=f"doc-{len(docs) + 1:04d}")
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return docs


def load_json(path: str | Path) -> list[Document]:
    """Load a JSON list of records (or ``{"documents": [...]}``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = data.get("documents", []) if isinstance(data, dict) else data
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a JSON list of documents")
    return [
        coerce_document(rec, default_id=f"doc-{i:04d}")
        for i, rec in enumerate(records, 1)
    ]


def load_csv(
    path: str | Path,
    *,
    text_column: str = "text",
    label_column: str | None = "label",
    id_column: str | None = "id",
) -> list[Document]:
    """Load a CSV with a text column (extra columns become metadata)."""
    docs: list[Document] = []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or text_column not in reader.fieldnames:
            raise ValueError(
                f"{path}: CSV has no {text_column!r} column "
                f"(found: {reader.fieldnames})"
            )
        for i, row in enumerate(reader, 1):
            text = (row.get(text_column) or "").strip()
            if not text:
                continue
            metadata = {
                k: v
                for k, v in row.items()
                if k not in (text_column, label_column, id_column) and v
            }
            docs.append(
                Document(
                    id=str(row.get(id_column) or f"doc-{i:04d}")
                    if id_column
                    else f"doc-{i:04d}",
                    text=text,
                    label=(row.get(label_column) or None) if label_column else None,
                    source=str(path),
                    metadata=metadata,
                )
            )
    return docs


_LOADERS: dict[str, Callable[..., list[Document]]] = {
    ".txt": load_txt,
    ".md": load_txt,
    ".jsonl": load_jsonl,
    ".ndjson": load_jsonl,
    ".json": load_json,
    ".csv": load_csv,
}


def load_corpus(path: str | Path | None = None, **kwargs: Any) -> list[Document]:
    """Load a corpus by file extension; ``None`` returns the demo corpus.

    Supported: ``.txt``/``.md`` (paragraphs), ``.jsonl``, ``.json``, ``.csv``.
    Extra keyword arguments are forwarded to the format loader.
    """
    if path is None:
        return demo_corpus()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"corpus file not found: {path}")
    loader = _LOADERS.get(p.suffix.lower())
    if loader is None:
        raise ValueError(
            f"unsupported corpus format {p.suffix!r}; "
            f"use one of {sorted(_LOADERS)}"
        )
    docs = loader(p, **kwargs)
    if not docs:
        raise ValueError(f"no documents found in corpus file: {path}")
    return docs


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_jsonl(docs: Iterable[Any], path: str | Path) -> Path:
    """Write documents as JSON Lines (UTF-8, Arabic unescaped)."""
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for doc in _coerce_all(docs):
            fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    return path


write_jsonl = export_jsonl


def export_csv(docs: Iterable[Any], path: str | Path) -> Path:
    """Write documents as CSV with id/text/label/source columns."""
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "text", "label", "source"])
        for doc in _coerce_all(docs):
            writer.writerow([doc.id, doc.text, doc.label or "", doc.source or ""])
    return path


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def _canonical_key(text: str) -> str:
    return hashlib.sha1(canonical_form(text).encode("utf-8")).hexdigest()


def dedupe_exact(docs: Iterable[Any]) -> list[Document]:
    """Drop exact duplicates under the canonical form (keep first seen).

    Documents differing only in diacritics, tatweel, alef/ya/ta spellings,
    digit script, punctuation or spacing count as duplicates.
    """
    seen: set[str] = set()
    kept: list[Document] = []
    for doc in _coerce_all(docs):
        key = _canonical_key(doc.text)
        if key not in seen:
            seen.add(key)
            kept.append(doc)
    return kept


def shingles(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """Word n-gram shingle set of the normalized text.

    Documents shorter than ``n`` tokens yield one shingle holding all
    their tokens (empty text yields the empty set).
    """
    if n < 1:
        raise ValueError("shingle size n must be >= 1")
    tokens = word_tokenize(text)
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    """Jaccard similarity; two empty sets are defined as identical (1.0)."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(
    docs: Iterable[Any],
    *,
    threshold: float = 0.8,
    shingle_size: int = 3,
) -> list[tuple[str, str, float]]:
    """All ``(id_a, id_b, jaccard)`` pairs at or above ``threshold``.

    Candidate pairs come from a shingle inverted index, so documents
    sharing no shingle are never compared.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    documents = _coerce_all(docs)
    shingle_sets = [shingles(d.text, shingle_size) for d in documents]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, shingle_set in enumerate(shingle_sets):
        for shingle in shingle_set:
            index[shingle].append(i)
    candidates: set[tuple[int, int]] = set()
    for posting in index.values():
        for x in range(len(posting)):
            for y in range(x + 1, len(posting)):
                candidates.add((posting[x], posting[y]))
    pairs: list[tuple[str, str, float]] = []
    for i, j in sorted(candidates):
        score = jaccard(shingle_sets[i], shingle_sets[j])
        if score >= threshold:
            pairs.append((documents[i].id, documents[j].id, round(score, 6)))
    return pairs


def dedupe_near(
    docs: Iterable[Any],
    *,
    threshold: float = 0.8,
    shingle_size: int = 3,
) -> list[Document]:
    """Greedily drop near-duplicates (shingle Jaccard >= ``threshold``).

    The first document of each near-duplicate cluster is kept; later
    documents similar to any *kept* document are dropped.
    """
    documents = _coerce_all(docs)
    kept: list[Document] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    for doc in documents:
        current = shingles(doc.text, shingle_size)
        if any(
            jaccard(current, other) >= threshold for other in kept_shingles
        ):
            continue
        kept.append(doc)
        kept_shingles.append(current)
    return kept


def deduplicate(
    docs: Iterable[Any],
    *,
    near: bool = True,
    threshold: float = 0.8,
    shingle_size: int = 3,
) -> list[Document]:
    """Exact dedupe, then (optionally) near-dedupe."""
    result = dedupe_exact(docs)
    if near:
        result = dedupe_near(
            result, threshold=threshold, shingle_size=shingle_size
        )
    return result


# ---------------------------------------------------------------------------
# Quality filters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityConfig:
    """Thresholds for :func:`assess_quality`.  ``None`` disables a check."""

    min_tokens: int = 3
    max_tokens: int | None = None
    min_chars: int = 10
    min_arabic_ratio: float = 0.5
    max_digit_ratio: float = 0.5
    max_punctuation_ratio: float = 0.5
    min_alpha_ratio: float = 0.5
    max_repeated_token_ratio: float = 0.6  # spam / boilerplate guard


def assess_quality(
    doc: Any, config: QualityConfig | None = None
) -> tuple[bool, list[str]]:
    """Return ``(ok, reasons)``; ``reasons`` lists every failed check."""
    cfg = config or QualityConfig()
    document = coerce_document(doc)
    text = document.text
    tokens = word_tokenize(text)
    reasons: list[str] = []

    if len(tokens) < cfg.min_tokens:
        reasons.append(f"too_few_tokens:{len(tokens)}<{cfg.min_tokens}")
    if cfg.max_tokens is not None and len(tokens) > cfg.max_tokens:
        reasons.append(f"too_many_tokens:{len(tokens)}>{cfg.max_tokens}")
    if len(text.strip()) < cfg.min_chars:
        reasons.append(f"too_few_chars:{len(text.strip())}<{cfg.min_chars}")
    ratio = arabic_ratio(text)
    if ratio < cfg.min_arabic_ratio:
        reasons.append(f"low_arabic_ratio:{ratio:.2f}<{cfg.min_arabic_ratio}")
    non_space = [ch for ch in text if not ch.isspace()]
    if non_space:
        digit_ratio = sum(ch.isdigit() for ch in non_space) / len(non_space)
        if digit_ratio > cfg.max_digit_ratio:
            reasons.append(f"high_digit_ratio:{digit_ratio:.2f}")
        alpha_ratio = sum(ch.isalpha() for ch in non_space) / len(non_space)
        if alpha_ratio < cfg.min_alpha_ratio:
            reasons.append(f"low_alpha_ratio:{alpha_ratio:.2f}")
        punct_ratio = (
            sum(1 for ch in non_space if not ch.isalnum()) / len(non_space)
        )
        if punct_ratio > cfg.max_punctuation_ratio:
            reasons.append(f"high_punctuation_ratio:{punct_ratio:.2f}")
    if tokens:
        most_common = Counter(tokens).most_common(1)[0][1]
        repeated = most_common / len(tokens)
        if len(tokens) >= 5 and repeated > cfg.max_repeated_token_ratio:
            reasons.append(f"repeated_token_ratio:{repeated:.2f}")
    return (not reasons, reasons)


def filter_quality(
    docs: Iterable[Any], config: QualityConfig | None = None
) -> list[Document]:
    """Keep only documents passing every quality check."""
    return [d for d in _coerce_all(docs) if assess_quality(d, config)[0]]


def quality_report(
    docs: Iterable[Any], config: QualityConfig | None = None
) -> dict[str, Any]:
    """Per-document quality verdicts plus aggregate rejection counts."""
    documents = _coerce_all(docs)
    verdicts = []
    reason_counts: Counter[str] = Counter()
    for doc in documents:
        ok, reasons = assess_quality(doc, config)
        verdicts.append({"id": doc.id, "ok": ok, "reasons": reasons})
        reason_counts.update(r.split(":")[0] for r in reasons)
    passed = sum(1 for v in verdicts if v["ok"])
    return {
        "documents": len(documents),
        "passed": passed,
        "rejected": len(documents) - passed,
        "rejection_reasons": dict(reason_counts),
        "verdicts": verdicts,
    }


def clean_corpus(
    docs: Iterable[Any],
    *,
    quality: QualityConfig | None = None,
    near_threshold: float = 0.8,
) -> tuple[list[Document], dict[str, Any]]:
    """Quality-filter + dedupe pipeline; returns ``(kept, report)``."""
    documents = _coerce_all(docs)
    after_quality = filter_quality(documents, quality)
    after_exact = dedupe_exact(after_quality)
    kept = dedupe_near(after_exact, threshold=near_threshold)
    report = {
        "input": len(documents),
        "after_quality_filter": len(after_quality),
        "after_exact_dedupe": len(after_exact),
        "after_near_dedupe": len(kept),
        "kept": len(kept),
    }
    return kept, report


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def token_frequency(docs: Iterable[Any]) -> Counter[str]:
    """Token counts over the whole corpus (normalized word tokens)."""
    freq: Counter[str] = Counter()
    for doc in _coerce_all(docs):
        freq.update(word_tokenize(doc.text))
    return freq


def type_token_ratio(tokens: Sequence[str]) -> float:
    """Types / tokens for a token sequence (0.0 when empty)."""
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def zipf_fit(freq: Counter[str] | Mapping[str, int]) -> dict[str, float]:
    """Log-log linear fit of rank vs frequency (Zipf's law diagnostic).

    Returns slope (expected near -1 for natural text), intercept and R^2.
    With fewer than two types the fit is undefined and zeros are returned.
    This is a descriptive diagnostic, not evidence for any linguistic claim.
    """
    counts = sorted((c for c in freq.values() if c > 0), reverse=True)
    if len(counts) < 2:
        return {"slope": 0.0, "intercept": 0.0, "r_squared": 0.0, "types": len(counts)}
    xs = [math.log(rank) for rank in range(1, len(counts) + 1)]
    ys = [math.log(c) for c in counts]
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    slope = sxy / sxx if sxx else 0.0
    intercept = mean_y - slope * mean_x
    r_squared = (sxy * sxy) / (sxx * syy) if sxx and syy else 0.0
    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r_squared": round(r_squared, 6),
        "types": n,
    }


def label_distribution(docs: Iterable[Any]) -> dict[str, int]:
    """Document counts per label (``unknown`` when unlabelled)."""
    return dict(
        Counter(d.label or "unknown" for d in _coerce_all(docs))
    )


def corpus_stats(
    docs: Iterable[Any] | None = None,
    *,
    top_k: int = 15,
) -> dict[str, Any]:
    """Descriptive statistics for a corpus (demo corpus when ``docs=None``).

    Sibling CLI code calls ``corpus_stats()`` with no arguments and expects
    a dict; that contract is honoured by falling back to the labelled demo
    corpus rather than raising.
    """
    is_demo = docs is None
    documents = demo_corpus() if is_demo else _coerce_all(docs)
    per_doc_tokens = [word_tokenize(d.text) for d in documents]
    all_tokens = [t for toks in per_doc_tokens for t in toks]
    freq = Counter(all_tokens)
    lengths = [len(t) for t in per_doc_tokens]
    chars = sum(len(d.text) for d in documents)
    diacritics = sum(count_diacritics(d.text) for d in documents)
    sentences = sum(len(split_sentences(d.text)) for d in documents)
    return {
        "dataset": DEMO_LABEL if is_demo else "user-supplied corpus",
        "documents": len(documents),
        "tokens": len(all_tokens),
        "types": len(freq),
        "type_token_ratio": round(type_token_ratio(all_tokens), 6),
        "hapax_legomena": sum(1 for c in freq.values() if c == 1),
        "dis_legomena": sum(1 for c in freq.values() if c == 2),
        "characters": chars,
        "sentences": sentences,
        "avg_tokens_per_document": round(statistics.fmean(lengths), 4)
        if lengths
        else 0.0,
        "median_tokens_per_document": statistics.median(lengths) if lengths else 0,
        "min_tokens": min(lengths) if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "avg_token_length": round(
            statistics.fmean([len(t) for t in all_tokens]), 4
        )
        if all_tokens
        else 0.0,
        "arabic_ratio": round(
            statistics.fmean([arabic_ratio(d.text) for d in documents]), 6
        )
        if documents
        else 0.0,
        "diacritic_ratio": round(diacritics / chars, 6) if chars else 0.0,
        "labels": label_distribution(documents),
        "dialects": dict(Counter(d.dialect for d in documents)),
        "domains": dict(Counter(d.domain for d in documents)),
        "top_terms": [
            {"term": term, "count": count}
            for term, count in freq.most_common(top_k)
        ],
        "zipf": zipf_fit(freq),
    }


stats = corpus_stats
summarize = corpus_stats


# ---------------------------------------------------------------------------
# Stratified splitting
# ---------------------------------------------------------------------------


def stratified_split(
    docs: Iterable[Any],
    *,
    train: float = 0.8,
    dev: float = 0.1,
    test: float = 0.1,
    seed: int = 42,
    label_fn: Callable[[Document], str] | None = None,
) -> dict[str, list[Document]]:
    """Split into train/dev/test preserving label proportions.

    Deterministic for a given ``seed``.  Each label group is shuffled
    independently; counts per split use largest-remainder rounding so the
    parts always sum to the group size.  A singleton label lands in train
    (a class absent from train cannot be learned at all).
    """
    ratios = {"train": train, "dev": dev, "test": test}
    if any(r < 0 for r in ratios.values()) or not math.isclose(
        sum(ratios.values()), 1.0, abs_tol=1e-9
    ):
        raise ValueError(f"split ratios must be >= 0 and sum to 1: {ratios}")
    documents = _coerce_all(docs)
    key = label_fn or (lambda d: d.label or "unknown")
    groups: dict[str, list[Document]] = defaultdict(list)
    for doc in documents:
        groups[key(doc)].append(doc)

    rng = random.Random(seed)
    splits: dict[str, list[Document]] = {"train": [], "dev": [], "test": []}
    for label in sorted(groups):
        group = list(groups[label])
        rng.shuffle(group)
        n = len(group)
        if n == 1:
            splits["train"].extend(group)
            continue
        # Largest-remainder apportionment of n across the three splits.
        exact = {name: n * ratio for name, ratio in ratios.items()}
        counts = {name: int(math.floor(v)) for name, v in exact.items()}
        remainder = n - sum(counts.values())
        by_fraction = sorted(
            ratios, key=lambda name: (-(exact[name] - counts[name]), name)
        )
        for name in by_fraction[:remainder]:
            counts[name] += 1
        offset = 0
        for name in ("train", "dev", "test"):
            splits[name].extend(group[offset : offset + counts[name]])
            offset += counts[name]
    # Final shuffle so splits are not grouped by label.
    for name in splits:
        rng.shuffle(splits[name])
    return splits


def train_test_split_stratified(
    docs: Iterable[Any],
    *,
    test_size: float = 0.2,
    seed: int = 42,
    label_fn: Callable[[Document], str] | None = None,
) -> tuple[list[Document], list[Document]]:
    """Two-way stratified split; returns ``(train, test)``."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    splits = stratified_split(
        docs, train=1.0 - test_size, dev=0.0, test=test_size,
        seed=seed, label_fn=label_fn,
    )
    return splits["train"], splits["test"]
