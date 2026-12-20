"""Evaluation metrics for Arabic (and mixed Arabic/English) LLM outputs.

Pure Python standard library only -- no numpy, no sacrebleu, no rouge-score.

Design notes
------------
Arabic surface variation makes naive string equality a poor judge: the same
word appears with/without diacritics (tashkeel), with several alef forms
(ا أ إ آ), teh-marbuta vs heh (ة/ه), alef-maksura vs yeh (ى/ي), tatweel
stretching, and Arabic-Indic vs Western digits.  Every text metric in this
module therefore runs both sides through :func:`normalize_arabic` first
(configurable), so a model is scored on content, not orthographic luck.

Implemented
-----------
* Normalisation / tokenisation primitives.
* Exact match, accuracy, token precision/recall/F1, character F1.
* BLEU (sentence + corpus, optional smoothing), ROUGE-1/2/L, chrF,
  word/character error rate, normalised edit similarity.
* Calibration: expected calibration error (ECE), maximum calibration
  error, Brier score, reliability-diagram bins.
* Latency percentiles and token-cost estimation.
* Bootstrap confidence intervals (seeded, reproducible), paired bootstrap
  difference test, McNemar's test, Cohen's kappa, confusion matrix.
* Hallucination heuristics: unsupported-claim detection by checking each
  generated sentence's content tokens, numbers and named entities against
  a source/context passage, plus negation-flip detection.  These are
  *heuristics* -- a triage signal, not a fact-checker -- and are labelled
  as such in every report that surfaces them.
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "ARABIC_STOPWORDS",
    "BootstrapCI",
    "CalibrationBin",
    "ClaimAssessment",
    "HallucinationReport",
    "accuracy",
    "bleu",
    "bootstrap_ci",
    "brier_score",
    "char_f1",
    "character_error_rate",
    "chr_f",
    "cohens_kappa",
    "confusion_matrix",
    "corpus_bleu",
    "cost_usd",
    "edit_distance",
    "edit_similarity",
    "estimate_tokens",
    "exact_match",
    "expected_calibration_error",
    "extract_numbers",
    "hallucination_report",
    "latency_stats",
    "maximum_calibration_error",
    "mcnemar_test",
    "normalize_arabic",
    "paired_bootstrap_diff",
    "percentile",
    "perplexity",
    "reliability_bins",
    "rouge_l",
    "rouge_n",
    "sentence_bleu",
    "split_sentences",
    "token_f1",
    "token_precision_recall_f1",
    "tokenize",
    "unsupported_claims",
    "word_error_rate",
]

# ---------------------------------------------------------------------------
# Normalisation and tokenisation
# ---------------------------------------------------------------------------

# Tashkeel (harakat), superscript alef, Quranic annotation marks.
_DIACRITICS_RE = re.compile(
    "[\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed]"
)
_TATWEEL = "\u0640"
_ALEF_FORMS = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"}
_ARABIC_INDIC = {chr(0x0660 + i): str(i) for i in range(10)}
_EASTERN_ARABIC_INDIC = {chr(0x06F0 + i): str(i) for i in range(10)}
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")

ARABIC_STOPWORDS = frozenset(
    """
    في من إلى على عن أن إن ما لا لم لن هو هي كان كانت يكون تكون هذا هذه ذلك تلك
    الذي التي الذين مع عند لدى بين غير كل أي بعد قبل عند عندما إذا لو لولا حتى
    ثم أو و ف ب ل ك قد لقد سوف س أنا نحن أنت أنتم هم هن فيه فيها
    منه منها عليه عليها به بها له لها وهو وهي كما لكن بل إلا أما إذ حيث نحو
    دون خلال ذو ذات أولئك هؤلاء هناك هنا الآن اليوم أمس غدا جدا أيضا فقط
    """.split()
)


def normalize_arabic(
    text: str,
    *,
    strip_diacritics: bool = True,
    unify_alef: bool = True,
    unify_ya: bool = True,
    unify_teh_marbuta: bool = True,
    strip_tatweel: bool = True,
    unify_digits: bool = True,
    strip_punctuation: bool = False,
    lowercase: bool = True,
) -> str:
    """Normalise Arabic text for fair comparison.

    Defaults fold the orthographic variants that carry no semantic
    distinction in ordinary MSA/dialect text.  Punctuation is kept by
    default (tokenisation drops it); pass ``strip_punctuation=True`` for
    exact-match style comparisons.
    """
    if text is None:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    if strip_tatweel:
        out = out.replace(_TATWEEL, "")
    if strip_diacritics:
        out = _DIACRITICS_RE.sub("", out)
    if unify_alef:
        for src, dst in _ALEF_FORMS.items():
            out = out.replace(src, dst)
    if unify_ya:
        out = out.replace("ى", "ي").replace("ئ", "ي")
    if unify_teh_marbuta:
        out = out.replace("ة", "ه")
    out = out.replace("ؤ", "و")
    if unify_digits:
        for mapping in (_ARABIC_INDIC, _EASTERN_ARABIC_INDIC):
            for src, dst in mapping.items():
                out = out.replace(src, dst)
    if lowercase:
        out = out.lower()
    if strip_punctuation:
        out = _PUNCT_RE.sub(" ", out)
    return _WS_RE.sub(" ", out).strip()


def tokenize(text: str, *, normalize: bool = True, keep_numbers: bool = True) -> list[str]:
    """Split text into word/number tokens after normalisation.

    Punctuation is discarded.  Arabic clitics are *not* split (``والكتاب``
    stays one token): light stemming belongs to the retrieval layer, and
    splitting here would inflate overlap scores for generation metrics.
    """
    norm = normalize_arabic(text) if normalize else str(text or "")
    tokens = re.findall(r"[^\W_]+", norm, flags=re.UNICODE)
    if not keep_numbers:
        tokens = [t for t in tokens if not t.isdigit()]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split Arabic/English text into sentences on . ؟ ! … and newlines."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!؟?…])\s+|\n+", str(text).strip())
    return [p.strip(" .") for p in parts if p and p.strip(" .")]


def extract_numbers(text: str) -> list[str]:
    """Return normalised numeric strings occurring in *text* (order kept)."""
    norm = normalize_arabic(text)
    return re.findall(r"\d+(?:\.\d+)?", norm)


def estimate_tokens(text: str) -> int:
    """Rough sub-word token estimate for cost accounting.

    Arabic words tokenise into more pieces than English in most BPE
    vocabularies; ~1.6 tokens/word for Arabic script, ~1.3 otherwise,
    with a character floor.  This is an accounting estimate, never a
    billing source of truth.
    """
    if not text:
        return 0
    words = str(text).split()
    arabic_chars = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    ratio = 1.6 if arabic_chars > len(text) / 3 else 1.3
    return max(1, math.ceil(len(words) * ratio), math.ceil(len(text) / 6))


# ---------------------------------------------------------------------------
# Basic classification / QA metrics
# ---------------------------------------------------------------------------


def exact_match(prediction: str, reference: str, *, normalize: bool = True) -> float:
    """1.0 iff prediction equals reference (after Arabic normalisation)."""
    if normalize:
        pred = normalize_arabic(prediction, strip_punctuation=True)
        ref = normalize_arabic(reference, strip_punctuation=True)
    else:
        pred, ref = str(prediction).strip(), str(reference).strip()
    return 1.0 if pred == ref and ref != "" else (1.0 if pred == ref else 0.0)


def accuracy(predictions: Sequence[object], references: Sequence[object]) -> float:
    """Fraction of equal pairs.  Empty input scores 0.0 (not an error)."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")
    if not predictions:
        return 0.0
    hits = sum(1 for p, r in zip(predictions, references) if p == r)
    return hits / len(predictions)


def _prf(overlap: float, pred_total: float, ref_total: float) -> tuple[float, float, float]:
    precision = overlap / pred_total if pred_total else (1.0 if not ref_total else 0.0)
    recall = overlap / ref_total if ref_total else (1.0 if not pred_total else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def token_precision_recall_f1(
    prediction: str, reference: str, *, normalize: bool = True
) -> tuple[float, float, float]:
    """Multiset token precision/recall/F1 (SQuAD-style, Arabic-normalised)."""
    pred_tokens = tokenize(prediction, normalize=normalize)
    ref_tokens = tokenize(reference, normalize=normalize)
    if not pred_tokens and not ref_tokens:
        return 1.0, 1.0, 1.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    return _prf(overlap, len(pred_tokens), len(ref_tokens))


def token_f1(prediction: str, reference: str, *, normalize: bool = True) -> float:
    """Token-level F1 between prediction and reference."""
    return token_precision_recall_f1(prediction, reference, normalize=normalize)[2]


def char_f1(prediction: str, reference: str, *, normalize: bool = True) -> float:
    """Character-multiset F1; forgiving of Arabic morphological suffixes."""
    pred = normalize_arabic(prediction, strip_punctuation=True) if normalize else str(prediction)
    ref = normalize_arabic(reference, strip_punctuation=True) if normalize else str(reference)
    pred = pred.replace(" ", "")
    ref = ref.replace(" ", "")
    if not pred and not ref:
        return 1.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    return _prf(overlap, len(pred), len(ref))[2]


def edit_distance(a: Sequence[object], b: Sequence[object]) -> int:
    """Levenshtein distance over any sequences (chars, tokens, ...)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(prediction: str, reference: str) -> float:
    """1 - normalised character edit distance, in [0, 1]."""
    pred = normalize_arabic(prediction, strip_punctuation=True)
    ref = normalize_arabic(reference, strip_punctuation=True)
    longest = max(len(pred), len(ref))
    if longest == 0:
        return 1.0
    return 1.0 - edit_distance(pred, ref) / longest


def word_error_rate(prediction: str, reference: str) -> float:
    """WER over normalised tokens (can exceed 1.0 with insertions)."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not ref:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, ref) / len(ref)


def character_error_rate(prediction: str, reference: str) -> float:
    """CER over normalised characters (spaces removed)."""
    pred = normalize_arabic(prediction, strip_punctuation=True).replace(" ", "")
    ref = normalize_arabic(reference, strip_punctuation=True).replace(" ", "")
    if not ref:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, ref) / len(ref)


def perplexity(logprobs: Sequence[float]) -> float:
    """Perplexity from per-token natural-log probabilities."""
    if not logprobs:
        raise ValueError("perplexity needs at least one logprob")
    return math.exp(-sum(logprobs) / len(logprobs))


# ---------------------------------------------------------------------------
# Generation metrics: BLEU, ROUGE, chrF
# ---------------------------------------------------------------------------


def _ngrams(tokens: Sequence[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _brevity_penalty(pred_len: int, ref_len: int) -> float:
    if pred_len == 0:
        return 0.0
    if pred_len > ref_len:
        return 1.0
    return math.exp(1.0 - ref_len / pred_len)


def sentence_bleu(
    prediction: str,
    reference: str,
    *,
    max_n: int = 4,
    smoothing: float = 1.0,
) -> float:
    """Sentence BLEU with add-``smoothing`` (default +1) n-gram counts.

    Smoothing keeps short Arabic answers (often <4 tokens) from scoring a
    meaningless hard zero; pass ``smoothing=0`` for textbook BLEU.
    """
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        pred_ng, ref_ng = _ngrams(pred, n), _ngrams(ref, n)
        total = sum(pred_ng.values())
        clipped = sum((pred_ng & ref_ng).values())
        if smoothing:
            precision = (clipped + smoothing) / (total + smoothing)
        else:
            if total == 0 or clipped == 0:
                return 0.0
            precision = clipped / total
        log_sum += math.log(precision) / max_n
    return _brevity_penalty(len(pred), len(ref)) * math.exp(log_sum)


def corpus_bleu(
    predictions: Sequence[str], references: Sequence[str], *, max_n: int = 4
) -> float:
    """Corpus BLEU: clipped n-gram counts aggregated before precision."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")
    clipped_totals = [0] * (max_n + 1)
    pred_totals = [0] * (max_n + 1)
    pred_len = ref_len = 0
    for prediction, reference in zip(predictions, references):
        pred, ref = tokenize(prediction), tokenize(reference)
        pred_len += len(pred)
        ref_len += len(ref)
        for n in range(1, max_n + 1):
            pred_ng, ref_ng = _ngrams(pred, n), _ngrams(ref, n)
            clipped_totals[n] += sum((pred_ng & ref_ng).values())
            pred_totals[n] += sum(pred_ng.values())
    if pred_len == 0:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        if pred_totals[n] == 0 or clipped_totals[n] == 0:
            return 0.0
        log_sum += math.log(clipped_totals[n] / pred_totals[n]) / max_n
    return _brevity_penalty(pred_len, ref_len) * math.exp(log_sum)


# Backwards-friendly alias: most callers just want "bleu".
bleu = sentence_bleu


def rouge_n(prediction: str, reference: str, n: int = 1) -> dict[str, float]:
    """ROUGE-N precision/recall/F1 over normalised tokens."""
    pred, ref = tokenize(prediction), tokenize(reference)
    pred_ng, ref_ng = _ngrams(pred, n), _ngrams(ref, n)
    overlap = sum((pred_ng & ref_ng).values())
    p, r, f = _prf(overlap, sum(pred_ng.values()), sum(ref_ng.values()))
    return {"precision": p, "recall": r, "f1": f}


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        cur = [0]
        for j, token_b in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if token_a == token_b else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, reference: str) -> dict[str, float]:
    """ROUGE-L precision/recall/F1 based on longest common subsequence."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred and not ref:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    lcs = _lcs_length(pred, ref)
    p, r, f = _prf(lcs, len(pred), len(ref))
    return {"precision": p, "recall": r, "f1": f}


def chr_f(
    prediction: str,
    reference: str,
    *,
    max_n: int = 6,
    beta: float = 2.0,
) -> float:
    """chrF: character n-gram F-score (beta=2 weights recall, as in WMT).

    Particularly informative for Arabic, where a correct root with a wrong
    suffix should earn partial credit that token BLEU denies.
    """
    pred = normalize_arabic(prediction, strip_punctuation=True)
    ref = normalize_arabic(reference, strip_punctuation=True)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        pred_ng = Counter(pred[i : i + n] for i in range(len(pred) - n + 1))
        ref_ng = Counter(ref[i : i + n] for i in range(len(ref) - n + 1))
        if not pred_ng and not ref_ng:
            continue
        overlap = sum((pred_ng & ref_ng).values())
        precisions.append(overlap / sum(pred_ng.values()) if pred_ng else 0.0)
        recalls.append(overlap / sum(ref_ng.values()) if ref_ng else 0.0)
    if not precisions:
        return 0.0
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision == 0 or recall == 0:
        return 0.0
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (beta2 * precision + recall)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationBin:
    """One reliability-diagram bin."""

    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "gap": self.gap,
        }


def _validate_confidences(confidences: Sequence[float], correct: Sequence[bool]) -> None:
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have equal length")
    for c in confidences:
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"confidence {c} outside [0, 1]")


def reliability_bins(
    confidences: Sequence[float], correct: Sequence[bool], *, n_bins: int = 10
) -> list[CalibrationBin]:
    """Equal-width reliability bins over [0, 1] (empty bins included)."""
    _validate_confidences(confidences, correct)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, ok in zip(confidences, correct):
        idx = min(int(conf * n_bins), n_bins - 1)
        buckets[idx].append((conf, ok))
    bins: list[CalibrationBin] = []
    for i, bucket in enumerate(buckets):
        if bucket:
            mean_conf = sum(c for c, _ in bucket) / len(bucket)
            acc = sum(1 for _, ok in bucket if ok) / len(bucket)
        else:
            mean_conf, acc = (i + 0.5) / n_bins, 0.0
        bins.append(
            CalibrationBin(i / n_bins, (i + 1) / n_bins, len(bucket), mean_conf, acc)
        )
    return bins


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, n_bins: int = 10
) -> float:
    """ECE: count-weighted mean |accuracy - confidence| across bins."""
    if not confidences:
        return 0.0
    bins = reliability_bins(confidences, correct, n_bins=n_bins)
    total = len(confidences)
    return sum(b.count / total * b.gap for b in bins)


def maximum_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], *, n_bins: int = 10
) -> float:
    """MCE: worst non-empty bin gap."""
    bins = [b for b in reliability_bins(confidences, correct, n_bins=n_bins) if b.count]
    return max((b.gap for b in bins), default=0.0)


def brier_score(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean squared error of confidence vs outcome (lower is better)."""
    _validate_confidences(confidences, correct)
    if not confidences:
        return 0.0
    return sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in zip(confidences, correct)) / len(
        confidences
    )


# ---------------------------------------------------------------------------
# Latency and cost
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile; ``pct`` in [0, 100]."""
    if not values:
        return 0.0
    if not 0.0 <= pct <= 100.0:
        raise ValueError("pct must be in [0, 100]")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[int(rank)])
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Mean/min/max/stdev plus p50/p90/p95/p99 for latency samples (ms)."""
    if not latencies_ms:
        return {k: 0.0 for k in ("count", "mean", "min", "max", "stdev",
                                  "p50", "p90", "p95", "p99")}
    mean = sum(latencies_ms) / len(latencies_ms)
    variance = sum((x - mean) ** 2 for x in latencies_ms) / len(latencies_ms)
    return {
        "count": float(len(latencies_ms)),
        "mean": mean,
        "min": float(min(latencies_ms)),
        "max": float(max(latencies_ms)),
        "stdev": math.sqrt(variance),
        "p50": percentile(latencies_ms, 50),
        "p90": percentile(latencies_ms, 90),
        "p95": percentile(latencies_ms, 95),
        "p99": percentile(latencies_ms, 99),
    }


def cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    price_per_1k_prompt: float = 0.0,
    price_per_1k_completion: float = 0.0,
) -> float:
    """Dollar cost of one call (or an aggregate) at per-1k-token prices."""
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be non-negative")
    return (
        prompt_tokens / 1000.0 * price_per_1k_prompt
        + completion_tokens / 1000.0 * price_per_1k_completion
    )


# ---------------------------------------------------------------------------
# Agreement, confusion, significance
# ---------------------------------------------------------------------------


def confusion_matrix(
    predictions: Sequence[object], references: Sequence[object]
) -> dict[object, dict[object, int]]:
    """``matrix[reference][prediction] = count`` over the union of labels."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have equal length")
    labels = sorted({*predictions, *references}, key=str)
    matrix: dict[object, dict[object, int]] = {
        ref: {pred: 0 for pred in labels} for ref in labels
    }
    for pred, ref in zip(predictions, references):
        matrix[ref][pred] += 1
    return matrix


def cohens_kappa(rater_a: Sequence[object], rater_b: Sequence[object]) -> float:
    """Cohen's kappa: agreement corrected for chance (judge-vs-gold etc.)."""
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have equal length")
    if not rater_a:
        return 0.0
    n = len(rater_a)
    observed = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n
    counts_a, counts_b = Counter(rater_a), Counter(rater_b)
    expected = sum(counts_a[k] / n * counts_b[k] / n for k in set(counts_a) | set(counts_b))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def mcnemar_test(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """McNemar test (continuity-corrected) comparing two models pairwise.

    Returns discordant counts ``b`` (A right, B wrong) and ``c`` (A wrong,
    B right), the chi-square statistic and its p-value (1 dof).
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if not a and bb)
    if b + c == 0:
        return {"b": float(b), "c": float(c), "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    # Survival function of chi-square with 1 dof.
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {"b": float(b), "c": float(c), "chi2": chi2, "p_value": p_value}


@dataclass(frozen=True)
class BootstrapCI:
    """Bootstrap confidence interval for a mean."""

    mean: float
    lower: float
    upper: float
    n: int
    n_resamples: int
    confidence: float = 0.95

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean": self.mean,
            "lower": self.lower,
            "upper": self.upper,
            "n": self.n,
            "n_resamples": self.n_resamples,
            "confidence": self.confidence,
        }


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapCI:
    """Percentile bootstrap CI for the mean (seeded => reproducible)."""
    if not values:
        return BootstrapCI(0.0, 0.0, 0.0, 0, n_resamples, confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    rng = random.Random(seed)
    vals = list(values)
    n = len(vals)
    means = [sum(rng.choices(vals, k=n)) / n for _ in range(n_resamples)]
    alpha = (1.0 - confidence) / 2.0
    return BootstrapCI(
        mean=sum(vals) / n,
        lower=percentile(means, alpha * 100),
        upper=percentile(means, (1 - alpha) * 100),
        n=n,
        n_resamples=n_resamples,
        confidence=confidence,
    )


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Paired bootstrap of mean(A) - mean(B) on the *same* items.

    Pairing is essential for model comparison: item difficulty variance
    cancels, so a small but consistent edge is detectable.  ``significant``
    is True when the CI excludes zero.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError("scores_a and scores_b must have equal length")
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    ci = bootstrap_ci(diffs, n_resamples=n_resamples, confidence=confidence, seed=seed)
    return {
        "mean_diff": ci.mean,
        "lower": ci.lower,
        "upper": ci.upper,
        "significant": ci.lower > 0 or ci.upper < 0,
        "n": float(ci.n),
    }


# ---------------------------------------------------------------------------
# Hallucination heuristics (unsupported-claim detection)
# ---------------------------------------------------------------------------

_NEGATION_TOKENS = frozenset(
    normalize_arabic(w) for w in
    ("لا", "لم", "لن", "ليس", "ليست", "غير", "ما", "مش", "مو", "not", "no", "never")
)


@dataclass
class ClaimAssessment:
    """Support assessment for one generated sentence/claim."""

    claim: str
    support_ratio: float          # fraction of content tokens found in source
    unsupported_tokens: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    negation_mismatch: bool = False
    supported: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "claim": self.claim,
            "support_ratio": round(self.support_ratio, 4),
            "unsupported_tokens": self.unsupported_tokens,
            "unsupported_numbers": self.unsupported_numbers,
            "negation_mismatch": self.negation_mismatch,
            "supported": self.supported,
        }


@dataclass
class HallucinationReport:
    """Aggregate unsupported-claim heuristics for one generation."""

    claims: list[ClaimAssessment] = field(default_factory=list)
    method: str = "lexical-heuristic (not a fact-checker)"

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_unsupported(self) -> int:
        return sum(1 for c in self.claims if not c.supported)

    @property
    def unsupported_rate(self) -> float:
        """Fraction of claims judged unsupported, in [0, 1]."""
        return self.n_unsupported / self.n_claims if self.n_claims else 0.0

    @property
    def mean_support(self) -> float:
        if not self.claims:
            return 1.0
        return sum(c.support_ratio for c in self.claims) / len(self.claims)

    @property
    def faithfulness(self) -> float:
        """1 - unsupported_rate; convenient as a 0..1 leaderboard score."""
        return 1.0 - self.unsupported_rate

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "n_claims": self.n_claims,
            "n_unsupported": self.n_unsupported,
            "unsupported_rate": round(self.unsupported_rate, 4),
            "mean_support": round(self.mean_support, 4),
            "faithfulness": round(self.faithfulness, 4),
            "claims": [c.to_dict() for c in self.claims],
        }


def _content_tokens(text: str) -> list[str]:
    stop = {normalize_arabic(w) for w in ARABIC_STOPWORDS}
    return [t for t in tokenize(text) if t not in stop and len(t) > 1]


def _stem_lite(token: str) -> str:
    """Strip the most common Arabic proclitics for support matching.

    ``والمدينة`` / ``بالمدينة`` / ``للمدينة`` should count as supported by
    a source containing ``المدينة``.  Only unambiguous prefixes are cut.
    """
    t = token
    for prefix in ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف"):
        if t.startswith(prefix) and len(t) - len(prefix) >= 3:
            t = t[len(prefix):]
            break
    return t


def unsupported_claims(
    generation: str,
    source: str,
    *,
    support_threshold: float = 0.5,
) -> list[ClaimAssessment]:
    """Assess each generated sentence against *source* (context/passage).

    A claim is flagged unsupported when fewer than ``support_threshold``
    of its content tokens appear in the source, when it introduces a
    number absent from the source, or when its negation polarity differs
    from the best-matching source sentence.  Lexical only: paraphrases
    with heavy synonym substitution will be over-flagged, which is the
    safe direction for triage.
    """
    source_tokens = _content_tokens(source)
    source_set = set(source_tokens) | {_stem_lite(t) for t in source_tokens}
    source_numbers = set(extract_numbers(source))
    source_sentences = split_sentences(source)
    assessments: list[ClaimAssessment] = []
    for sentence in split_sentences(generation):
        tokens = _content_tokens(sentence)
        if not tokens:
            continue
        unsupported = [
            t for t in tokens if t not in source_set and _stem_lite(t) not in source_set
        ]
        support = 1.0 - len(unsupported) / len(tokens)
        bad_numbers = [n for n in extract_numbers(sentence) if n not in source_numbers]
        # Negation check against the source sentence sharing most tokens.
        claim_neg = bool(_NEGATION_TOKENS & set(tokenize(sentence)))
        best_overlap, best_neg = -1, False
        claim_set = set(tokens)
        for src_sentence in source_sentences:
            overlap = len(claim_set & set(_content_tokens(src_sentence)))
            if overlap > best_overlap:
                best_overlap = overlap
                best_neg = bool(_NEGATION_TOKENS & set(tokenize(src_sentence)))
        negation_mismatch = best_overlap >= 2 and claim_neg != best_neg
        supported = support >= support_threshold and not bad_numbers and not negation_mismatch
        assessments.append(
            ClaimAssessment(
                claim=sentence,
                support_ratio=support,
                unsupported_tokens=unsupported,
                unsupported_numbers=bad_numbers,
                negation_mismatch=negation_mismatch,
                supported=supported,
            )
        )
    return assessments


def hallucination_report(
    generation: str, source: str, *, support_threshold: float = 0.5
) -> HallucinationReport:
    """Full :class:`HallucinationReport` for a generation vs its source."""
    return HallucinationReport(
        claims=unsupported_claims(generation, source, support_threshold=support_threshold)
    )


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean, 0.0 for empty input (aggregation helper)."""
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def weighted_mean(pairs: Iterable[tuple[float, float]]) -> float:
    """Weighted mean of (value, weight) pairs; 0.0 if total weight is 0."""
    total = weight_sum = 0.0
    for value, weight in pairs:
        total += value * weight
        weight_sum += weight
    return total / weight_sum if weight_sum else 0.0


def aggregate_metric_dicts(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Mean of every numeric key across rows (missing keys skipped)."""
    keys: set[str] = set()
    for row in rows:
        keys.update(row.keys())
    return {
        key: mean([row[key] for row in rows if key in row]) for key in sorted(keys)
    }
