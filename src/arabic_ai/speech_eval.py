"""Arabic speech-transcription (ASR) evaluation utilities.

Pure Python standard library.  Provides:

* Arabic-specific text normalization before scoring
  (diacritics / tashkeel removal, tatweel, alef/hamza/ya/ta-marbuta
  folding, Arabic-Indic digits, and number *words* -> digits for both
  Modern Standard Arabic and common dialectal forms).
* Word Error Rate (WER) and Character Error Rate (CER) built on a
  Levenshtein alignment with a full backtrace, giving the
  substitution / insertion / deletion / hit breakdown.
* Corpus (micro / macro) scores, per-dialect WER reports, and
  bootstrap confidence intervals for corpus WER.
* Confidence calibration for ASR hypotheses (reliability bins,
  Expected / Maximum Calibration Error, Brier score, log-loss).
* N-best oracle WER (the best achievable WER inside an n-best list).
* Latency / Real-Time-Factor (RTF) statistics with percentiles.
* A seeded synthetic hypothesis generator that corrupts reference
  transcripts with dialect-flavoured substitutions, deletions and
  insertions so an evaluation pipeline can be benchmarked without
  running a real recogniser.

Conventions
-----------
WER = (S + I + D) / N where N is the number of reference words.
An empty reference with an empty hypothesis scores 0.0; an empty
reference with a non-empty hypothesis scores 1.0 per inserted token
(i.e. the insertion count), matching common ASR tooling behaviour of
never silently rewarding hallucinated output.
"""

from __future__ import annotations

import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "normalize_arabic",
    "number_words_to_digits",
    "tokenize_words",
    "tokenize_chars",
    "Alignment",
    "align_sequences",
    "PairScore",
    "score_pair",
    "wer",
    "cer",
    "corpus_wer",
    "corpus_cer",
    "bootstrap_wer_ci",
    "substitution_confusions",
    "DialectStats",
    "per_dialect_report",
    "format_dialect_report",
    "CalibrationBin",
    "calibration_bins",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "log_loss",
    "calibration_report",
    "oracle_wer",
    "nbest_report",
    "LatencyStats",
    "latency_stats",
    "real_time_factor",
    "SyntheticHypothesisGenerator",
    "DIALECTS",
]

DIALECTS = ("msa", "egyptian", "levantine", "gulf", "maghrebi", "iraqi", "sudanese")

# ---------------------------------------------------------------------------
# Arabic normalization
# ---------------------------------------------------------------------------

# Tashkeel: fathatan..sukun (U+064B..U+0652), madda/hamza marks
# (U+0653..U+0655), superscript alef (U+0670) and the Quranic
# annotation marks (U+06D6..U+06ED).  Tatweel/kashida is U+0640.
_DIACRITICS_RE = re.compile(r"[\u064b-\u0655\u0670\u06d6-\u06ed]")
_TATWEEL = "\u0640"

_ALEF_FORMS = {"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا"}
_HAMZA_FORMS = {"ؤ": "و", "ئ": "ي", "ء": ""}
# Arabic-Indic (٠١٢٣٤٥٦٧٨٩) and Eastern Arabic-Indic (۰۱۲۳۴۵۶۷۸۹) digits.
_DIGIT_MAP = {}
for _i in range(10):
    _DIGIT_MAP[chr(0x0660 + _i)] = str(_i)
    _DIGIT_MAP[chr(0x06F0 + _i)] = str(_i)

# Arabic punctuation (، ؛ ؟ « ») lives inside the Arabic block, so it
# must be listed explicitly -- a plain [^\w\s\u0600-\u06ff] keeps it.
_PUNCT_RE = re.compile(r"[،؛؟«»…]|[^\w\s\u0600-\u06ff]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def _fold_digits(text: str) -> str:
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in text)


# --- number words -----------------------------------------------------------
# Values for atomic number words (MSA + dialectal spellings, already in
# normalized form: no diacritics, alef folded, ة kept as written here and
# also registered with ه so either spelling matches).
_ONES = {
    "صفر": 0, "واحد": 1, "احد": 1, "إحدى": 1, "احدى": 1, "واحدة": 1,
    "اثنان": 2, "اثنين": 2, "اتنين": 2, "اثنتان": 2, "اثنتين": 2,
    "ثلاثة": 3, "ثلاث": 3, "تلاتة": 3, "تلات": 3,
    "اربعة": 4, "اربع": 4, "أربعة": 4,
    "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6,
    "سبعة": 7, "سبع": 7, "ثمانية": 8, "ثماني": 8, "ثمان": 8, "تمانية": 8,
    "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10,
}
_TEENS = {  # single-token dialectal teens (Egyptian / Levantine)
    "حداشر": 11, "اتناشر": 12, "تلتاشر": 13, "اربعتاشر": 14,
    "خمستاشر": 15, "ستاشر": 16, "سبعتاشر": 17, "تمنتاشر": 18, "تسعتاشر": 19,
}
_TENS = {
    "عشرون": 20, "عشرين": 20, "ثلاثون": 30, "ثلاثين": 30, "تلاتين": 30,
    "اربعون": 40, "اربعين": 40, "خمسون": 50, "خمسين": 50,
    "ستون": 60, "ستين": 60, "سبعون": 70, "سبعين": 70,
    "ثمانون": 80, "ثمانين": 80, "تمانين": 80, "تسعون": 90, "تسعين": 90,
}
_SCALES = {
    "مئة": 100, "مائة": 100, "ميه": 100, "مية": 100,
    "مئتان": 200, "مئتين": 200, "ميتين": 200,
    "ثلاثمئة": 300, "ثلاثمائة": 300, "اربعمئة": 400, "اربعمائة": 400,
    "خمسمئة": 500, "خمسمائة": 500, "ستمئة": 600, "ستمائة": 600,
    "سبعمئة": 700, "سبعمائة": 700, "ثمانمئة": 800, "ثمانمائة": 800,
    "تسعمئة": 900, "تسعمائة": 900,
    "الف": 1000, "ألف": 1000, "الاف": 1000, "آلاف": 1000,
    "الفان": 2000, "الفين": 2000,
    "مليون": 1_000_000, "ملايين": 1_000_000,
    "مليار": 1_000_000_000,
}


def _register_ta_variants(table: Dict[str, int]) -> Dict[str, int]:
    out = dict(table)
    for key, value in table.items():
        if key.endswith("ة"):
            out.setdefault(key[:-1] + "ه", value)
        # alef-folded spelling
        folded = "".join(_ALEF_FORMS.get(ch, ch) for ch in key)
        out.setdefault(folded, value)
    return out


_ONES = _register_ta_variants(_ONES)
_TEENS = _register_ta_variants(_TEENS)
_TENS = _register_ta_variants(_TENS)
_SCALES = _register_ta_variants(_SCALES)
_NUMBER_TOKENS = set(_ONES) | set(_TEENS) | set(_TENS) | set(_SCALES)


def _parse_number_phrase(tokens: Sequence[str], start: int) -> Tuple[Optional[int], int]:
    """Parse a (possibly compound) Arabic number phrase at ``start``.

    Handles ones, dialectal teens, ``X عشر`` teens (خمسة عشر = 15),
    ``ones و tens`` (خمسة وعشرون = 25), hundreds, and scale multipliers
    (ثلاثة آلاف = 3000, خمسة ملايين = 5_000_000).  Returns
    ``(value, next_index)`` or ``(None, start)`` if no number starts here.
    """
    n = len(tokens)
    i = start
    total = 0
    current = 0
    consumed_any = False
    last_was_scale = False

    def peek(j: int) -> str:
        return tokens[j] if j < n else ""

    while i < n:
        tok = tokens[i]
        # conjunction "و" may be glued to the next word: وعشرون
        bare = tok[1:] if tok.startswith("و") and len(tok) > 1 else tok
        if tok == "و" and consumed_any and peek(i + 1) in _NUMBER_TOKENS:
            i += 1
            continue
        if bare in _TEENS:
            current += _TEENS[bare]
            i += 1
        elif bare in _ONES:
            value = _ONES[bare]
            # teen construction: خمسة عشر / احد عشر / اثنا عشر
            nxt = peek(i + 1)
            if nxt in ("عشر", "عشرة") and 1 <= value <= 9:
                current += 10 + value
                i += 2
            elif nxt in _SCALES and _SCALES[nxt] >= 1000:
                current += value * _SCALES[nxt]
                i += 2
                last_was_scale = True
                consumed_any = True
                continue
            else:
                current += value
                i += 1
        elif bare in _TENS:
            current += _TENS[bare]
            i += 1
        elif bare in _SCALES:
            scale = _SCALES[bare]
            if scale >= 1000:
                # ألف alone = 1000; current acts as multiplier if present
                total += (current if current else 1) * scale
                current = 0
            else:
                current += scale
            i += 1
            last_was_scale = True
            consumed_any = True
            continue
        else:
            break
        consumed_any = True
        last_was_scale = False
        # stop unless a conjunction continues the phrase
        nxt = peek(i)
        nxt_bare = nxt[1:] if nxt.startswith("و") and len(nxt) > 1 else nxt
        if nxt == "و" or nxt_bare in _NUMBER_TOKENS and nxt.startswith("و"):
            continue
        if nxt in _NUMBER_TOKENS and (last_was_scale or current >= 100):
            continue
        break
    if not consumed_any:
        return None, start
    return total + current, i


def number_words_to_digits(text: str) -> str:
    """Replace Arabic number words with Western digits.

    >>> number_words_to_digits("عندي خمسة كتب")
    'عندي 5 كتب'
    >>> number_words_to_digits("السعر خمسة وعشرون جنيها")
    'السعر 25 جنيها'
    >>> number_words_to_digits("في سنة الفين وثلاثة وعشرين")
    'في سنة 2023'
    """
    tokens = text.split()
    out: List[str] = []
    i = 0
    while i < len(tokens):
        value, nxt = _parse_number_phrase(tokens, i)
        if value is None:
            out.append(tokens[i])
            i += 1
        else:
            out.append(str(value))
            i = nxt
    return " ".join(out)


def normalize_arabic(
    text: str,
    *,
    remove_diacritics: bool = True,
    fold_alef: bool = True,
    fold_hamza: bool = True,
    fold_ta_marbuta: bool = True,
    fold_ya: bool = True,
    remove_punctuation: bool = True,
    numbers_to_digits: bool = True,
    lowercase: bool = True,
) -> str:
    """Normalize Arabic text so ASR output and reference compare fairly.

    By default: strips tashkeel and tatweel, folds إ/أ/آ/ٱ to ا, ؤ to و,
    ئ to ي, ة to ه, ى to ي, converts Arabic-Indic digits and number
    words to Western digits, removes punctuation and collapses space.
    Every step can be switched off for stricter scoring.
    """
    if text is None:
        return ""
    s = str(text)
    if remove_diacritics:
        s = _DIACRITICS_RE.sub("", s)
    s = s.replace(_TATWEEL, "")
    if fold_alef:
        s = "".join(_ALEF_FORMS.get(ch, ch) for ch in s)
    if fold_hamza:
        s = "".join(_HAMZA_FORMS.get(ch, ch) for ch in s)
    if fold_ta_marbuta:
        s = s.replace("ة", "ه")
    if fold_ya:
        s = s.replace("ى", "ي")
    s = _fold_digits(s)
    if lowercase:
        s = s.lower()
    if remove_punctuation:
        s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    if numbers_to_digits and s:
        s = number_words_to_digits(s)
    return s


def tokenize_words(text: str, *, normalize: bool = True, **norm_kwargs) -> List[str]:
    """Split text into word tokens (after normalization by default)."""
    if normalize:
        text = normalize_arabic(text, **norm_kwargs)
    return text.split() if text.strip() else []


def tokenize_chars(
    text: str, *, normalize: bool = True, keep_spaces: bool = False, **norm_kwargs
) -> List[str]:
    """Split text into character tokens for CER (spaces dropped by default)."""
    if normalize:
        text = normalize_arabic(text, **norm_kwargs)
    if keep_spaces:
        return list(text)
    return [ch for ch in text if not ch.isspace()]


# ---------------------------------------------------------------------------
# Levenshtein alignment with backtrace
# ---------------------------------------------------------------------------

# Operation tags used in an alignment.
HIT = "hit"
SUB = "sub"
INS = "ins"
DEL = "del"


@dataclass
class Alignment:
    """Result of aligning a hypothesis token sequence to a reference."""

    ops: List[Tuple[str, Optional[str], Optional[str]]] = field(default_factory=list)
    hits: int = 0
    substitutions: int = 0
    insertions: int = 0
    deletions: int = 0
    ref_len: int = 0
    hyp_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.insertions + self.deletions

    @property
    def error_rate(self) -> float:
        if self.ref_len == 0:
            return float(self.insertions)
        return self.errors / self.ref_len

    def render(self) -> str:
        """Human-readable three-line alignment (REF / HYP / op markers)."""
        ref_line, hyp_line, mark_line = [], [], []
        for op, ref_tok, hyp_tok in self.ops:
            r = ref_tok or "***"
            h = hyp_tok or "***"
            width = max(len(r), len(h))
            ref_line.append(r.ljust(width))
            hyp_line.append(h.ljust(width))
            mark = {"hit": " ", "sub": "S", "ins": "I", "del": "D"}[op]
            mark_line.append(mark.ljust(width))
        return ("REF: " + " ".join(ref_line) + "\n"
                "HYP: " + " ".join(hyp_line) + "\n"
                "     " + " ".join(mark_line)).rstrip()


def align_sequences(ref: Sequence[str], hyp: Sequence[str]) -> Alignment:
    """Levenshtein alignment of ``hyp`` onto ``ref`` with backtrace.

    Tie-breaking is deterministic and prefers, in order: hit /
    substitution (diagonal), then deletion, then insertion.  This
    matches the convention of NIST sclite / jiwer closely enough for
    S/I/D breakdowns to be comparable.
    """
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j - 1] + cost, prev[j] + 1, row[j - 1] + 1)

    ops: List[Tuple[str, Optional[str], Optional[str]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append((HIT if cost == 0 else SUB, ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append((DEL, ref[i - 1], None))
            i -= 1
            continue
        # otherwise an insertion
        ops.append((INS, None, hyp[j - 1]))
        j -= 1
    ops.reverse()

    counts = Counter(op for op, _, _ in ops)
    return Alignment(
        ops=ops,
        hits=counts[HIT],
        substitutions=counts[SUB],
        insertions=counts[INS],
        deletions=counts[DEL],
        ref_len=n,
        hyp_len=m,
    )


@dataclass
class PairScore:
    """WER + CER and the full error breakdown for one utterance."""

    reference: str
    hypothesis: str
    wer: float
    cer: float
    substitutions: int
    insertions: int
    deletions: int
    hits: int
    ref_words: int
    hyp_words: int
    ref_chars: int
    hyp_chars: int
    word_alignment: Alignment
    char_alignment: Alignment

    @property
    def errors(self) -> int:
        return self.substitutions + self.insertions + self.deletions

    @property
    def exact_match(self) -> bool:
        return self.errors == 0

    @property
    def word_accuracy(self) -> float:
        return max(0.0, 1.0 - self.wer)


def score_pair(reference: str, hypothesis: str, *, normalize: bool = True,
               **norm_kwargs) -> PairScore:
    """Score one (reference, hypothesis) pair: WER, CER, S/I/D, alignments."""
    ref_w = tokenize_words(reference, normalize=normalize, **norm_kwargs)
    hyp_w = tokenize_words(hypothesis, normalize=normalize, **norm_kwargs)
    ref_c = tokenize_chars(reference, normalize=normalize, **norm_kwargs)
    hyp_c = tokenize_chars(hypothesis, normalize=normalize, **norm_kwargs)
    wa = align_sequences(ref_w, hyp_w)
    ca = align_sequences(ref_c, hyp_c)
    return PairScore(
        reference=reference,
        hypothesis=hypothesis,
        wer=wa.error_rate,
        cer=ca.error_rate,
        substitutions=wa.substitutions,
        insertions=wa.insertions,
        deletions=wa.deletions,
        hits=wa.hits,
        ref_words=len(ref_w),
        hyp_words=len(hyp_w),
        ref_chars=len(ref_c),
        hyp_chars=len(hyp_c),
        word_alignment=wa,
        char_alignment=ca,
    )


def wer(reference: str, hypothesis: str, *, normalize: bool = True, **kw) -> float:
    """Word Error Rate of one pair (Arabic-normalized by default)."""
    ref = tokenize_words(reference, normalize=normalize, **kw)
    hyp = tokenize_words(hypothesis, normalize=normalize, **kw)
    return align_sequences(ref, hyp).error_rate


def cer(reference: str, hypothesis: str, *, normalize: bool = True, **kw) -> float:
    """Character Error Rate of one pair (spaces excluded by default)."""
    ref = tokenize_chars(reference, normalize=normalize, **kw)
    hyp = tokenize_chars(hypothesis, normalize=normalize, **kw)
    return align_sequences(ref, hyp).error_rate


def _corpus_rate(pairs: Sequence[Tuple[str, str]], unit: str,
                 normalize: bool, kw) -> Dict[str, float]:
    total_err = total_ref = 0
    per_utt: List[float] = []
    s = i_ = d = hits = 0
    for ref_text, hyp_text in pairs:
        if unit == "word":
            ref = tokenize_words(ref_text, normalize=normalize, **kw)
            hyp = tokenize_words(hyp_text, normalize=normalize, **kw)
        else:
            ref = tokenize_chars(ref_text, normalize=normalize, **kw)
            hyp = tokenize_chars(hyp_text, normalize=normalize, **kw)
        al = align_sequences(ref, hyp)
        total_err += al.errors
        total_ref += al.ref_len
        per_utt.append(al.error_rate)
        s += al.substitutions
        i_ += al.insertions
        d += al.deletions
        hits += al.hits
    micro = total_err / total_ref if total_ref else float(total_err)
    macro = statistics.fmean(per_utt) if per_utt else 0.0
    return {
        "micro": micro, "macro": macro, "errors": total_err,
        "ref_units": total_ref, "substitutions": s, "insertions": i_,
        "deletions": d, "hits": hits, "utterances": len(pairs),
    }


def corpus_wer(pairs: Sequence[Tuple[str, str]], *, normalize: bool = True,
               **kw) -> Dict[str, float]:
    """Corpus WER: ``micro`` (pooled errors / pooled ref words, the
    standard headline number) and ``macro`` (mean per-utterance WER)."""
    return _corpus_rate(list(pairs), "word", normalize, kw)


def corpus_cer(pairs: Sequence[Tuple[str, str]], *, normalize: bool = True,
               **kw) -> Dict[str, float]:
    """Corpus CER with the same micro/macro convention as :func:`corpus_wer`."""
    return _corpus_rate(list(pairs), "char", normalize, kw)


def bootstrap_wer_ci(pairs: Sequence[Tuple[str, str]], *, n_resamples: int = 1000,
                     confidence: float = 0.95, seed: int = 13,
                     normalize: bool = True, **kw) -> Tuple[float, float, float]:
    """Bootstrap (utterance-resampling) CI for micro corpus WER.

    Returns ``(point_estimate, lower, upper)``.  Useful for deciding
    whether a WER difference between two systems / dialects is real.
    """
    pairs = list(pairs)
    if not pairs:
        return 0.0, 0.0, 0.0
    # Precompute per-utterance (errors, ref_len) once; resampling is then cheap.
    stats = []
    for ref_text, hyp_text in pairs:
        al = align_sequences(
            tokenize_words(ref_text, normalize=normalize, **kw),
            tokenize_words(hyp_text, normalize=normalize, **kw),
        )
        stats.append((al.errors, al.ref_len))
    point = sum(e for e, _ in stats) / max(1, sum(r for _, r in stats))
    rng = random.Random(seed)
    n = len(stats)
    estimates = []
    for _ in range(n_resamples):
        err = ref = 0
        for _ in range(n):
            e, r = stats[rng.randrange(n)]
            err += e
            ref += r
        estimates.append(err / ref if ref else 0.0)
    estimates.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = estimates[int(alpha * len(estimates))]
    hi = estimates[min(len(estimates) - 1, int((1 - alpha) * len(estimates)))]
    return point, lo, hi


def substitution_confusions(
    pairs: Sequence[Tuple[str, str]], *, top_n: int = 20,
    normalize: bool = True, **kw
) -> List[Tuple[Tuple[str, str], int]]:
    """Most frequent (reference_word -> hypothesis_word) substitutions."""
    counter: Counter = Counter()
    for ref_text, hyp_text in pairs:
        al = align_sequences(
            tokenize_words(ref_text, normalize=normalize, **kw),
            tokenize_words(hyp_text, normalize=normalize, **kw),
        )
        for op, r, h in al.ops:
            if op == SUB and r is not None and h is not None:
                counter[(r, h)] += 1
    return counter.most_common(top_n)


# ---------------------------------------------------------------------------
# Per-dialect report
# ---------------------------------------------------------------------------

@dataclass
class DialectStats:
    dialect: str
    utterances: int = 0
    ref_words: int = 0
    errors: int = 0
    substitutions: int = 0
    insertions: int = 0
    deletions: int = 0
    char_errors: int = 0
    ref_chars: int = 0
    exact_matches: int = 0
    _wer_sum: float = 0.0
    _conf_sum: float = 0.0
    _conf_n: int = 0

    @property
    def wer(self) -> float:
        """Micro WER for the dialect."""
        return self.errors / self.ref_words if self.ref_words else float(self.errors)

    @property
    def cer(self) -> float:
        return self.char_errors / self.ref_chars if self.ref_chars else float(self.char_errors)

    @property
    def macro_wer(self) -> float:
        return self._wer_sum / self.utterances if self.utterances else 0.0

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.utterances if self.utterances else 0.0

    @property
    def mean_confidence(self) -> Optional[float]:
        return self._conf_sum / self._conf_n if self._conf_n else None


def _record_field(record, name, default=None):
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def per_dialect_report(records: Iterable, *, normalize: bool = True,
                       **kw) -> Dict[str, DialectStats]:
    """Group scored records by dialect.

    Each record is a mapping (or object) with ``reference`` (or ``ref``),
    ``hypothesis`` (or ``hyp``), ``dialect`` and optionally
    ``confidence``.  Returns ``{dialect: DialectStats}`` sorted by WER
    descending, so the worst-served dialect is first.
    """
    groups: Dict[str, DialectStats] = {}
    for record in records:
        ref = _record_field(record, "reference", _record_field(record, "ref", ""))
        hyp = _record_field(record, "hypothesis", _record_field(record, "hyp", ""))
        dialect = str(_record_field(record, "dialect", "unknown") or "unknown")
        score = score_pair(ref or "", hyp or "", normalize=normalize, **kw)
        st = groups.setdefault(dialect, DialectStats(dialect=dialect))
        st.utterances += 1
        st.ref_words += score.ref_words
        st.errors += score.errors
        st.substitutions += score.substitutions
        st.insertions += score.insertions
        st.deletions += score.deletions
        st.char_errors += score.char_alignment.errors
        st.ref_chars += score.ref_chars
        st.exact_matches += int(score.exact_match)
        st._wer_sum += score.wer
        conf = _record_field(record, "confidence")
        if conf is not None:
            st._conf_sum += float(conf)
            st._conf_n += 1
    return dict(sorted(groups.items(), key=lambda kv: kv[1].wer, reverse=True))


def format_dialect_report(report: Mapping[str, DialectStats]) -> str:
    """Render :func:`per_dialect_report` output as a fixed-width table."""
    header = (f"{'dialect':<12} {'utts':>5} {'WER%':>7} {'CER%':>7} "
              f"{'S':>5} {'I':>5} {'D':>5} {'exact%':>7} {'conf':>6}")
    lines = [header, "-" * len(header)]
    for st in report.values():
        conf = f"{st.mean_confidence:.3f}" if st.mean_confidence is not None else "-"
        lines.append(
            f"{st.dialect:<12} {st.utterances:>5} {100 * st.wer:>7.2f} "
            f"{100 * st.cer:>7.2f} {st.substitutions:>5} {st.insertions:>5} "
            f"{st.deletions:>5} {100 * st.exact_match_rate:>7.1f} {conf:>6}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Confidence calibration
# ---------------------------------------------------------------------------

@dataclass
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float  # fraction correct (or mean word accuracy) in the bin

    @property
    def gap(self) -> float:
        return abs(self.accuracy - self.mean_confidence)


def _as_conf_correct(item, normalize: bool, kw) -> Tuple[float, float]:
    """Coerce an item to (confidence, correctness in [0, 1]).

    Accepts ``(confidence, correct)`` pairs, or mappings with
    ``confidence`` plus either ``correct`` or ``reference``/``hypothesis``
    (correctness = word accuracy, clipped at 0).
    """
    if isinstance(item, Mapping):
        conf = float(item["confidence"])
        if "correct" in item:
            return conf, float(bool(item["correct"]))
        ref = item.get("reference", item.get("ref", ""))
        hyp = item.get("hypothesis", item.get("hyp", ""))
        return conf, max(0.0, 1.0 - wer(ref, hyp, normalize=normalize, **kw))
    conf, correct = item
    if isinstance(correct, bool):
        return float(conf), float(correct)
    return float(conf), float(correct)


def calibration_bins(items: Iterable, *, n_bins: int = 10,
                     normalize: bool = True, **kw) -> List[CalibrationBin]:
    """Reliability-diagram bins over equal-width confidence intervals."""
    pairs = [_as_conf_correct(it, normalize, kw) for it in items]
    bins: List[CalibrationBin] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [(c, y) for c, y in pairs
                   if lo <= c < hi or (b == n_bins - 1 and c == 1.0)]
        if members:
            bins.append(CalibrationBin(
                lower=lo, upper=hi, count=len(members),
                mean_confidence=statistics.fmean(c for c, _ in members),
                accuracy=statistics.fmean(y for _, y in members),
            ))
        else:
            bins.append(CalibrationBin(lo, hi, 0, (lo + hi) / 2, 0.0))
    return bins


def expected_calibration_error(items: Iterable, *, n_bins: int = 10,
                               normalize: bool = True, **kw) -> float:
    """ECE: count-weighted mean |accuracy - confidence| over bins."""
    items = list(items)
    if not items:
        return 0.0
    bins = calibration_bins(items, n_bins=n_bins, normalize=normalize, **kw)
    total = sum(b.count for b in bins)
    return sum(b.count * b.gap for b in bins) / total if total else 0.0


def maximum_calibration_error(items: Iterable, *, n_bins: int = 10,
                              normalize: bool = True, **kw) -> float:
    """MCE: worst non-empty bin gap."""
    bins = calibration_bins(items, n_bins=n_bins, normalize=normalize, **kw)
    gaps = [b.gap for b in bins if b.count]
    return max(gaps) if gaps else 0.0


def brier_score(items: Iterable, *, normalize: bool = True, **kw) -> float:
    """Mean squared error between confidence and correctness (lower=better)."""
    pairs = [_as_conf_correct(it, normalize, kw) for it in items]
    if not pairs:
        return 0.0
    return statistics.fmean((c - y) ** 2 for c, y in pairs)


def log_loss(items: Iterable, *, eps: float = 1e-15,
             normalize: bool = True, **kw) -> float:
    """Binary log-loss of confidence vs correctness (lower=better)."""
    pairs = [_as_conf_correct(it, normalize, kw) for it in items]
    if not pairs:
        return 0.0
    total = 0.0
    for conf, y in pairs:
        p = min(1 - eps, max(eps, conf))
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(pairs)


def calibration_report(items: Iterable, *, n_bins: int = 10,
                       normalize: bool = True, **kw) -> Dict:
    """Full calibration summary: ECE, MCE, Brier, log-loss, bins, bias.

    ``bias`` > 0 means the system is over-confident on average.
    """
    items = list(items)
    pairs = [_as_conf_correct(it, normalize, kw) for it in items]
    bins = calibration_bins(items, n_bins=n_bins, normalize=normalize, **kw)
    return {
        "count": len(pairs),
        "mean_confidence": statistics.fmean(c for c, _ in pairs) if pairs else 0.0,
        "accuracy": statistics.fmean(y for _, y in pairs) if pairs else 0.0,
        "bias": (statistics.fmean(c for c, _ in pairs)
                 - statistics.fmean(y for _, y in pairs)) if pairs else 0.0,
        "ece": expected_calibration_error(items, n_bins=n_bins,
                                          normalize=normalize, **kw),
        "mce": maximum_calibration_error(items, n_bins=n_bins,
                                         normalize=normalize, **kw),
        "brier": brier_score(items, normalize=normalize, **kw),
        "log_loss": log_loss(items, normalize=normalize, **kw),
        "bins": bins,
    }


# ---------------------------------------------------------------------------
# N-best oracle WER
# ---------------------------------------------------------------------------

def oracle_wer(reference: str, hypotheses: Sequence[str], *,
               normalize: bool = True, **kw) -> Tuple[float, int]:
    """Best WER achievable by picking any hypothesis in the n-best list.

    Returns ``(oracle_wer, best_index)``; ``(-1 index)`` for an empty list.
    """
    if not hypotheses:
        return wer(reference, "", normalize=normalize, **kw), -1
    scored = [(wer(reference, h, normalize=normalize, **kw), idx)
              for idx, h in enumerate(hypotheses)]
    return min(scored)


def nbest_report(records: Iterable, *, normalize: bool = True, **kw) -> Dict:
    """1-best vs oracle WER over a corpus of n-best lists.

    Each record: mapping with ``reference``/``ref`` and
    ``hypotheses``/``nbest`` (list, best first).  ``oracle_gain`` is how
    much WER a perfect reranker could still win; ``coverage`` is the
    fraction of utterances whose exact reference is in the list.
    """
    first_pairs: List[Tuple[str, str]] = []
    oracle_pairs: List[Tuple[str, str]] = []
    covered = total = 0
    for record in records:
        ref = _record_field(record, "reference", _record_field(record, "ref", "")) or ""
        hyps = (_record_field(record, "hypotheses")
                or _record_field(record, "nbest") or [])
        hyps = list(hyps)
        total += 1
        first_pairs.append((ref, hyps[0] if hyps else ""))
        _, best_idx = oracle_wer(ref, hyps, normalize=normalize, **kw)
        oracle_pairs.append((ref, hyps[best_idx] if best_idx >= 0 else ""))
        ref_norm = normalize_arabic(ref, **kw) if normalize else ref
        if any((normalize_arabic(h, **kw) if normalize else h) == ref_norm
               for h in hyps):
            covered += 1
    first = corpus_wer(first_pairs, normalize=normalize, **kw)["micro"]
    oracle = corpus_wer(oracle_pairs, normalize=normalize, **kw)["micro"]
    return {
        "utterances": total,
        "first_best_wer": first,
        "oracle_wer": oracle,
        "oracle_gain": first - oracle,
        "coverage": covered / total if total else 0.0,
    }


# ---------------------------------------------------------------------------
# Latency / real-time factor
# ---------------------------------------------------------------------------

def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """RTF = processing time / audio duration.  RTF < 1 is faster than real time."""
    if audio_seconds <= 0:
        raise ValueError("audio_seconds must be positive")
    return processing_seconds / audio_seconds


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


@dataclass
class LatencyStats:
    count: int
    mean_latency: float
    median_latency: float
    p90_latency: float
    p95_latency: float
    p99_latency: float
    min_latency: float
    max_latency: float
    mean_rtf: Optional[float]
    median_rtf: Optional[float]
    p95_rtf: Optional[float]
    total_audio_seconds: float
    total_processing_seconds: float
    throughput_x_realtime: Optional[float]  # audio seconds per wall second

    @property
    def faster_than_realtime(self) -> bool:
        return self.mean_rtf is not None and self.mean_rtf < 1.0


def latency_stats(records: Iterable) -> LatencyStats:
    """Latency/RTF summary.

    Each record is a mapping/object with ``latency`` (or
    ``processing_seconds``) and optionally ``audio_seconds`` (or
    ``duration``).  Plain numbers are treated as latencies with no
    audio duration (RTF fields then ``None``).
    """
    latencies: List[float] = []
    rtfs: List[float] = []
    total_audio = 0.0
    total_proc = 0.0
    for record in records:
        if isinstance(record, (int, float)):
            lat, audio = float(record), None
        else:
            lat = _record_field(record, "latency",
                                _record_field(record, "processing_seconds"))
            audio = _record_field(record, "audio_seconds",
                                  _record_field(record, "duration"))
            lat = float(lat) if lat is not None else 0.0
            audio = float(audio) if audio is not None else None
        latencies.append(lat)
        total_proc += lat
        if audio:
            total_audio += audio
            rtfs.append(lat / audio)
    if not latencies:
        return LatencyStats(0, 0, 0, 0, 0, 0, 0, 0, None, None, None, 0.0, 0.0, None)
    ordered = sorted(latencies)
    ordered_rtf = sorted(rtfs)
    return LatencyStats(
        count=len(latencies),
        mean_latency=statistics.fmean(latencies),
        median_latency=statistics.median(latencies),
        p90_latency=_percentile(ordered, 90),
        p95_latency=_percentile(ordered, 95),
        p99_latency=_percentile(ordered, 99),
        min_latency=ordered[0],
        max_latency=ordered[-1],
        mean_rtf=statistics.fmean(rtfs) if rtfs else None,
        median_rtf=statistics.median(rtfs) if rtfs else None,
        p95_rtf=_percentile(ordered_rtf, 95) if rtfs else None,
        total_audio_seconds=total_audio,
        total_processing_seconds=total_proc,
        throughput_x_realtime=(total_audio / total_proc) if total_proc > 0 and total_audio else None,
    )


# ---------------------------------------------------------------------------
# Synthetic hypothesis generator
# ---------------------------------------------------------------------------

# Phonetic / orthographic confusions typical of Arabic ASR, per dialect.
# Applied at character level inside a word, or as whole-word swaps below.
_CHAR_CONFUSIONS: Dict[str, List[str]] = {
    "س": ["ص", "ث"], "ص": ["س"], "ث": ["س", "ت"], "ذ": ["ز", "د"],
    "ز": ["ذ"], "ت": ["ط"], "ط": ["ت"], "د": ["ض"], "ض": ["د", "ظ"],
    "ظ": ["ض", "ز"], "ق": ["ك", "ء", "ج"], "ك": ["ق"], "ح": ["ه"],
    "ه": ["ح"], "ع": ["ء"], "غ": ["خ"], "خ": ["غ"], "ج": ["ش", "د"],
    "ش": ["ج"], "ن": ["م"], "م": ["ن"], "ل": ["ر"], "ر": ["ل"],
    "ف": ["ث"], "ب": ["م"], "ي": ["ى"], "ى": ["ي"], "ة": ["ه"], "ه_": [],
}
_WORD_CONFUSIONS: Dict[str, List[str]] = {
    "في": ["فيه", "من"], "من": ["في", "عن"], "على": ["علي", "إلى"],
    "إلى": ["على", "الي"], "أن": ["إن"], "إن": ["أن"], "ما": ["لا", "مش"],
    "لا": ["ما"], "هو": ["هي"], "هي": ["هو"], "كان": ["كانت"],
    "قال": ["قام", "كان"], "يوم": ["نوم", "قوم"], "باب": ["ناب"],
    "كتاب": ["كلام"], "مدرسة": ["مدرسه"], "السلام": ["الكلام"],
    "صباح": ["صباحا"], "شكرا": ["شكرن"], "جدا": ["جدة"],
    "كثير": ["كبير"], "كبير": ["كثير"], "صغير": ["صقير"],
    "جديد": ["حديد"], "سعيد": ["بعيد"], "قريب": ["غريب"],
    "البيت": ["البيض"], "الوقت": ["الوقط"], "الناس": ["الناس"],
    "عندي": ["عنده"], "عنده": ["عندي"], "معي": ["معه"],
    "الآن": ["الان"], "غدا": ["غداء"], "أمس": ["امس"],
    "ثلاثة": ["ثلاث"], "خمسة": ["خمس"], "عشرة": ["عشر"],
}
_FILLER_INSERTIONS = ["يعني", "اه", "طيب", "امم", "كده", "يعني"]
_DIALECT_INSERTIONS = {
    "egyptian": ["كده", "يعني", "اوي", "بقى"],
    "levantine": ["يعني", "هيك", "شو"],
    "gulf": ["يعني", "ترى", "زين"],
    "maghrebi": ["يعني", "بزاف", "واخا"],
    "msa": ["يعني", "أيضا"],
}
# Dialect difficulty multipliers: maghrebi/gulf references are typically
# recognised worse by MSA-trained systems, etc.  Purely for benchmarking.
_DIALECT_ERROR_SCALE = {
    "msa": 0.8, "egyptian": 1.0, "levantine": 1.05, "gulf": 1.15,
    "iraqi": 1.1, "sudanese": 1.2, "maghrebi": 1.35,
}


class SyntheticHypothesisGenerator:
    """Seeded generator of plausible ASR hypotheses from references.

    Corrupts each reference word independently with substitution /
    deletion probabilities, inserts filler words with the insertion
    probability, and simulates a (roughly calibrated, slightly
    over-confident) confidence plus latency/RTF figures.  Deterministic
    for a given seed, so benchmarks are reproducible.
    """

    def __init__(self, *, seed: int = 42, substitution_rate: float = 0.06,
                 deletion_rate: float = 0.03, insertion_rate: float = 0.02,
                 overconfidence: float = 0.05, base_rtf: float = 0.25):
        for name, rate in (("substitution_rate", substitution_rate),
                           ("deletion_rate", deletion_rate),
                           ("insertion_rate", insertion_rate)):
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.rng = random.Random(seed)
        self.substitution_rate = substitution_rate
        self.deletion_rate = deletion_rate
        self.insertion_rate = insertion_rate
        self.overconfidence = overconfidence
        self.base_rtf = base_rtf

    # -- corruption primitives ------------------------------------------------
    def _mutate_word(self, word: str) -> str:
        if word in _WORD_CONFUSIONS and self.rng.random() < 0.7:
            return self.rng.choice(_WORD_CONFUSIONS[word])
        positions = [i for i, ch in enumerate(word) if _CHAR_CONFUSIONS.get(ch)]
        if not positions:
            return word + self.rng.choice(["ا", "ه", "ي"])
        i = self.rng.choice(positions)
        replacement = self.rng.choice(_CHAR_CONFUSIONS[word[i]])
        return word[:i] + replacement + word[i + 1:]

    def generate(self, reference: str, *, dialect: str = "msa") -> str:
        """One synthetic hypothesis for ``reference``."""
        scale = _DIALECT_ERROR_SCALE.get(dialect, 1.0)
        sub_p = min(0.95, self.substitution_rate * scale)
        del_p = min(0.95, self.deletion_rate * scale)
        ins_p = min(0.95, self.insertion_rate * scale)
        fillers = _DIALECT_INSERTIONS.get(dialect, _FILLER_INSERTIONS)
        out: List[str] = []
        for word in reference.split():
            if self.rng.random() < ins_p:
                out.append(self.rng.choice(fillers))
            roll = self.rng.random()
            if roll < del_p:
                continue
            if roll < del_p + sub_p:
                out.append(self._mutate_word(word))
            else:
                out.append(word)
        if self.rng.random() < ins_p:
            out.append(self.rng.choice(fillers))
        return " ".join(out)

    def generate_nbest(self, reference: str, n: int = 5, *,
                       dialect: str = "msa") -> List[str]:
        """An n-best list: independent corruptions, best (least corrupted
        in expectation) first is *not* guaranteed -- callers get raw
        samples sorted by simulated confidence, like a real decoder."""
        hyps = [self.generate(reference, dialect=dialect) for _ in range(n)]
        # Deduplicate while preserving order, then refill if needed.
        seen: List[str] = []
        for h in hyps:
            if h not in seen:
                seen.append(h)
        attempts = 0
        while len(seen) < n and attempts < 20:
            h = self.generate(reference, dialect=dialect)
            if h not in seen:
                seen.append(h)
            attempts += 1
        return seen[:n]

    def simulate_confidence(self, reference: str, hypothesis: str) -> float:
        """Confidence correlated with true word accuracy (+ overconfidence)."""
        accuracy = max(0.0, 1.0 - wer(reference, hypothesis))
        noise = self.rng.gauss(0.0, 0.06)
        conf = accuracy + self.overconfidence + noise
        return round(min(0.999, max(0.01, conf)), 4)

    def simulate_latency(self, reference: str) -> Tuple[float, float]:
        """Return ``(processing_seconds, audio_seconds)`` for an utterance.

        Audio duration assumes ~2.4 Arabic words/second; processing time
        is ``base_rtf`` of that with log-normal jitter.
        """
        words = max(1, len(reference.split()))
        audio = words / 2.4
        jitter = math.exp(self.rng.gauss(0.0, 0.25))
        return round(audio * self.base_rtf * jitter, 4), round(audio, 4)

    def generate_corpus(self, references: Sequence[str], *,
                        dialects: Optional[Sequence[str]] = None) -> List[Dict]:
        """Benchmark records ready for the report functions above."""
        records = []
        for idx, ref in enumerate(references):
            dialect = dialects[idx] if dialects else "msa"
            hyp = self.generate(ref, dialect=dialect)
            proc, audio = self.simulate_latency(ref)
            records.append({
                "reference": ref,
                "hypothesis": hyp,
                "dialect": dialect,
                "confidence": self.simulate_confidence(ref, hyp),
                "latency": proc,
                "audio_seconds": audio,
            })
        return records


if __name__ == "__main__":  # pragma: no cover - manual smoke demo
    refs = [
        "السلام عليكم ورحمة الله وبركاته",
        "عندي خمسة كتب في المكتبة",
        "ذهب الطالب إلى المدرسة في الصباح",
        "السعر خمسة وعشرون جنيها فقط",
    ]
    gen = SyntheticHypothesisGenerator(seed=7)
    records = gen.generate_corpus(refs, dialects=["msa", "egyptian", "levantine", "gulf"])
    for rec in records:
        s = score_pair(rec["reference"], rec["hypothesis"])
        print(f"WER={s.wer:.3f} CER={s.cer:.3f} S={s.substitutions} "
              f"I={s.insertions} D={s.deletions}  hyp={rec['hypothesis']}")
    print(format_dialect_report(per_dialect_report(records)))
    print("calibration:", {k: v for k, v in calibration_report(records).items()
                           if k != "bins"})
