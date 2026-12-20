"""Arabic dialect identification -- pure Python stdlib, honest demo system.

Approach
--------
A from-scratch multinomial Naive Bayes classifier over three feature views:

1. **Word unigrams / bigrams** of orthographically normalised text.
2. **Character n-grams** (3--5, word-boundary padded), which capture
   dialectal morphology and spelling habits (e.g. Iraqi ``چ/گ``, Maghrebi
   verb prefixes, Egyptian ``عايز``-style spellings).
3. A **marker lexicon** bonus: hand-curated, strongly diagnostic words per
   dialect (``دلوقتي`` Egyptian, ``هلق`` Levantine, ``الحين`` Gulf,
   ``دابا`` Maghrebi, ``هسه`` Iraqi, ``لقد/سوف`` MSA ...).  The lexicon is
   a transparent prior, not a hidden rule that overrides the model: its
   weight is a constructor parameter and its contribution is reported by
   :meth:`DialectClassifier.explain`.

Training data ships in ``data/dialect_examples.jsonl``: 330 short sentences
(55 per dialect) hand-written for this demo platform.  They are *synthetic
demo data*, not a scraped corpus, and cross-validation numbers measured on
them describe separability of this demo set -- not real-world accuracy on
unseen social-media text.  The report function states this explicitly.

Also provided:

* ``normalize_to_msa`` -- dialect-word -> MSA mapping for common words
  (a lexicon substitution, honestly labelled as such; it does not do
  syntactic rewriting).
* ``detect_code_switching`` -- Arabic/English span segmentation with
  per-span and overall script ratios and switch points.
* ``cross_validate`` / ``evaluation_report`` -- stratified k-fold CV with
  per-dialect precision/recall/F1 and a confusion matrix.

No third-party dependencies; only the standard library.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "DIALECTS",
    "DIALECT_NAMES_AR",
    "MARKER_LEXICON",
    "MSA_NORMALIZATION",
    "DialectClassifier",
    "Prediction",
    "CodeSwitchResult",
    "Span",
    "normalize_text",
    "tokenize",
    "char_ngrams",
    "word_features",
    "load_examples",
    "default_data_path",
    "train_default",
    "identify_dialect",
    "detect_dialect",
    "classify_dialect",
    "normalize_to_msa",
    "normalize_to_msa_detailed",
    "detect_code_switching",
    "cross_validate",
    "evaluation_report",
    "dialect_profile",
]

#: The six classes, in a stable order used everywhere (confusion matrix etc.).
DIALECTS: Tuple[str, ...] = (
    "msa",
    "egyptian",
    "levantine",
    "gulf",
    "maghrebi",
    "iraqi",
)

DIALECT_NAMES_AR: Dict[str, str] = {
    "msa": "الفصحى",
    "egyptian": "المصرية",
    "levantine": "الشامية",
    "gulf": "الخليجية",
    "maghrebi": "المغاربية",
    "iraqi": "العراقية",
}

# ---------------------------------------------------------------------------
# Marker lexicon: strongly diagnostic words per dialect.
# Words shared by several dialects are listed under each, but with the
# understanding that only distinctive combinations should dominate; the
# Naive Bayes word/char models carry most of the weight.
# ---------------------------------------------------------------------------
MARKER_LEXICON: Dict[str, Tuple[str, ...]] = {
    "msa": (
        "لقد", "سوف", "الذي", "التي", "الذين", "هذا", "هذه", "يجب", "يمكن",
        "أيضا", "بالإضافة", "حيث", "بينما", "وفقا", "أعلن", "ذكر", "أوضح",
        "يتم", "خلال", "لدى", "نحو", "بشأن", "لاسيما", "إذ", "أكد", "تشير",
        "يتضمن", "تتضمن", "المتعلقة", "المختصة", "المقبلة", "الراهنة",
        "مؤخرا", "وفق", "إجراء", "إجراءات", "تحقيق", "أهداف", "معايير",
    ),
    "egyptian": (
        "عايز", "عايزة", "كده", "أوي", "اوي", "علشان", "عشان", "دلوقتي",
        "إزيك", "ازيك", "عامل", "إيه", "ايه", "مش", "مفيش", "كمان", "برضه",
        "معلش", "ازاي", "ليه", "فين", "امتى", "حاجة", "خالص", "يلا", "بص",
        "كويس", "ماشي", "شوية", "حاجات", "النهاردة", "بكرة", "صاحبي",
        "عايزين", "هروح", "مش قادر", "وحشني", "اتأخرت", "بايظة",
    ),
    "levantine": (
        "بدي", "بدك", "هيك", "هلق", "شو", "ليش", "وين", "كيفك", "منيح",
        "كتير", "هيدا", "هيدي", "هيدي", "رح", "عم", "لسا", "بكير", "شوي",
        "عنجد", "فيك", "فيي", "خيي", "زلمة", "غراض", "عالسوق", "مبارح",
        "بكرا", "يعتم", "بيزبط", "ما بيصير", "أخبارك", "هالصيف", "بدو",
    ),
    "gulf": (
        "أبغى", "ابغى", "وش", "شلونك", "الحين", "وايد", "زين", "يبغى",
        "أبي", "ابي", "كذا", "مرة", "ما أدري", "شلون", "عساك", "أبشر",
        "الغالي", "الدوام", "السالفة", "هالمشروع", "برا", "عشان", "طيب",
        "خلاص", "يبغى له", "وش رايك", "وش فيك", "نورت", "هلا والله",
    ),
    "maghrebi": (
        "بغيت", "بزاف", "دابا", "كيفاش", "علاش", "شنو", "مزيان", "واخا",
        "صافي", "غادي", "ديال", "هاد", "هادي", "كاين", "ما كاينش", "بصح",
        "راني", "خويا", "صحيت", "لاباس", "خبارك", "كنفكر", "مازال",
        "خاصنا", "سالينا", "عاونتني", "عييت", "الحوايج", "معطلين",
        "نتعاونو", "نكملو", "بان ليك",
    ),
    "iraqi": (
        "هسه", "هوايه", "هواية", "كلش", "خوش", "عيني", "يابه", "ماكو",
        "أكو", "اكو", "راح", "شكد", "منين", "عليمن", "شبيك", "هيچي",
        "أگدر", "أگلك", "چنت", "السوگ", "باچر", "الوكت", "تحچي",
        "شخبارك", "غراض", "بعدين", "أريد", "شلونك", "حبيبي", "يم أهلي",
    ),
}

# ---------------------------------------------------------------------------
# Dialect -> MSA lexical normalisation.
# Keys are normalised forms (see normalize_text).  Values are MSA words.
# This is a word-substitution table for common items only; unknown words
# pass through unchanged and are reported by the detailed variant.
# ---------------------------------------------------------------------------
MSA_NORMALIZATION: Dict[str, str] = {
    # Egyptian
    "عايز": "أريد", "عايزة": "تريد", "عايزين": "نريد", "دلوقتي": "الآن",
    "علشان": "لأن", "عشان": "لأن", "كده": "هكذا", "أوي": "جدا",
    "اوي": "جدا", "مش": "ليس", "مفيش": "لا يوجد", "إيه": "ماذا",
    "ايه": "ماذا", "ازاي": "كيف", "إزيك": "كيف حالك", "ازيك": "كيف حالك",
    "ليه": "لماذا", "فين": "أين", "امتى": "متى", "حاجة": "شيء",
    "حاجات": "أشياء", "كمان": "أيضا", "برضه": "أيضا", "معلش": "لا بأس",
    "النهاردة": "اليوم", "بكرة": "غدا", "شوية": "قليلا", "خالص": "تماما",
    "كويس": "جيد", "ماشي": "حسنا", "بص": "انظر", "يلا": "هيا",
    "عامل": "كيف", "صاحبي": "صديقي", "هروح": "سأذهب", "وحشني": "اشتقت إليه",
    # Levantine
    "بدي": "أريد", "بدك": "تريد", "بدو": "يريد", "هيك": "هكذا",
    "هلق": "الآن", "شو": "ماذا", "ليش": "لماذا", "وين": "أين",
    "كيفك": "كيف حالك", "منيح": "جيد", "كتير": "كثيرا", "هيدا": "هذا",
    "هيدي": "هذه", "رح": "سوف", "عم": "الآن", "لسا": "ما زال",
    "بكير": "مبكرا", "شوي": "قليلا", "عنجد": "حقا", "فيك": "يمكنك",
    "فيي": "يمكنني", "غراض": "أغراض", "مبارح": "أمس", "بكرا": "غدا",
    "خيي": "أخي", "زلمة": "رجل", "أخبارك": "أخبارك",
    # Gulf
    "أبغى": "أريد", "ابغى": "أريد", "أبي": "أريد", "ابي": "أريد",
    "وش": "ماذا", "شلونك": "كيف حالك", "شلون": "كيف", "الحين": "الآن",
    "وايد": "كثيرا", "زين": "جيد", "كذا": "هكذا", "مرة": "جدا",
    "عساك": "عسى أن تكون", "أبشر": "أبشر", "الدوام": "العمل",
    "السالفة": "القصة", "برا": "خارجا", "خلاص": "انتهى", "يبغى": "يريد",
    # Maghrebi
    "بغيت": "أردت", "بزاف": "كثيرا", "دابا": "الآن", "كيفاش": "كيف",
    "علاش": "لماذا", "شنو": "ماذا", "مزيان": "جيد", "واخا": "حسنا",
    "صافي": "انتهى", "غادي": "سوف", "ديال": "خاص بـ", "هاد": "هذا",
    "هادي": "هذه", "كاين": "يوجد", "بصح": "حقا", "راني": "إنني",
    "خويا": "أخي", "صحيت": "شكرا", "لاباس": "لا بأس", "خبارك": "أخبارك",
    "مازال": "ما زال", "خاصنا": "يجب علينا", "سالينا": "انتهينا",
    "عييت": "تعبت", "الحوايج": "الأغراض", "فين": "أين",
    # Iraqi
    "هسه": "الآن", "هوايه": "كثيرا", "هواية": "كثيرا", "كلش": "جدا",
    "خوش": "جيد", "عيني": "عزيزي", "يابه": "يا هذا", "ماكو": "لا يوجد",
    "أكو": "يوجد", "اكو": "يوجد", "راح": "سوف", "شكد": "كم",
    "منين": "من أين", "عليمن": "على من", "شبيك": "ما بك",
    "هيچي": "هكذا", "أگدر": "أستطيع", "چنت": "كنت", "السوگ": "السوق",
    "باچر": "غدا", "الوكت": "الوقت", "تحچي": "تتكلم", "شخبارك": "ما أخبارك",
    "أريد": "أريد", "بعدين": "لاحقا",
    # Shared colloquial
    "يعني": "يعني", "طيب": "حسنا", "تمام": "حسنا", "أهلا": "أهلا",
}

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_text(text: str) -> str:
    """Orthographic normalisation used before feature extraction.

    Removes diacritics/tatweel, unifies alef forms to bare alef, alef
    maksura to ya, and teh marbuta is *kept* (it carries dialect signal in
    spelling).  Iraqi/Maghrebi letters (چ گ ڤ پ) are preserved.
    """
    if not text:
        return ""
    text = _DIACRITICS.sub("", text)
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    return text.strip().lower()


def tokenize(text: str) -> List[str]:
    """Tokenise into letter sequences of the normalised text."""
    return _TOKEN_RE.findall(normalize_text(text))


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    """Character n-grams with word-boundary padding (``#`` markers)."""
    grams: List[str] = []
    for tok in tokenize(text):
        padded = f"#{tok}#"
        for n in range(n_min, n_max + 1):
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


def word_features(text: str) -> List[str]:
    """Word unigrams + adjacent bigrams (``w1_w2``)."""
    toks = tokenize(text)
    feats = list(toks)
    feats.extend(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
    return feats


@dataclass
class Prediction:
    """One dialect prediction with calibrated-ish confidence."""

    dialect: str
    confidence: float
    top_k: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def dialect_ar(self) -> str:
        return DIALECT_NAMES_AR.get(self.dialect, self.dialect)

    def as_dict(self) -> dict:
        return {
            "dialect": self.dialect,
            "dialect_ar": self.dialect_ar,
            "confidence": round(self.confidence, 6),
            "top_k": [(d, round(p, 6)) for d, p in self.top_k],
        }


class DialectClassifier:
    """Multinomial Naive Bayes over word + char features + lexicon prior.

    Parameters
    ----------
    alpha: Laplace smoothing strength.
    word_weight / char_weight: relative weight of the two NB views.
    lexicon_weight: log-bonus per distinct marker hit (capped per dialect).
    temperature: softmax temperature for confidence; >1 softens the
        notoriously over-confident NB posteriors.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        word_weight: float = 1.0,
        char_weight: float = 0.6,
        lexicon_weight: float = 1.2,
        temperature: float = 6.0,
    ) -> None:
        self.alpha = alpha
        self.word_weight = word_weight
        self.char_weight = char_weight
        self.lexicon_weight = lexicon_weight
        self.temperature = temperature
        self.classes_: List[str] = []
        self._log_prior: Dict[str, float] = {}
        self._word_counts: Dict[str, Counter] = {}
        self._char_counts: Dict[str, Counter] = {}
        self._word_total: Dict[str, int] = {}
        self._char_total: Dict[str, int] = {}
        self._word_vocab: set = set()
        self._char_vocab: set = set()
        self._marker_sets: Dict[str, set] = {
            d: {normalize_text(w) for w in words}
            for d, words in MARKER_LEXICON.items()
        }
        self.n_train_: int = 0

    # -- training ---------------------------------------------------------
    def fit(
        self, texts: Sequence[str], labels: Sequence[str]
    ) -> "DialectClassifier":
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("cannot fit on an empty training set")
        unknown = set(labels) - set(DIALECTS)
        if unknown:
            raise ValueError(f"unknown dialect labels: {sorted(unknown)}")
        self.classes_ = [d for d in DIALECTS if d in set(labels)]
        self._word_counts = {d: Counter() for d in self.classes_}
        self._char_counts = {d: Counter() for d in self.classes_}
        class_counts: Counter = Counter(labels)
        for text, label in zip(texts, labels):
            wf = word_features(text)
            cf = char_ngrams(text)
            self._word_counts[label].update(wf)
            self._char_counts[label].update(cf)
            self._word_vocab.update(wf)
            self._char_vocab.update(cf)
        n = len(texts)
        self.n_train_ = n
        self._log_prior = {
            d: math.log(class_counts[d] / n) for d in self.classes_
        }
        self._word_total = {
            d: sum(self._word_counts[d].values()) for d in self.classes_
        }
        self._char_total = {
            d: sum(self._char_counts[d].values()) for d in self.classes_
        }
        wv = max(len(self._word_vocab), 1)
        cv = max(len(self._char_vocab), 1)
        self._word_logprob = {}
        self._char_logprob = {}
        self._word_default = {}
        self._char_default = {}
        for d in self.classes_:
            wden = self._word_total[d] + self.alpha * wv
            cden = self._char_total[d] + self.alpha * cv
            self._word_logprob[d] = {
                f: math.log((c + self.alpha) / wden)
                for f, c in self._word_counts[d].items()
            }
            self._char_logprob[d] = {
                f: math.log((c + self.alpha) / cden)
                for f, c in self._char_counts[d].items()
            }
            self._word_default[d] = math.log(self.alpha / wden)
            self._char_default[d] = math.log(self.alpha / cden)
        return self

    def fit_examples(
        self, examples: Sequence[dict]
    ) -> "DialectClassifier":
        return self.fit(
            [e["text"] for e in examples], [e["dialect"] for e in examples]
        )

    @property
    def is_fitted(self) -> bool:
        return bool(self.classes_)

    # -- scoring ----------------------------------------------------------
    def _log_scores(self, text: str) -> Dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("classifier is not fitted; call fit() first")
        wf = Counter(word_features(text))
        cf = Counter(char_ngrams(text))
        toks = set(tokenize(text))
        # multi-word markers need a substring check on normalised text
        norm = " " + normalize_text(text) + " "
        scores: Dict[str, float] = {}
        for d in self.classes_:
            score = self._log_prior[d]
            wlp = self._word_logprob[d]
            wdef = self._word_default[d]
            for feat, cnt in wf.items():
                score += self.word_weight * cnt * wlp.get(feat, wdef)
            clp = self._char_logprob[d]
            cdef = self._char_default[d]
            for feat, cnt in cf.items():
                score += self.char_weight * cnt * clp.get(feat, cdef)
            hits = 0
            for marker in self._marker_sets.get(d, set()):
                if " " in marker:
                    if f" {marker} " in norm or marker in norm:
                        hits += 1
                elif marker in toks:
                    hits += 1
            score += self.lexicon_weight * min(hits, 6)
            scores[d] = score
        return scores

    def predict_proba(self, text: str) -> Dict[str, float]:
        """Softmax over temperature/length-scaled log scores (sums to 1).

        NB log-score gaps grow with text length, so dividing by
        ``temperature * sqrt(n_features)`` keeps confidence from saturating
        at 1.0 on long inputs.  Still not a calibrated probability.
        """
        scores = self._log_scores(text)
        n_feat = max(len(word_features(text)) + len(char_ngrams(text)), 1)
        divisor = self.temperature * math.sqrt(n_feat)
        scaled = {d: s / divisor for d, s in scores.items()}
        mx = max(scaled.values())
        exps = {d: math.exp(s - mx) for d, s in scaled.items()}
        total = sum(exps.values()) or 1.0
        return {d: exps[d] / total for d in self.classes_}

    def predict_topk(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        probs = self.predict_proba(text)
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        return ranked[: max(1, min(k, len(ranked)))]

    def predict(self, text: str, top_k: int = 3) -> Prediction:
        ranked = self.predict_topk(text, k=top_k)
        best, conf = ranked[0]
        return Prediction(dialect=best, confidence=conf, top_k=ranked)

    def explain(self, text: str, top_features: int = 8) -> dict:
        """Transparent breakdown: marker hits + most diagnostic words."""
        pred = self.predict(text, top_k=len(self.classes_))
        toks = set(tokenize(text))
        markers = {
            d: sorted(toks & self._marker_sets.get(d, set()))
            for d in self.classes_
        }
        # word log-odds of winner vs runner-up
        ranked = [d for d, _ in pred.top_k]
        winner = ranked[0]
        runner = ranked[1] if len(ranked) > 1 else winner
        wv = max(len(self._word_vocab), 1)
        contributions = []
        for tok in tokenize(text):
            def lp(d: str) -> float:
                num = self._word_counts[d].get(tok, 0) + self.alpha
                den = self._word_total[d] + self.alpha * wv
                return math.log(num / den)
            contributions.append((tok, lp(winner) - lp(runner)))
        contributions.sort(key=lambda kv: -kv[1])
        return {
            "prediction": pred.as_dict(),
            "marker_hits": {d: m for d, m in markers.items() if m},
            "top_word_contributions": contributions[:top_features],
            "note": "lexicon bonus capped at 6 hits/dialect; NB word+char views dominate",
        }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def default_data_path() -> Optional[Path]:
    """Locate ``data/dialect_examples.jsonl`` relative to this file / cwd."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "data" / "dialect_examples.jsonl",
        here.parents[1] / "data" / "dialect_examples.jsonl",
        Path.cwd() / "data" / "dialect_examples.jsonl",
        Path.cwd() / "04_arabic_ai_research" / "data" / "dialect_examples.jsonl",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_examples(path: Optional[str | Path] = None) -> List[dict]:
    """Load labelled examples from JSONL (``{"text":..., "dialect":...}``)."""
    p = Path(path) if path is not None else default_data_path()
    if p is None or not Path(p).is_file():
        raise FileNotFoundError(
            "dialect_examples.jsonl not found; pass an explicit path"
        )
    examples: List[dict] = []
    with open(p, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" not in row or "dialect" not in row:
                raise ValueError(f"{p}:{line_no}: missing text/dialect")
            if row["dialect"] not in DIALECTS:
                raise ValueError(f"{p}:{line_no}: bad dialect {row['dialect']!r}")
            examples.append(row)
    return examples


_DEFAULT_CLF: Optional[DialectClassifier] = None


def train_default(
    path: Optional[str | Path] = None, force: bool = False
) -> DialectClassifier:
    """Train (and cache) a classifier on the bundled demo examples."""
    global _DEFAULT_CLF
    if _DEFAULT_CLF is None or force or path is not None:
        clf = DialectClassifier().fit_examples(load_examples(path))
        if path is None:
            _DEFAULT_CLF = clf
        return clf
    return _DEFAULT_CLF


def identify_dialect(text: str, top_k: int = 3) -> Prediction:
    """Convenience: predict with the default bundled-data classifier."""
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    return train_default().predict(text, top_k=top_k)


# ---------------------------------------------------------------------------
# Dialect -> MSA normalisation
# ---------------------------------------------------------------------------
#: Aliases for sibling-module adapters / alternative naming conventions.
detect_dialect = identify_dialect
classify_dialect = identify_dialect


def normalize_to_msa_detailed(text: str) -> dict:
    """Lexical dialect->MSA substitution with a full replacement log.

    Honest scope: single-word (and a few fixed) substitutions from
    :data:`MSA_NORMALIZATION`; grammar/word order are untouched.
    """
    if not text:
        return {"original": text, "normalized": text, "replacements": [],
                "coverage": 0.0}
    # preserve surrounding punctuation per whitespace token
    out_tokens: List[str] = []
    replacements: List[dict] = []
    word_tokens = 0
    for raw in text.split():
        m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", raw, re.UNICODE)
        lead, core, trail = (m.group(1), m.group(2), m.group(3)) if m else ("", raw, "")
        if not core:
            out_tokens.append(raw)
            continue
        word_tokens += 1
        key = normalize_text(core)
        # mapping keys are stored in mixed orthography; try raw + normalised
        repl = MSA_NORMALIZATION.get(core) or MSA_NORMALIZATION.get(key)
        if repl is None:
            # also try a normalised-key index built on the fly (cached below)
            repl = _NORMALIZED_MSA_INDEX.get(key)
        if repl is not None and repl != core:
            replacements.append({"from": core, "to": repl})
            out_tokens.append(f"{lead}{repl}{trail}")
        else:
            out_tokens.append(raw)
    coverage = (len(replacements) / word_tokens) if word_tokens else 0.0
    return {
        "original": text,
        "normalized": " ".join(out_tokens),
        "replacements": replacements,
        "coverage": round(coverage, 4),
        "note": "lexical substitution only; syntax unchanged",
    }


_NORMALIZED_MSA_INDEX: Dict[str, str] = {
    normalize_text(k): v for k, v in MSA_NORMALIZATION.items()
}


def normalize_to_msa(text: str) -> str:
    """Return the MSA-normalised string (see detailed variant for the log)."""
    return normalize_to_msa_detailed(text)["normalized"]


# ---------------------------------------------------------------------------
# Code-switching detection
# ---------------------------------------------------------------------------
@dataclass
class Span:
    text: str
    script: str  # "arabic" | "english" | "other"
    start: int
    end: int

    def as_dict(self) -> dict:
        return {"text": self.text, "script": self.script,
                "start": self.start, "end": self.end}


@dataclass
class CodeSwitchResult:
    spans: List[Span]
    arabic_ratio: float
    english_ratio: float
    other_ratio: float
    switch_points: List[int]
    is_code_switched: bool
    dominant: str

    def as_dict(self) -> dict:
        return {
            "spans": [s.as_dict() for s in self.spans],
            "arabic_ratio": round(self.arabic_ratio, 4),
            "english_ratio": round(self.english_ratio, 4),
            "other_ratio": round(self.other_ratio, 4),
            "switch_points": self.switch_points,
            "n_switches": len(self.switch_points),
            "is_code_switched": self.is_code_switched,
            "dominant": self.dominant,
        }


def _char_script(ch: str) -> str:
    if _ARABIC_RE.match(ch):
        return "arabic"
    if _LATIN_RE.match(ch):
        return "english"
    return "other"


def detect_code_switching(text: str) -> CodeSwitchResult:
    """Segment text into Arabic/English/other spans.

    Ratios are computed over alphabetic characters only (spaces,
    punctuation and digits are ``other`` spans but excluded from the
    Arabic/English denominator -- see ``other_ratio`` for their share of
    all characters).  A switch point is the character offset where the
    script changes between two alphabetic spans.
    """
    if not text:
        return CodeSwitchResult([], 0.0, 0.0, 0.0, [], False, "other")
    spans: List[Span] = []
    start = 0
    current = _char_script(text[0])
    for i in range(1, len(text)):
        script = _char_script(text[i])
        if script != current:
            spans.append(Span(text[start:i], current, start, i))
            start, current = i, script
    spans.append(Span(text[start:], current, start, len(text)))

    counts = Counter()
    for ch in text:
        counts[_char_script(ch)] += 1
    alpha = counts["arabic"] + counts["english"]
    arabic_ratio = counts["arabic"] / alpha if alpha else 0.0
    english_ratio = counts["english"] / alpha if alpha else 0.0
    other_ratio = counts["other"] / len(text) if text else 0.0

    alpha_spans = [s for s in spans if s.script in ("arabic", "english")]
    switch_points = [
        alpha_spans[i].start
        for i in range(1, len(alpha_spans))
        if alpha_spans[i].script != alpha_spans[i - 1].script
    ]
    dominant = "arabic" if arabic_ratio >= english_ratio else "english"
    if alpha == 0:
        dominant = "other"
    return CodeSwitchResult(
        spans=spans,
        arabic_ratio=arabic_ratio,
        english_ratio=english_ratio,
        other_ratio=other_ratio,
        switch_points=switch_points,
        is_code_switched=bool(switch_points),
        dominant=dominant,
    )


# ---------------------------------------------------------------------------
# Evaluation: stratified cross-validation
# ---------------------------------------------------------------------------
def _stratified_folds(
    examples: Sequence[dict], k: int, seed: int
) -> List[List[int]]:
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        by_label[ex["dialect"]].append(idx)
    folds: List[List[int]] = [[] for _ in range(k)]
    for label in DIALECTS:
        idxs = by_label.get(label, [])
        rng.shuffle(idxs)
        for j, idx in enumerate(idxs):
            folds[j % k].append(idx)
    return folds


def cross_validate(
    examples: Optional[Sequence[dict]] = None,
    k: int = 5,
    seed: int = 42,
    classifier_kwargs: Optional[dict] = None,
) -> dict:
    """Stratified k-fold CV. Returns accuracy, per-dialect P/R/F1, confusion.

    Honest scope: measures separability of the supplied (demo) examples.
    """
    if examples is None:
        examples = load_examples()
    if k < 2:
        raise ValueError("k must be >= 2")
    if len(examples) < k:
        raise ValueError("not enough examples for the requested folds")
    kwargs = classifier_kwargs or {}
    folds = _stratified_folds(examples, k, seed)
    confusion: Dict[str, Counter] = {d: Counter() for d in DIALECTS}
    correct = 0
    fold_accuracies: List[float] = []
    for fold in folds:
        test_idx = set(fold)
        train = [e for i, e in enumerate(examples) if i not in test_idx]
        test = [examples[i] for i in fold]
        clf = DialectClassifier(**kwargs).fit_examples(train)
        fold_correct = 0
        for ex in test:
            pred = clf.predict(ex["text"]).dialect
            confusion[ex["dialect"]][pred] += 1
            if pred == ex["dialect"]:
                correct += 1
                fold_correct += 1
        fold_accuracies.append(fold_correct / len(test) if test else 0.0)

    per_dialect: Dict[str, dict] = {}
    for d in DIALECTS:
        tp = confusion[d][d]
        support = sum(confusion[d].values())
        predicted = sum(confusion[other][d] for other in DIALECTS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_dialect[d] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    macro_f1 = sum(v["f1"] for v in per_dialect.values()) / len(DIALECTS)
    return {
        "n_examples": len(examples),
        "k": k,
        "seed": seed,
        "accuracy": round(correct / len(examples), 4),
        "fold_accuracies": [round(a, 4) for a in fold_accuracies],
        "macro_f1": round(macro_f1, 4),
        "per_dialect": per_dialect,
        "confusion": {d: dict(confusion[d]) for d in DIALECTS},
        "data_note": (
            "hand-written synthetic demo sentences built from repeated frames; "
            "frame overlap across folds inflates CV accuracy, so it describes "
            "this demo set only, not real-world dialect identification"
        ),
    }


def evaluation_report(
    examples: Optional[Sequence[dict]] = None, k: int = 5, seed: int = 42
) -> str:
    """Human-readable CV report (also used by tests / CLI demos)."""
    res = cross_validate(examples, k=k, seed=seed)
    lines = [
        "Arabic dialect identification -- cross-validation report",
        "=" * 62,
        f"Examples: {res['n_examples']}  Folds: {res['k']}  Seed: {res['seed']}",
        f"Accuracy: {res['accuracy']:.4f}   Macro-F1: {res['macro_f1']:.4f}",
        "Fold accuracies: " + ", ".join(f"{a:.3f}" for a in res["fold_accuracies"]),
        "",
        f"{'dialect':<12}{'prec':>7}{'recall':>8}{'f1':>7}{'support':>9}",
    ]
    for d in DIALECTS:
        m = res["per_dialect"][d]
        lines.append(
            f"{d:<12}{m['precision']:>7.3f}{m['recall']:>8.3f}"
            f"{m['f1']:>7.3f}{m['support']:>9d}"
        )
    lines += ["", "Confusion (rows=true, cols=predicted):",
              "            " + "".join(f"{d[:6]:>8}" for d in DIALECTS)]
    for d in DIALECTS:
        row = res["confusion"][d]
        lines.append(
            f"{d:<12}" + "".join(f"{row.get(c, 0):>8d}" for c in DIALECTS)
        )
    lines += ["", "NOTE: " + res["data_note"] + "."]
    return "\n".join(lines)


def dialect_profile(text: str) -> dict:
    """One-call profile: dialect, code-switching, MSA normalisation."""
    pred = identify_dialect(text, top_k=len(DIALECTS))
    cs = detect_code_switching(text)
    norm = normalize_to_msa_detailed(text)
    return {
        "text": text,
        "dialect": pred.as_dict(),
        "code_switching": cs.as_dict(),
        "msa_normalization": norm,
    }


if __name__ == "__main__":  # pragma: no cover - manual demo
    print(evaluation_report())
    for sample in [
        "إزيك عامل إيه دلوقتي أنا عايز أروح السوق علشان أجيب حاجات",
        "بدي روح هلق عالسوق شو رأيك هيك منيح كتير",
        "أبغى أروح الحين وش رايك عساك بخير وايد زين",
        "بغيت نمشي دابا للسوق بزاف ديال الخدمة واخا صافي",
        "هسه أريد أروح للسوگ أكو هوايه شغل كلش خوش عيني",
        "لقد أعلن المسؤول أن الخطة سوف تنفذ خلال الفترة المقبلة",
        "أنا عايز أعمل meeting بكرة عشان نراجع الproject",
    ]:
        p = identify_dialect(sample)
        print(f"{p.dialect:<12} {p.confidence:.3f}  {sample}")
