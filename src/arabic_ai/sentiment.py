"""Arabic sentiment analysis, aspect extraction, topic modelling and
keyword extraction -- pure Python standard library.

Components
----------
* A weighted Arabic sentiment lexicon (MSA + Egyptian/Levantine/Gulf
  dialect words) with negation flipping and intensifier scaling.
* A multinomial Naive Bayes classifier over unigrams + bigrams with a
  light Arabic stemmer, trained on 240+ bundled hand-authored labeled
  sentences (positive / negative / neutral).
* An ensemble :class:`SentimentClassifier` combining both, with
  stratified k-fold cross-validation and per-class precision/recall/F1.
* Aspect-based sentiment: finds aspect mentions (price, quality,
  service, delivery, taste, cleanliness, speed, support, ...) and the
  sentiment expressed around each one.
* Latent Dirichlet Allocation from scratch via collapsed Gibbs
  sampling, plus a small bundled demo corpus.
* Keyword extraction: corpus TF-IDF and a single-document YAKE-like
  scorer (frequency, early position, sentence dispersion, length).

Everything is deterministic given a seed; no external data is loaded.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "normalize_text",
    "tokenize",
    "stem_lite",
    "STOPWORDS",
    "POSITIVE_LEXICON",
    "NEGATIVE_LEXICON",
    "NEGATIONS",
    "INTENSIFIERS",
    "LexiconResult",
    "LexiconSentimentAnalyzer",
    "NaiveBayesClassifier",
    "BUNDLED_LABELED_SENTENCES",
    "SentimentClassifier",
    "cross_validate",
    "classification_metrics",
    "ASPECT_LEXICON",
    "AspectSentiment",
    "extract_aspects",
    "LDA",
    "DEMO_CORPUS",
    "tfidf_keywords",
    "yake_keywords",
    "extract_keywords",
]

LABELS = ("positive", "negative", "neutral")

# ---------------------------------------------------------------------------
# Text normalization / tokenization / light stemming
# ---------------------------------------------------------------------------

_DIACRITICS_RE = re.compile(r"[\u064b-\u0655\u0670\u06d6-\u06ed]")
# Arabic letters only: \u0600-\u06ff would also swallow ، ؛ ؟
_TOKEN_RE = re.compile(r"[\u0621-\u064a\u066e-\u06d3]+|[a-zA-Z]+|\d+", re.UNICODE)
_ALEF = {"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا"}


def normalize_text(text: str) -> str:
    """Fold alef/hamza/ya/ta-marbuta, strip diacritics and tatweel."""
    s = _DIACRITICS_RE.sub("", str(text or ""))
    s = s.replace("\u0640", "")
    s = "".join(_ALEF.get(ch, ch) for ch in s)
    s = s.replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه").replace("ى", "ي")
    return s.lower()


def tokenize(text: str) -> List[str]:
    """Normalized word tokens (Arabic, Latin, digits)."""
    return _TOKEN_RE.findall(normalize_text(text))


_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و", "ب", "ل", "ف", "س")
_SUFFIXES = ("هما", "كما", "ها", "هم", "هن", "كم", "نا", "ني", "ته", "تي",
             "ات", "ون", "ين", "ان", "ه", "ي", "ك", "ت")


def stem_lite(word: str) -> str:
    """Very light Arabic stemmer: strip common clitic prefixes/suffixes.

    Deliberately conservative: at most one conjunction/preposition
    clitic plus the definite article (so ``الفريق`` -> ``فريق``, never
    ``ريق``), one suffix, and always keeps >= 3 letters.  It groups
    ``الخدمة``/``خدمة``/``بالخدمة`` and ``رائع``/``رائعة``-style variants
    without the over-stemming errors of a root extractor.
    """
    w = word
    for p in ("وال", "بال", "كال", "فال", "لل"):
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    else:
        if w.startswith("ال") and len(w) - 2 >= 3:
            w = w[2:]
        elif (len(w) >= 4 and w[0] == "و") or (len(w) > 4 and w[0] in "بلفس"):
            w = w[1:]
            if w.startswith("ال") and len(w) - 2 >= 3:
                w = w[2:]
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w


STOPWORDS = frozenset(
    "في من الى علي عن ان إن أن ما لا لم لن هو هي كان كانت يكون تكون هذا هذه "
    "ذلك تلك التي الذي مع عند لدى بين بعد قبل عندي عنده عندها له لها لهم به بها "
    "فيه فيها منه منها عليه عليها اليه اليها ايضا جدا قد لقد سوف ثم او أم بل "
    "لكن كي حتى اذا لو لما كل اي أي غير دون نحو ضد خلال لدى منذ اما إما يا "
    "انا انت نحن هم هن انتي انتم كمان بس يعني اوي قوي كده هيك شو".split()
)
# NOTE: جدا/اوي/قوي are intensifiers; they are stopwords for topic/keyword
# purposes but are handled specially by the lexicon analyzer (which reads
# raw tokens, not stopword-filtered ones).

# ---------------------------------------------------------------------------
# Sentiment lexicon (weights in roughly [-3, 3], normalized spellings)
# ---------------------------------------------------------------------------

POSITIVE_LEXICON: Dict[str, float] = {
    "ممتاز": 3.0, "رائع": 3.0, "جميل": 2.5, "جيد": 2.0, "سعيد": 2.5,
    "مبسوط": 2.5, "فرحان": 2.5, "حب": 2.0, "احب": 2.5, "يعجبني": 2.5,
    "اعجبني": 2.5, "عجبني": 2.5, "مدهش": 3.0, "مذهل": 3.0, "بديع": 2.5,
    "لذيذ": 2.5, "طيب": 1.5, "حلو": 2.5, "احلى": 2.5, "افضل": 2.0,
    "الافضل": 2.5, "نظيف": 2.0, "سريع": 1.5, "مريح": 2.0, "مفيد": 2.0,
    "ناجح": 2.5, "نجاح": 2.5, "فوز": 2.5, "فاز": 2.0, "انتصار": 2.5,
    "شكرا": 1.5, "مبروك": 2.0, "تهانينا": 2.0, "سعاده": 2.5, "فرح": 2.5,
    "سرور": 2.5, "بهجه": 2.5, "مبهج": 2.5, "ممتع": 2.5, "متعه": 2.5,
    "اروع": 3.0, "اجمل": 2.5, "احسن": 2.0, "افخم": 2.5, "فخم": 2.0,
    "راقي": 2.0, "انيق": 2.0, "لطيف": 2.0, "ودود": 2.0, "مهذب": 2.0,
    "محترم": 2.0, "متعاون": 2.0, "كريم": 2.0, "شجاع": 2.0, "ذكي": 2.0,
    "عبقري": 2.5, "موهوب": 2.5, "مجتهد": 2.0, "نشيط": 1.5, "صحي": 1.5,
    "امان": 1.5, "امن": 1.5, "سلام": 1.5, "هدوء": 1.5, "هادي": 1.5,
    "رخيص": 1.0, "مناسب": 1.5, "معقول": 1.0, "عادل": 1.5, "منصف": 1.5,
    "سهل": 1.5, "بسيط": 1.0, "واضح": 1.5, "دقيق": 1.5, "موثوق": 2.0,
    "مضمون": 2.0, "اصلي": 1.5, "جديد": 0.5, "متطور": 2.0, "حديث": 1.0,
    "قوي": 1.5, "متين": 1.5, "ثابت": 1.0, "مستقر": 1.5, "فعال": 2.0,
    "نافع": 2.0, "مربح": 2.0, "مكسب": 2.0, "ربح": 2.0, "تقدم": 1.5,
    "تطور": 1.5, "تحسن": 2.0, "تحسنت": 2.0, "ازدهار": 2.5, "نمو": 1.5,
    "ابداع": 2.5, "مبدع": 2.5, "ابتكار": 2.5, "مبتكر": 2.5, "ملهم": 2.5,
    "مشجع": 2.0, "داعم": 2.0, "مساعد": 1.5, "حنون": 2.0, "عطوف": 2.0,
    "وفي": 2.0, "صادق": 2.0, "امين": 2.0, "نبيل": 2.5, "عظيم": 2.5,
    "خارق": 2.5, "اسطوري": 2.5, "خرافي": 2.0, "تحفه": 2.5, "روعه": 3.0,
    "جامد": 2.0, "تمام": 1.5, "مظبوط": 2.0, "زبط": 1.5, "زين": 2.0,
    "منيح": 2.0, "كتير": 0.5, "هايل": 2.5, "فظيع": 1.5, "يجنن": 2.5,
    "يسلمو": 2.0, "مشكور": 2.0, "بارك": 1.5, "موفق": 2.0, "توفيق": 2.0,
    "برافو": 2.5, "احسنت": 2.5, "عاش": 2.0, "وحش": 1.5, "بطل": 2.0,
    "ابطال": 2.0, "فخر": 2.5, "فخور": 2.5, "اعتزاز": 2.0, "كرامه": 2.0,
    "حريه": 1.5, "عداله": 2.0, "مساواه": 1.5, "تسامح": 2.0, "محبه": 2.5,
    "ود": 1.5, "الفه": 2.0, "صداقه": 2.0, "اخوه": 2.0, "تعاون": 2.0,
    "تضامن": 2.0, "عطاء": 2.0, "خير": 1.5, "بركه": 2.0, "نعمه": 2.0,
    "رضا": 2.0, "راضي": 2.0, "قناعه": 1.5, "امل": 2.0, "تفاول": 2.0,
    "متفائل": 2.0, "حماس": 2.0, "شغف": 2.0, "طاقه": 1.0, "حيويه": 2.0,
    "نشاط": 1.5, "انتعاش": 2.0, "منعش": 2.0, "شهي": 2.0, "فاخر": 2.5,
    "مميز": 2.5, "فريد": 2.0, "نادر": 1.0, "ثمين": 2.0, "غالي": 0.5,
    "يستحق": 1.5, "يستاهل": 1.5, "انصح": 1.5, "اوصي": 1.5, "جربوه": 1.0,
    "سلاسه": 2.0, "سلس": 2.0, "مرن": 1.5, "عملي": 1.5, "ذوق": 1.5,
    "مرتب": 1.5, "منظم": 1.5, "نظام": 1.0, "انضباط": 1.5, "التزام": 1.5,
    "احتراف": 2.5, "محترف": 2.5, "خبره": 1.5, "مهاره": 2.0, "اتقان": 2.5,
    "جوده": 2.0, "كفاءه": 2.0, "كفو": 2.0, "يعطيك": 1.0, "العافيه": 1.5,
}

NEGATIVE_LEXICON: Dict[str, float] = {
    "سيء": -3.0, "سئ": -3.0, "وحش": -2.0, "بشع": -3.0, "قبيح": -2.5,
    "حزين": -2.5, "زعلان": -2.5, "غاضب": -2.5, "زعل": -2.5, "حزن": -2.5,
    "اكره": -3.0, "كره": -2.5, "مقرف": -3.0, "قرف": -2.5, "مزعج": -2.5,
    "ازعاج": -2.5, "ملل": -2.0, "ممل": -2.5, "بطيء": -2.0, "بطئ": -2.0,
    "تاخير": -2.0, "متاخر": -2.0, "فشل": -3.0, "فاشل": -3.0, "خساره": -2.5,
    "خسر": -2.5, "هزيمه": -2.5, "ضعيف": -2.0, "ضعف": -2.0, "وسخ": -2.5,
    "قذر": -3.0, "مهمل": -2.5, "اهمال": -2.5, "كذب": -2.5, "كاذب": -2.5,
    "خداع": -2.5, "نصب": -3.0, "نصاب": -3.0, "غش": -3.0, "سرقه": -3.0,
    "ظلم": -3.0, "ظالم": -3.0, "قهر": -3.0, "الم": -2.5, "وجع": -2.5,
    "مرض": -2.0, "مريض": -2.0, "تعب": -2.0, "تعبان": -2.0, "ارهاق": -2.0,
    "خوف": -2.5, "خايف": -2.5, "قلق": -2.5, "توتر": -2.5, "ضغط": -1.5,
    "مشكله": -2.0, "مشاكل": -2.0, "خطا": -2.0, "غلط": -2.0, "عيب": -2.0,
    "عيوب": -2.0, "خلل": -2.0, "عطل": -2.0, "معطل": -2.5, "خربان": -2.5,
    "مكسور": -2.0, "تالف": -2.5, "منتهي": -1.5, "قديم": -0.5, "مستهلك": -1.5,
    "غالي": -1.5, "مكلف": -1.5, "اسعار": -0.5, "زحمه": -2.0, "ازدحام": -2.0,
    "ضوضاء": -2.0, "صخب": -2.0, "فوضي": -2.5, "فوضى": -2.5, "عشوائي": -2.0,
    "صعب": -1.5, "صعوبه": -1.5, "معقد": -1.5, "غامض": -1.5, "مبهم": -1.5,
    "مخيب": -2.5, "خيبه": -2.5, "احباط": -2.5, "محبط": -2.5, "ياس": -2.5,
    "ندم": -2.5, "اسف": -1.5, "اعتذار": -1.0, "شكوي": -2.0, "شكوى": -2.0,
    "اعتراض": -1.5, "رفض": -2.0, "مرفوض": -2.0, "منع": -1.5, "حظر": -2.0,
    "عقاب": -2.0, "عقوبه": -2.0, "غرامه": -2.0, "خطر": -2.5, "خطير": -2.5,
    "حادث": -2.5, "حوادث": -2.5, "كارثه": -3.0, "مصيبه": -3.0, "ازمه": -2.5,
    "حرب": -3.0, "دمار": -3.0, "خراب": -3.0, "موت": -2.5, "وفاه": -2.0,
    "قتل": -3.0, "عنف": -3.0, "ارهاب": -3.0, "فساد": -3.0, "فاسد": -3.0,
    "رشوه": -3.0, "محسوبيه": -2.5, "تمييز": -2.5, "عنصريه": -3.0,
    "جهل": -2.5, "جاهل": -2.5, "غبي": -3.0, "احمق": -3.0, "تافه": -2.5,
    "سخيف": -2.5, "حقير": -3.0, "ذليل": -2.5, "مهانه": -3.0, "عار": -2.5,
    "فضيحه": -3.0, "خزي": -2.5, "بخل": -2.0, "بخيل": -2.0, "طمع": -2.5,
    "حسد": -2.5, "غيره": -1.5, "حقد": -3.0, "بغض": -2.5, "عداوه": -2.5,
    "خصام": -2.5, "شجار": -2.5, "صراخ": -2.0, "شتيمه": -2.5, "سب": -2.0,
    "اهانه": -3.0, "مهين": -3.0, "استفزاز": -2.5, "مستفز": -2.5,
    "وقح": -2.5, "وقاحه": -2.5, "قليل": -0.5, "ناقص": -1.5, "قصور": -2.0,
    "تقصير": -2.0, "مقصر": -2.0, "لامبالاه": -2.5, "برود": -1.5, "بارد": -1.0,
    "جاف": -1.0, "مر": -1.5, "حامض": -1.0, "مالح": -1.0, "محروق": -2.0,
    "ني": -1.5, "بايت": -2.0, "فاسد_طعام": -2.5, "رائحه": -1.0, "نتن": -3.0,
    "مقزز": -3.0, "مثير": -0.5, "مخيف": -2.5, "مرعب": -3.0, "فظيع": -2.0,
    "شنيع": -3.0, "مريع": -3.0, "كارثي": -3.0, "ماساه": -3.0, "ماساوي": -3.0,
    "تعيس": -3.0, "بائس": -3.0, "شقي": -2.5, "معاناه": -3.0, "عذاب": -3.0,
    "شقاء": -3.0, "حرمان": -2.5, "فقر": -2.5, "جوع": -2.5, "عطش": -2.0,
    "بطاله": -2.5, "غلاء": -2.5, "تضخم": -2.0, "ركود": -2.0, "افلاس": -3.0,
    "ديون": -2.0, "دين": -1.0, "خداع_بصري": -1.0, "زائف": -2.5, "مزيف": -2.5,
    "وهمي": -2.0, "كاذبه": -2.5, "اشاعه": -2.0, "اكاذيب": -2.5,
    "زفت": -3.0, "خايس": -2.5, "تعبان_منه": -2.0, "زهقت": -2.5, "طفشت": -2.5,
    "قرفان": -2.5, "مخنوق": -2.5, "مضغوط": -2.0, "مكتئب": -3.0, "اكتئاب": -3.0,
    "وحده": -2.0, "وحيد": -2.0, "غربه": -2.0, "فراق": -2.5, "هجر": -2.5,
    "خيانه": -3.0, "خائن": -3.0, "غدر": -3.0, "انتقام": -2.5, "ثأر": -2.5,
}
# A few words appear in both lists with dialect-dependent polarity
# (e.g. وحش = "beast/great" in Egyptian praise, "bad" elsewhere;
# فظيع = "amazing" colloquially, "terrible" in MSA; غالي = precious /
# expensive).  The lexicon analyzer resolves them by the stronger
# contextual signal; here we keep the MSA reading in NEGATIVE and drop
# the duplicates from POSITIVE so a bare word has one deterministic sign.
for _dup in ("وحش", "فظيع", "غالي"):
    POSITIVE_LEXICON.pop(_dup, None)

NEGATIONS = frozenset(
    "لا لم لن ما مش مو مافي مفيش ليس ليست غير بدون ابدا اطلاقا عمره ولا".split()
)
INTENSIFIERS: Dict[str, float] = {
    "جدا": 1.6, "اوي": 1.6, "قوي": 1.5, "كثير": 1.4, "كتير": 1.4,
    "بزاف": 1.6, "وايد": 1.6, "حيل": 1.6, "للغايه": 1.8, "تماما": 1.5,
    "فعلا": 1.3, "حقا": 1.3, "بجد": 1.4, "خالص": 1.5, "موت": 1.6,
    "شويه": 0.6, "قليلا": 0.6, "نوعا": 0.7, "تقريبا": 0.7, "بعض": 0.8,
    "اقل": 0.7, "اكثر": 1.3, "الاكثر": 1.5, "ابدا": 1.4,
}


@dataclass
class LexiconResult:
    score: float               # raw weighted sum
    polarity: float            # squashed to (-1, 1)
    label: str
    positive_hits: List[Tuple[str, float]] = field(default_factory=list)
    negative_hits: List[Tuple[str, float]] = field(default_factory=list)
    negated: List[str] = field(default_factory=list)


class LexiconSentimentAnalyzer:
    """Weighted-lexicon scorer with negation window + intensifiers."""

    def __init__(self, *, negation_window: int = 3, neutral_band: float = 0.35):
        self.negation_window = negation_window
        self.neutral_band = neutral_band
        self._lexicon: Dict[str, float] = {}
        for source in (NEGATIVE_LEXICON, POSITIVE_LEXICON):
            for word, weight in source.items():
                self._lexicon[normalize_text(word)] = weight
        # stemmed lookup so رائعة/الرائع/رائعين all hit رائع
        self._stemmed: Dict[str, float] = {}
        for word, weight in self._lexicon.items():
            self._stemmed.setdefault(stem_lite(word), weight)

    def _weight(self, token: str) -> Optional[float]:
        if token in self._lexicon:
            return self._lexicon[token]
        return self._stemmed.get(stem_lite(token))

    def analyze(self, text: str) -> LexiconResult:
        tokens = tokenize(text)
        score = 0.0
        pos_hits: List[Tuple[str, float]] = []
        neg_hits: List[Tuple[str, float]] = []
        negated: List[str] = []
        negate_until = -1
        pending_multiplier = 1.0
        last_hit_idx = -10
        for idx, tok in enumerate(tokens):
            if tok in NEGATIONS:
                negate_until = idx + self.negation_window
                continue
            if tok in INTENSIFIERS:
                # intensifier before (جدا رائع is rare) or after a hit:
                # apply to previous hit if one just occurred, else pend.
                if (pos_hits or neg_hits) and idx - last_hit_idx <= 2:
                    # adjust the most recent contribution
                    recent = pos_hits if pos_hits and (
                        not neg_hits or score > 0) else neg_hits
                    if recent:
                        word, w = recent[-1]
                        delta = w * (INTENSIFIERS[tok] - 1.0)
                        recent[-1] = (word, w + delta)
                        score += delta
                        continue
                pending_multiplier *= INTENSIFIERS[tok]
                continue
            weight = self._weight(tok)
            if weight is None:
                continue
            weight *= pending_multiplier
            pending_multiplier = 1.0
            if idx <= negate_until:
                weight = -weight * 0.9  # negated praise ~ mild criticism
                negated.append(tok)
                negate_until = -1
            score += weight
            last_hit_idx = idx
            (pos_hits if weight > 0 else neg_hits).append((tok, round(weight, 3)))
        # exclamation marks amplify an existing signal a little
        bangs = str(text).count("!") + str(text).count("！")
        if bangs and score:
            score *= 1.0 + 0.08 * min(bangs, 3)
        polarity = math.tanh(score / 3.0)
        if score > self.neutral_band:
            label = "positive"
        elif score < -self.neutral_band:
            label = "negative"
        else:
            label = "neutral"
        return LexiconResult(round(score, 4), round(polarity, 4), label,
                             pos_hits, neg_hits, negated)

    def probabilities(self, text: str) -> Dict[str, float]:
        """Soft label probabilities derived from the lexicon score."""
        result = self.analyze(text)
        s = result.score
        logits = {"positive": s, "negative": -s,
                  "neutral": 1.2 - abs(s)}
        peak = max(logits.values())
        exps = {k: math.exp(v - peak) for k, v in logits.items()}
        total = sum(exps.values())
        return {k: v / total for k, v in exps.items()}


# ---------------------------------------------------------------------------
# Bundled labeled data (hand-authored for this module: 250 sentences)
# Domains: food, service, products, apps, study, travel, weather, work,
# films, health, prices, delivery, hotels, sport, family, technology.
# ---------------------------------------------------------------------------

_POSITIVE_SENTENCES = [
    "الطعام في هذا المطعم لذيذ جدا والخدمة ممتازة",
    "اعجبني المنتج كثيرا جودته رائعة وسعره مناسب",
    "الفيلم كان ممتعا والقصة جميلة والممثلون رائعون",
    "التطبيق سريع وسهل الاستخدام وانصح به الجميع",
    "الموظفون متعاونون والتعامل راقي ومحترم",
    "الفندق نظيف والغرفة مريحة والاطلالة جميلة",
    "نجحت في الامتحان وانا سعيد جدا بالنتيجة",
    "التوصيل كان سريعا والطعام وصل ساخنا ولذيذا",
    "هذه افضل تجربة شراء مررت بها شكرا لكم",
    "الكتاب مفيد جدا واسلوبه واضح وممتع",
    "الجو اليوم جميل والشمس مشرقة والهواء منعش",
    "فاز فريقنا بالمباراة وكان الاداء رائعا",
    "الطبيب ممتاز والعلاج فعال وتحسنت صحتي بسرعة",
    "الخدمة سريعة والدعم متعاون وحل المشكلة فورا",
    "احب هذا المكان الاجواء هادئة والقهوة لذيذة",
    "المنتج اصلي ومتين ويستحق السعر تماما",
    "رحلة رائعة والمناظر خلابة والتنظيم ممتاز",
    "المعلم يشرح بطريقة بسيطة وواضحة ومفيدة",
    "العرض ممتاز والخصم كبير والاسعار مناسبة",
    "السيارة مريحة وقوية واستهلاك الوقود ممتاز",
    "الموقع سهل والتصميم جميل والتجربة سلسة",
    "الطعم رائع والمكونات طازجة والكمية كبيرة",
    "اشكر فريق العمل على الاحتراف والسرعة والذوق",
    "الدورة مفيدة جدا والمحتوى منظم والمدرب ممتاز",
    "الشاطئ نظيف والمياه صافية والمنظر بديع",
    "الهاتف سريع والكاميرا رائعة والبطارية ممتازة",
    "الاجتماع كان ناجحا والافكار مبدعة ومفيدة",
    "الحديقة جميلة والزهور ملونة والجو منعش",
    "الخبز طازج ولذيذ والمخبز نظيف ومرتب",
    "الاستقبال ودود والابتسامة جميلة والخدمة راقية",
    "تعلمت الكثير من هذه المحاضرة وكانت ملهمة",
    "الهدية جميلة جدا واسعدت صديقي كثيرا",
    "الطريق سهل والاشارات واضحة ووصلنا بسرعة",
    "الموسيقى جميلة والصوت واضح والحفل ممتع",
    "اللابتوب خفيف وسريع والشاشة رائعة وواضحة",
    "القهوة ممتازة والكيك لذيذ والمكان هادئ",
    "المدير متعاون وداعم ويشجع الفريق دائما",
    "النتيجة ممتازة والجهد يستحق التقدير والشكر",
    "المتجر منظم والبضاعة متنوعة والاسعار معقولة",
    "السباحة في البحر ممتعة والمياه دافئة ونظيفة",
    "القصة مؤثرة وجميلة والنهاية سعيدة ومبهجة",
    "البرنامج عملي ومفيد ووفر علي وقتا كبيرا",
    "العائلة سعيدة والاجواء مليئة بالفرح والمحبة",
    "المنتج وصل قبل الموعد والتغليف ممتاز وانيق",
    "الدرس كان واضحا والامثلة مفيدة وسهلة الفهم",
    "الطائرة مريحة والطاقم لطيف والرحلة سلسة",
    "البحر هادئ والغروب جميل والمنظر يجنن",
    "الخدمة العملاء رائعة ردوا بسرعة وحلوا المشكلة",
    "الاكل صحي ولذيذ والاسعار رخيصة ومناسبة",
    "المشروع ناجح والفريق مجتهد والنتائج ممتازة",
    "اللوحة فنية جميلة والالوان متناسقة وبديعة",
    "الحلاق ماهر والقص ممتاز والتعامل محترم",
    "المكتبة هادئة والكتب متنوعة والمكان مريح",
    "التحديث الجديد رائع والميزات مفيدة وسريعة",
    "الولد ذكي ومجتهد ونجح بتفوق مبروك",
    "الجو في الجبل منعش والهواء نقي وصحي",
    "المطعم يقدم اطباقا شهية وخدمة سريعة وودودة",
    "السماعات صوتها واضح ونقي والبطارية قوية",
    "التمرين مفيد والمدرب مشجع والاجواء حماسية",
    "الحفلة منظمة والموسيقى رائعة والجمهور سعيد",
    "الشركة محترفة والتعامل صادق والجودة ممتازة",
    "العصير طازج ولذيذ والفواكه ناضجة وحلوة",
    "المدرسة ممتازة والمعلمون متعاونون ومخلصون",
    "الحديث معك ممتع وافكارك ملهمة ومفيدة",
    "البطاقة وصلت بسرعة والاجراءات سهلة وبسيطة",
    "المسلسل مشوق والاحداث ممتعة والتمثيل رائع",
    "الطقس ربيعي جميل والازهار متفتحة في كل مكان",
    "الكرسي مريح جدا والخامة متينة وجميلة",
    "الانترنت سريع ومستقر والسعر مناسب جدا",
    "الرحلة البرية ممتعة والمناظر طبيعية خلابة",
    "الصديق وفي وكريم ويساعدني دائما شكرا له",
    "المخبوزات شهية ورائحتها جميلة وطعمها رائع",
    "المؤتمر منظم والمحاضرات مفيدة وملهمة جدا",
    "اللعبة ممتعة والرسومات جميلة والتحكم سلس",
    "الشفاء سريع والدواء فعال والطبيب متعاون",
    "البيت واسع ومشرق والحديقة جميلة ومريحة",
    "التعاون بين الفريق رائع والروح حماسية وجميلة",
    "الخصومات كبيرة والعروض مغرية والجودة عالية",
    "الصباح هادئ والقهوة لذيذة والبداية موفقة",
    "الكورس منظم والشرح واضح والتطبيقات مفيدة",
    "الزيارة كانت ممتعة والضيافة كريمة وودودة",
    "المنتج عملي وذكي وسهل الحمل والاستخدام",
    "النوم كان مريحا واستيقظت نشيطا وسعيدا",
    "الابتسامة جميلة والكلام لطيف والقلب طيب",
    "الانجاز عظيم والفريق يستحق كل التقدير والفخر",
]

_NEGATIVE_SENTENCES = [
    "الطعام بارد وسيء والخدمة بطيئة ومزعجة",
    "المنتج خربان والجودة ضعيفة والسعر غالي جدا",
    "الفيلم ممل والقصة سخيفة والتمثيل ضعيف",
    "التطبيق بطيء ويتعطل دائما وتجربة سيئة",
    "الموظف وقح والتعامل سيء ولا احترام للعملاء",
    "الغرفة وسخة والحمام قذر والرائحة مقرفة",
    "رسبت في الامتحان وانا حزين ومحبط جدا",
    "التوصيل تاخر ساعتين والطعام وصل باردا",
    "اسوأ تجربة شراء على الاطلاق نصب وخداع",
    "الكتاب ممل واسلوبه معقد وغير مفيد ابدا",
    "الجو حار جدا والرطوبة مزعجة والهواء ملوث",
    "خسر فريقنا المباراة وكان الاداء ضعيفا ومخيبا",
    "العلاج غير فعال والالم مستمر والطبيب مهمل",
    "الدعم لا يرد والمشكلة لم تحل منذ اسبوع",
    "المكان مزدحم وضوضاء مزعجة والقهوة سيئة",
    "المنتج مزيف وخامته ضعيفة وانكسر بسرعة",
    "الرحلة متعبة والتنظيم فوضوي والفندق سيء",
    "المعلم يشرح بسرعة ولا يهتم بالطلاب ابدا",
    "الاسعار غالية جدا والجودة لا تستحق ابدا",
    "السيارة تتعطل كثيرا واستهلاك الوقود عالي",
    "الموقع معقد وبطيء والاخطاء كثيرة ومزعجة",
    "الطعم سيء والمكونات فاسدة والكمية قليلة",
    "تعامل غير محترم وتاخير كبير واهمال واضح",
    "الدورة مملة والمحتوى قديم والمدرب ضعيف",
    "الشاطئ وسخ والمياه ملوثة والرائحة كريهة",
    "الهاتف بطيء والبطارية ضعيفة والكاميرا سيئة",
    "الاجتماع فاشل والافكار تافهة واضاعة للوقت",
    "الحديقة مهملة والاشجار يابسة والمكان قذر",
    "الخبز بايت وطعمه سيء والمخبز وسخ",
    "الاستقبال بارد والموظف غاضب وغير ودود",
    "المحاضرة مملة ولم استفد شيئا على الاطلاق",
    "الهدية رخيصة ومكسورة وخيبت املي كثيرا",
    "الطريق مزدحم والزحمة خانقة وتاخرنا كثيرا",
    "الصوت ضعيف والموسيقى مزعجة والحفل فوضوي",
    "اللابتوب ثقيل وبطيء والشاشة باهتة وضعيفة",
    "القهوة مرة وباردة والكيك بايت وسيء",
    "المدير ظالم ولا يقدر جهد الفريق ابدا",
    "النتيجة مخيبة والجهد ضاع بدون فائدة",
    "المتجر فوضوي والبضاعة قديمة والاسعار غالية",
    "المياه باردة وملوثة والسباحة خطيرة ومزعجة",
    "القصة حزينة والنهاية مؤلمة ومحبطة جدا",
    "البرنامج معقد ويتعطل ويضيع وقتي دائما",
    "الاجواء متوترة والمشاكل كثيرة والحزن واضح",
    "المنتج وصل متاخرا والتغليف تالف وممزق",
    "الدرس غامض والامثلة معقدة وصعبة الفهم",
    "الطائرة متاخرة والمقاعد ضيقة والطاقم وقح",
    "البحر هائج والجو عاصف والمنظر مخيف",
    "خدمة العملاء سيئة ولا احد يرد على الاتصال",
    "الاكل غير صحي وطعمه سيء واسعاره غالية",
    "المشروع فاشل والفريق مهمل والنتائج كارثية",
    "اللوحة قبيحة والالوان متنافرة وبدون ذوق",
    "الحلاق مهمل والقص سيء والتعامل وقح",
    "المكتبة مزدحمة وضوضاء والكتب قديمة وممزقة",
    "التحديث سيء والميزات معطلة والاداء بطيء",
    "الولد كسول ورسب في معظم المواد للاسف",
    "الجو في المدينة ملوث والضباب خانق ومزعج",
    "المطعم يقدم طعاما فاسدا وخدمة بطيئة ووقحة",
    "السماعات صوتها ضعيف ومشوش والبطارية تنفد بسرعة",
    "التمرين متعب والمدرب قاس والاجواء محبطة",
    "الحفلة فوضوية والصوت مزعج والجمهور غاضب",
    "الشركة نصابه والتعامل كاذب والجودة رديئة",
    "العصير حامض والفواكه فاسدة والطعم مقرف",
    "المدرسة مهملة والمعلمون غير متعاونين ابدا",
    "الحديث معك ممل وافكارك سخيفة وغير مفيدة",
    "البطاقة تاخرت والاجراءات معقدة ومزعجة جدا",
    "المسلسل ممل والاحداث بطيئة والتمثيل ضعيف",
    "الطقس عاصف والامطار غزيرة والبرد قارس ومزعج",
    "الكرسي غير مريح والخامة ضعيفة وانكسر بسرعة",
    "الانترنت بطيء وينقطع دائما والسعر غالي",
    "الرحلة متعبة والطريق خطير والسيارة تعطلت",
    "الصديق خائن وكاذب وخدعني اكثر من مرة",
    "المخبوزات محروقة ورائحتها سيئة وطعمها مر",
    "المؤتمر فوضوي والمحاضرات مملة وغير منظمة",
    "اللعبة مملة والرسومات ضعيفة والتحكم معقد",
    "المرض شديد والدواء غير فعال والالم لا يحتمل",
    "البيت ضيق ومظلم والحديقة مهملة ووسخة",
    "الخلافات بين الفريق كثيرة والروح محبطة وسيئة",
    "الخصومات وهمية والعروض كاذبة والجودة ضعيفة",
    "الصباح مزعج والضوضاء عالية والبداية سيئة",
    "الكورس غير منظم والشرح غامض والتطبيقات معطلة",
    "الزيارة كانت متعبة والضيافة باردة وغير ودودة",
    "المنتج ثقيل ومعقد وصعب الحمل والاستخدام",
    "النوم كان متقطعا واستيقظت تعبانا وغاضبا",
    "الكلام جارح والتعامل وقح والقلب قاس",
    "الخسارة كبيرة والفريق محبط والاداء مخيب للامال",
]

_NEUTRAL_SENTENCES = [
    "يفتح المتجر ابوابه في الساعة التاسعة صباحا",
    "يقع الفندق في وسط المدينة قرب المحطة",
    "الاجتماع مقرر يوم الثلاثاء في قاعة المؤتمرات",
    "يحتوي الكتاب على ثلاثمئة صفحة وعشرين فصلا",
    "سافر الرجل الى العاصمة لانهاء بعض الاوراق",
    "تبلغ درجة الحرارة اليوم خمسا وعشرين درجة",
    "القطار يصل الى المحطة في الساعة السادسة مساء",
    "اشتريت دفترا وقلما من المكتبة القريبة",
    "يعمل الموظف في الشركة منذ خمس سنوات",
    "المدرسة تبعد عن البيت حوالي كيلومترين",
    "يبدا الفيلم في الساعة الثامنة وينتهي في العاشرة",
    "الطائرة تقلع من المطار الدولي صباح الغد",
    "عدد الطلاب في الفصل ثلاثون طالبا وطالبة",
    "المكتب في الطابق الثالث من المبنى الاداري",
    "تناولت وجبة الافطار ثم ذهبت الى العمل",
    "الحديقة تفتح يوميا من السابعة حتى العاشرة",
    "يحتاج الطلب الى توقيع المدير وختم الادارة",
    "السيارة حمراء اللون وموديلها حديث نسبيا",
    "قرأت مقالا عن تاريخ المدينة القديمة",
    "الماء يتكون من ذرتي هيدروجين وذرة اكسجين",
    "يعقد المؤتمر سنويا في شهر نوفمبر",
    "الطريق يمر عبر ثلاث قرى قبل الوصول للمدينة",
    "ارسلت الرسالة الى صديقي بالبريد الالكتروني",
    "المبنى يتكون من عشرة طوابق وموقف سيارات",
    "تدرس الجامعة تخصصات الطب والهندسة والقانون",
    "النهر يصب في البحر بعد مسافة طويلة",
    "الدواء يؤخذ مرتين يوميا بعد الاكل",
    "السوق يقع بجانب المسجد الكبير في الحي",
    "حضر الاجتماع ممثلون عن خمس شركات مختلفة",
    "اللغة العربية يتحدث بها ملايين الناس حول العالم",
    "المتحف يعرض اثارا من عصور تاريخية متعددة",
    "المزارع يزرع القمح والذرة في حقله الواسع",
    "الصحيفة تصدر كل صباح وتوزع في الاكشاك",
    "الغرفة تحتوي على سرير ومكتب وخزانة ملابس",
    "المحاضرة تستغرق ساعتين وتتضمن استراحة قصيرة",
    "الباص يتوقف في خمس محطات قبل المحطة الاخيرة",
    "الشركة تاسست قبل عشرين عاما في العاصمة",
    "الهاتف يحتوي على ذاكرة داخلية كبيرة الحجم",
    "المطعم يقدم وجبات شرقية وغربية متنوعة",
    "الامتحان يتكون من خمسين سؤالا اختياريا",
    "الطفل يلعب في الحديقة مع اخوته الصغار",
    "المشروع يستغرق تنفيذه ستة اشهر تقريبا",
    "الخريطة توضح حدود المحافظات والمدن الرئيسية",
    "الموسم الدراسي يبدا في شهر سبتمبر عادة",
    "المهندس صمم الجسر فوق النهر الكبير",
    "القانون الجديد يدخل حيز التنفيذ الشهر المقبل",
    "المؤلف كتب روايته الاولى قبل عشر سنوات",
    "المسافة بين المدينتين حوالي مئتي كيلومتر",
    "الورشة تقع في المنطقة الصناعية شرق المدينة",
    "المعرض يستمر اسبوعا كاملا في قاعة العرض",
    "الفريق يتدرب ثلاث مرات في الاسبوع",
    "المحكمة تنظر في القضية الاسبوع القادم",
    "الجامعة اعلنت عن منح دراسية للطلاب المتفوقين",
    "الميناء يستقبل سفنا تجارية من دول مختلفة",
    "الرواية تدور احداثها في قرية صغيرة",
    "الطبيب يعمل في المستشفى العام منذ سنوات",
    "الحافلة تغادر المحطة كل نصف ساعة",
    "المصنع ينتج الاف الوحدات شهريا للسوق المحلي",
    "البرنامج يعرض على القناة الاولى مساء الجمعة",
    "الطالب يكتب واجبه في دفتر الملاحظات",
    "المكتبة تضم كتبا في الادب والعلم والتاريخ",
    "الاجتماع ناقش ميزانية العام القادم بالتفصيل",
    "الطقس في الشتاء بارد وفي الصيف حار عادة",
    "المزارعون يحصدون المحصول في نهاية الموسم",
    "الوثيقة تحتاج الى ترجمة الى اللغة الانجليزية",
    "المدينة تشتهر بصناعة النسيج منذ القدم",
    "القاعة تتسع لخمسمئة شخص في المناسبات",
    "المسافر حمل حقيبته واتجه نحو بوابة الصعود",
    "الباحث نشر دراسته في مجلة علمية محكمة",
    "الفرن يعمل بالغاز الطبيعي او الكهرباء",
    "اللوحة معلقة على جدار الصالة الرئيسية",
    "الموعد محدد في الساعة العاشرة من صباح الغد",
    "النادي يضم ملاعب لكرة القدم والتنس",
    "السفينة ابحرت من الميناء عند الفجر",
    "المقر الرئيسي للبنك يقع في الحي التجاري",
    "الدورة التدريبية مدتها اربعة اسابيع متتالية",
    "الطفلة ترسم صورة لبيت وشجرة وشمس",
    "المجلة تصدر شهريا وتتناول موضوعات ثقافية",
    "الطريق السريع يربط العاصمة بالمدن الساحلية",
    "المزارع يروي الحقل بمياه الترعة القريبة",
    "الكاتب وقع نسخا من كتابه الجديد للقراء",
]

BUNDLED_LABELED_SENTENCES: List[Tuple[str, str]] = (
    [(s, "positive") for s in _POSITIVE_SENTENCES]
    + [(s, "negative") for s in _NEGATIVE_SENTENCES]
    + [(s, "neutral") for s in _NEUTRAL_SENTENCES]
)


# ---------------------------------------------------------------------------
# Multinomial Naive Bayes
# ---------------------------------------------------------------------------

def _features(text: str, *, bigrams: bool = True) -> List[str]:
    tokens = [stem_lite(t) for t in tokenize(text)]
    feats = list(tokens)
    if bigrams:
        feats.extend(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
    return feats


class NaiveBayesClassifier:
    """Multinomial Naive Bayes over stemmed unigrams + bigrams.

    Laplace (add-``alpha``) smoothing, empirical class priors, and
    log-space scoring with a softmax for probabilities.  Unknown words
    at prediction time are ignored (standard for text NB).
    """

    def __init__(self, *, alpha: float = 1.0, bigrams: bool = True):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.bigrams = bigrams
        self.classes_: List[str] = []
        self._log_prior: Dict[str, float] = {}
        self._log_likelihood: Dict[str, Dict[str, float]] = {}
        self._vocab: set = set()
        self._class_doc_counts: Counter = Counter()

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NaiveBayesClassifier":
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and aligned")
        feature_counts: Dict[str, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        self._class_doc_counts = Counter(labels)
        self._vocab = set()
        for text, label in zip(texts, labels):
            feats = _features(text, bigrams=self.bigrams)
            feature_counts[label].update(feats)
            totals[label] += len(feats)
            self._vocab.update(feats)
        self.classes_ = sorted(self._class_doc_counts)
        n_docs = len(texts)
        vocab_size = len(self._vocab)
        self._log_prior = {
            c: math.log(self._class_doc_counts[c] / n_docs) for c in self.classes_
        }
        self._log_likelihood = {}
        for c in self.classes_:
            denom = totals[c] + self.alpha * vocab_size
            self._log_likelihood[c] = {
                f: math.log((feature_counts[c][f] + self.alpha) / denom)
                for f in self._vocab
            }
            self._log_likelihood[c]["__unk__"] = math.log(self.alpha / denom)
        return self

    @property
    def vocabulary_size(self) -> int:
        return len(self._vocab)

    def _check_fitted(self) -> None:
        if not self.classes_:
            raise RuntimeError("classifier is not fitted yet")

    def predict_log_proba(self, text: str) -> Dict[str, float]:
        self._check_fitted()
        feats = [f for f in _features(text, bigrams=self.bigrams)
                 if f in self._vocab]
        counts = Counter(feats)
        scores = {}
        for c in self.classes_:
            ll = self._log_likelihood[c]
            scores[c] = self._log_prior[c] + sum(
                n * ll[f] for f, n in counts.items())
        return scores

    def predict_proba(self, text: str) -> Dict[str, float]:
        scores = self.predict_log_proba(text)
        peak = max(scores.values())
        exps = {c: math.exp(s - peak) for c, s in scores.items()}
        total = sum(exps.values()) or 1.0
        return {c: v / total for c, v in exps.items()}

    def predict(self, text: str) -> str:
        scores = self.predict_log_proba(text)
        return max(scores, key=lambda c: scores[c])

    def top_features(self, label: str, n: int = 15) -> List[Tuple[str, float]]:
        """Most indicative features for a class (log-likelihood ratio)."""
        self._check_fitted()
        if label not in self.classes_:
            raise ValueError(f"unknown label {label!r}")
        others = [c for c in self.classes_ if c != label]
        scored = []
        for f in self._vocab:
            own = self._log_likelihood[label][f]
            other = max((self._log_likelihood[c][f] for c in others),
                        default=own)
            scored.append((f, own - other))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:n]


# ---------------------------------------------------------------------------
# Ensemble classifier + evaluation
# ---------------------------------------------------------------------------

class SentimentClassifier:
    """Lexicon + Naive Bayes ensemble.

    Trained by default on :data:`BUNDLED_LABELED_SENTENCES`.  The final
    probability is ``nb_weight * P_nb + (1 - nb_weight) * P_lexicon``;
    the lexicon half keeps the classifier sensible on dialect words
    and negations that the small bundled corpus never saw.
    """

    def __init__(self, *, nb_weight: float = 0.65, alpha: float = 0.7):
        if not 0.0 <= nb_weight <= 1.0:
            raise ValueError("nb_weight must be in [0, 1]")
        self.nb_weight = nb_weight
        self.lexicon = LexiconSentimentAnalyzer()
        self.nb = NaiveBayesClassifier(alpha=alpha)
        self._fitted = False

    def fit(self, texts: Optional[Sequence[str]] = None,
            labels: Optional[Sequence[str]] = None) -> "SentimentClassifier":
        if texts is None:
            texts = [s for s, _ in BUNDLED_LABELED_SENTENCES]
            labels = [label for _, label in BUNDLED_LABELED_SENTENCES]
        if labels is None:
            raise ValueError("labels are required when texts are given")
        self.nb.fit(list(texts), list(labels))
        self._fitted = True
        return self

    def _ensure_fitted(self) -> None:
        if not self._fitted:
            self.fit()

    def predict_proba(self, text: str) -> Dict[str, float]:
        self._ensure_fitted()
        p_nb = self.nb.predict_proba(text)
        p_lex = self.lexicon.probabilities(text)
        labels = set(p_nb) | set(p_lex)
        combined = {
            c: self.nb_weight * p_nb.get(c, 0.0)
            + (1 - self.nb_weight) * p_lex.get(c, 0.0)
            for c in labels
        }
        total = sum(combined.values()) or 1.0
        return {c: v / total for c, v in combined.items()}

    def predict(self, text: str) -> str:
        probs = self.predict_proba(text)
        return max(probs, key=lambda c: probs[c])

    def analyze(self, text: str) -> Dict:
        """Full analysis: label, probabilities, lexicon detail."""
        probs = self.predict_proba(text)
        lex = self.lexicon.analyze(text)
        return {
            "text": text,
            "label": max(probs, key=lambda c: probs[c]),
            "probabilities": {k: round(v, 4) for k, v in sorted(probs.items())},
            "lexicon_score": lex.score,
            "polarity": lex.polarity,
            "positive_hits": lex.positive_hits,
            "negative_hits": lex.negative_hits,
            "negated": lex.negated,
        }


def classification_metrics(y_true: Sequence[str],
                           y_pred: Sequence[str]) -> Dict:
    """Accuracy, per-class precision/recall/F1, macro-F1, confusion matrix."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true/y_pred must be non-empty and aligned")
    labels = sorted(set(y_true) | set(y_pred))
    confusion: Dict[str, Counter] = {c: Counter() for c in labels}
    correct = 0
    for t, p in zip(y_true, y_pred):
        confusion[t][p] += 1
        correct += int(t == p)
    per_class = {}
    for c in labels:
        tp = confusion[c][c]
        fp = sum(confusion[other][c] for other in labels if other != c)
        fn = sum(confusion[c][other] for other in labels if other != c)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[c] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "support": sum(confusion[c].values()),
        }
    return {
        "accuracy": correct / len(y_true),
        "macro_f1": (sum(v["f1"] for v in per_class.values()) / len(labels)
                     if labels else 0.0),
        "per_class": per_class,
        "confusion": {t: dict(confusion[t]) for t in labels},
        "labels": labels,
    }


def cross_validate(data: Optional[Sequence[Tuple[str, str]]] = None, *,
                   k: int = 5, seed: int = 13,
                   nb_weight: float = 0.65) -> Dict:
    """Stratified k-fold CV of the ensemble on the bundled data.

    Returns fold accuracies, mean accuracy, and pooled out-of-fold
    :func:`classification_metrics`.  Note the lexicon half of the
    ensemble is not learned from the folds, so this estimates the
    combined system, not a pure held-out NB.
    """
    data = list(data) if data is not None else list(BUNDLED_LABELED_SENTENCES)
    if k < 2 or k > len(data):
        raise ValueError("k must be between 2 and len(data)")
    rng = random.Random(seed)
    by_label: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, label) in enumerate(data):
        by_label[label].append(idx)
    folds: List[List[int]] = [[] for _ in range(k)]
    for indices in by_label.values():
        rng.shuffle(indices)
        for j, idx in enumerate(indices):
            folds[j % k].append(idx)
    y_true: List[str] = []
    y_pred: List[str] = []
    fold_accuracies: List[float] = []
    for fold in folds:
        test_set = set(fold)
        train = [data[i] for i in range(len(data)) if i not in test_set]
        clf = SentimentClassifier(nb_weight=nb_weight).fit(
            [s for s, _ in train], [label for _, label in train])
        correct = 0
        for i in fold:
            pred = clf.predict(data[i][0])
            y_true.append(data[i][1])
            y_pred.append(pred)
            correct += int(pred == data[i][1])
        fold_accuracies.append(correct / len(fold) if fold else 0.0)
    metrics = classification_metrics(y_true, y_pred)
    return {
        "k": k,
        "n": len(data),
        "fold_accuracies": [round(a, 4) for a in fold_accuracies],
        "mean_accuracy": sum(fold_accuracies) / len(fold_accuracies),
        "pooled": metrics,
    }


# ---------------------------------------------------------------------------
# Aspect-based sentiment
# ---------------------------------------------------------------------------

ASPECT_LEXICON: Dict[str, List[str]] = {
    "السعر": ["سعر", "اسعار", "ثمن", "تكلفه", "خصم", "عرض", ],
    "الجودة": ["جوده", "خامه", "متانه", "صناعه", "اصلي", "مزيف"],
    "الخدمة": ["خدمه", "تعامل", "موظف", "استقبال", "طاقم", "عامل"],
    "التوصيل": ["توصيل", "شحن", "توصيله", "ديليفري", "مندوب"],
    "الطعم": ["طعم", "اكل", "طعام", "وجبه", "طبق", "نكهه"],
    "النظافة": ["نظافه", "قذاره", "اوساخ", "رائحه"],
    "السرعة": ["سرعه", "تاخير", "انتظار"],
    "الدعم": ["دعم", "مساعده", "رد", "اتصال", "شكوي", "حل"],
    "الموقع": ["موقع", "مكان", "قريب", "بعيد", "عنوان", "حي"],
    "الراحة": ["راحه", "مريح", "كرسي", "سرير", "غرفه", "مقعد"],
    "البطارية": ["بطاريه", "شحن_بطاريه", "طاقه"],
    "الشاشة": ["شاشه", "عرض_شاشه", "وضوح", "سطوع"],
    "الكاميرا": ["كاميرا", "تصوير", "صور", "عدسه"],
    "الأجواء": ["اجواء", "جو", "ديكور", "اضاءه", "موسيقي"],
    "الكمية": ["كميه", "حجم", "حصة", "مقدار", "وزن"],
}


@dataclass
class AspectSentiment:
    aspect: str
    mention: str
    score: float
    label: str
    context: str


def extract_aspects(text: str, *, window: int = 5) -> List[AspectSentiment]:
    """Find aspect mentions and score sentiment in a window around each.

    The window is ``window`` tokens on either side of the aspect
    keyword; the lexicon analyzer (with negation handling) scores that
    slice, so "السعر غالي لكن الطعم رائع" yields a negative price
    aspect and a positive taste aspect.
    """
    tokens = tokenize(text)
    stems = [stem_lite(t) for t in tokens]
    analyzer = LexiconSentimentAnalyzer()
    keyword_to_aspect: Dict[str, str] = {}
    for aspect, keywords in ASPECT_LEXICON.items():
        for kw in keywords:
            kw = normalize_text(kw)
            keyword_to_aspect.setdefault(stem_lite(kw), aspect)
            keyword_to_aspect.setdefault(kw, aspect)
    # positions of every aspect mention + contrast markers bound the
    # context slice, so "السعر غالي لكن الطعم رائع" does not leak the
    # taste praise into the price aspect (or vice versa).
    aspect_at: Dict[int, str] = {}
    for idx, tok in enumerate(tokens):
        aspect = keyword_to_aspect.get(tok) or keyword_to_aspect.get(stems[idx])
        if aspect is not None:
            aspect_at[idx] = aspect
    contrast = {"لكن", "بس", "اما", "بينما", "غير"}
    results: List[AspectSentiment] = []
    for idx in sorted(aspect_at):
        lo = max(0, idx - window)
        for j in range(idx - 1, lo - 1, -1):
            if j in aspect_at or tokens[j] in contrast:
                lo = j + 1
                break
        hi = min(len(tokens), idx + window + 1)
        for j in range(idx + 1, hi):
            if j in aspect_at or tokens[j] in contrast:
                hi = j
                break
        # Arabic reviews usually put the opinion after the aspect
        # ("الخدمة ممتازة"), so the right-hand segment is primary; the
        # left segment is only a fallback ("رائع الطعم").
        right = " ".join(tokens[idx:hi])
        result = analyzer.analyze(right)
        if not (result.positive_hits or result.negative_hits) and lo < idx:
            left_result = analyzer.analyze(" ".join(tokens[lo:idx + 1]))
            if left_result.positive_hits or left_result.negative_hits:
                result, right = left_result, " ".join(tokens[lo:idx + 1])
        results.append(AspectSentiment(
            aspect=aspect_at[idx], mention=tokens[idx], score=result.score,
            label=result.label, context=right))
    return results


def aspect_summary(texts: Iterable[str]) -> Dict[str, Dict]:
    """Aggregate aspect sentiment over many reviews."""
    agg: Dict[str, List[float]] = defaultdict(list)
    for text in texts:
        for item in extract_aspects(text):
            agg[item.aspect].append(item.score)
    summary = {}
    for aspect, scores in agg.items():
        mean = sum(scores) / len(scores)
        summary[aspect] = {
            "mentions": len(scores),
            "mean_score": round(mean, 4),
            "positive": sum(1 for s in scores if s > 0.35),
            "negative": sum(1 for s in scores if s < -0.35),
            "neutral": sum(1 for s in scores if -0.35 <= s <= 0.35),
            "label": ("positive" if mean > 0.35 else
                      "negative" if mean < -0.35 else "neutral"),
        }
    return dict(sorted(summary.items(),
                       key=lambda kv: kv[1]["mentions"], reverse=True))


# ---------------------------------------------------------------------------
# LDA topic modelling (collapsed Gibbs sampling, from scratch)
# ---------------------------------------------------------------------------

DEMO_CORPUS: List[str] = [
    # sport
    "فاز الفريق بالمباراة بعد هدف قاتل في الدقيقة الاخيرة من اللقاء",
    "المدرب اعلن تشكيلة الفريق قبل مباراة كرة القدم القادمة",
    "اللاعب سجل ثلاثة اهداف وقاد فريقه الى صدارة الدوري",
    "الجماهير احتفلت بفوز المنتخب في بطولة كاس العالم لكرة القدم",
    "حارس المرمى تصدى لركلة جزاء وحافظ على شباكه نظيفة في المباراة",
    "الدوري يشهد منافسة قوية بين الفرق على لقب البطولة هذا الموسم",
    "المهاجم انتقل الى ناد جديد في صفقة انتقال كبيرة هذا الصيف",
    "الحكم اشهر البطاقة الحمراء في وجه اللاعب بعد تدخل عنيف",
    # technology
    "الشركة اطلقت هاتفا جديدا بمعالج اسرع وكاميرا متطورة",
    "الذكاء الاصطناعي يغير طريقة عمل البرمجيات وتطوير التطبيقات",
    "المبرمج كتب كودا بلغة بايثون لتدريب نموذج تعلم الالة",
    "تحديث نظام التشغيل الجديد يحسن سرعة الهاتف وامان البيانات",
    "البيانات الضخمة تساعد الشركات على فهم سلوك المستخدمين",
    "الحوسبة السحابية تخفض تكلفة تشغيل الخوادم والتطبيقات",
    "الروبوت الجديد يستخدم حساسات وكاميرات للملاحة الذاتية",
    "الانترنت السريع يصل الى المدن عبر شبكات الالياف الضوئية",
    # economy
    "البورصة ارتفعت بعد اعلان نتائج ارباح الشركات الكبرى",
    "البنك المركزي رفع سعر الفائدة لمواجهة التضخم وغلاء الاسعار",
    "الاستثمار في السوق يحتاج دراسة المخاطر والعوائد المتوقعة",
    "اسعار الذهب تراجعت مع قوة الدولار في الاسواق العالمية",
    "التجارة بين الدول تنمو مع اتفاقيات التصدير والاستيراد",
    "الشركات الناشئة تجذب استثمارات كبيرة في قطاع التكنولوجيا المالية",
    "ميزانية الدولة تخصص دعما للطاقة والغذاء والخدمات",
    "سوق العقارات يشهد طلبا متزايدا على الشقق في المدن الجديدة",
    # culture / books
    "الرواية الجديدة تحكي قصة عائلة في قرية صغيرة على النهر",
    "الشاعر اصدر ديوانا جديدا يتناول الحب والوطن والذاكرة",
    "المتحف يعرض لوحات فنية من عصور تاريخية مختلفة",
    "المسرحية حققت نجاحا كبيرا وحضرها جمهور واسع من النقاد",
    "الكتاب يتناول تاريخ الحضارة العربية واسهاماتها العلمية",
    "المهرجان السينمائي يعرض افلاما من دول عربية واجنبية",
    "المكتبة نظمت ندوة ثقافية حول الادب والشعر الحديث",
    "الفنان رسم لوحة مستوحاة من الطبيعة والبحر والجبال",
    # health
    "الطبيب نصح بتناول غذاء صحي وممارسة الرياضة يوميا",
    "اللقاح الجديد يقلل انتشار الفيروس ويحمي كبار السن",
    "النوم الكافي يحسن الذاكرة والتركيز وصحة الجسم",
    "المستشفى افتتح قسما جديدا لعلاج امراض القلب والشرايين",
    "شرب الماء بكميات كافية يحافظ على صحة الكلى والجلد",
    "الدراسة ربطت بين التوتر المزمن وارتفاع ضغط الدم",
    "الخضروات والفواكه غنية بالفيتامينات المفيدة للمناعة",
    "العلاج الطبيعي يساعد المرضى على استعادة حركة المفاصل",
]


def _topic_tokens(text: str) -> List[str]:
    return [stem_lite(t) for t in tokenize(text)
            if t not in STOPWORDS and len(t) > 2 and not t.isdigit()]


def _surface_forms(documents: Sequence[str]) -> Dict[str, str]:
    """Most frequent surface form per stem, for readable topic words
    (stem ``مبارا`` displays as ``مباراه``)."""
    counts: Dict[str, Counter] = defaultdict(Counter)
    for doc in documents:
        for tok in tokenize(doc):
            if tok not in STOPWORDS and len(tok) > 2 and not tok.isdigit():
                counts[stem_lite(tok)][tok] += 1
    return {stem: counter.most_common(1)[0][0]
            for stem, counter in counts.items()}


class LDA:
    """Latent Dirichlet Allocation trained by collapsed Gibbs sampling.

    Parameters mirror the classic Blei formulation: ``alpha`` is the
    document-topic Dirichlet prior, ``beta`` the topic-word prior.
    Deterministic for a given ``seed``.  Suitable for the small/medium
    corpora typical of a research demo (hundreds to a few thousand
    short documents) -- the sampler is O(iterations * tokens * topics).
    """

    def __init__(self, num_topics: int = 5, *, alpha: float = 0.1,
                 beta: float = 0.01, iterations: int = 200, seed: int = 42,
                 min_df: int = 1):
        if num_topics < 1:
            raise ValueError("num_topics must be >= 1")
        self.num_topics = num_topics
        self.alpha = alpha
        self.beta = beta
        self.iterations = iterations
        self.seed = seed
        self.min_df = min_df
        self.vocabulary_: List[str] = []
        self._word_index: Dict[str, int] = {}
        self._topic_word_counts: List[Counter] = []
        self._topic_totals: List[int] = []
        self.doc_topic_: List[List[float]] = []
        self._fitted = False

    # -- training -------------------------------------------------------------
    def fit(self, documents: Sequence[str]) -> "LDA":
        rng = random.Random(self.seed)
        self._surface = _surface_forms(documents)
        tokenized = [_topic_tokens(d) for d in documents]
        df: Counter = Counter()
        for doc in tokenized:
            df.update(set(doc))
        vocab = sorted(w for w, c in df.items() if c >= self.min_df)
        self.vocabulary_ = vocab
        self._word_index = {w: i for i, w in enumerate(vocab)}
        docs = [[self._word_index[w] for w in doc if w in self._word_index]
                for doc in tokenized]
        K, V = self.num_topics, len(vocab)
        if V == 0:
            raise ValueError("empty vocabulary after tokenization")

        # counts: n_dk[doc][topic], n_kw[topic][word], n_k[topic]
        n_dk = [[0] * K for _ in docs]
        n_kw: List[Counter] = [Counter() for _ in range(K)]
        n_k = [0] * K
        assignments: List[List[int]] = []
        for d, doc in enumerate(docs):
            doc_assign = []
            for w in doc:
                topic = rng.randrange(K)
                doc_assign.append(topic)
                n_dk[d][topic] += 1
                n_kw[topic][w] += 1
                n_k[topic] += 1
            assignments.append(doc_assign)

        alpha, beta = self.alpha, self.beta
        for _ in range(self.iterations):
            for d, doc in enumerate(docs):
                for pos, w in enumerate(doc):
                    topic = assignments[d][pos]
                    n_dk[d][topic] -= 1
                    n_kw[topic][w] -= 1
                    n_k[topic] -= 1
                    weights = [
                        (n_dk[d][k] + alpha)
                        * (n_kw[k][w] + beta)
                        / (n_k[k] + V * beta)
                        for k in range(K)
                    ]
                    total = sum(weights)
                    draw = rng.random() * total
                    cumulative = 0.0
                    new_topic = K - 1
                    for k, weight in enumerate(weights):
                        cumulative += weight
                        if draw <= cumulative:
                            new_topic = k
                            break
                    assignments[d][pos] = new_topic
                    n_dk[d][new_topic] += 1
                    n_kw[new_topic][w] += 1
                    n_k[new_topic] += 1

        self._topic_word_counts = n_kw
        self._topic_totals = n_k
        self.doc_topic_ = []
        for d, doc in enumerate(docs):
            denom = len(doc) + K * alpha
            self.doc_topic_.append(
                [(n_dk[d][k] + alpha) / denom for k in range(K)])
        self._docs = docs
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("LDA model is not fitted yet")

    # -- inference / inspection ------------------------------------------------
    def topic_word_distribution(self, topic: int) -> Dict[str, float]:
        self._check_fitted()
        V = len(self.vocabulary_)
        denom = self._topic_totals[topic] + V * self.beta
        return {self._surface.get(self.vocabulary_[w], self.vocabulary_[w]):
                (count + self.beta) / denom
                for w, count in self._topic_word_counts[topic].items()
                if count > 0}

    def top_words(self, topic: int, n: int = 10) -> List[Tuple[str, float]]:
        dist = self.topic_word_distribution(topic)
        return sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:n]

    def topics(self, n_words: int = 8) -> List[List[str]]:
        """Top words per topic, the usual human-readable summary."""
        return [[w for w, _ in self.top_words(k, n_words)]
                for k in range(self.num_topics)]

    def dominant_topic(self, doc_index: int) -> int:
        self._check_fitted()
        dist = self.doc_topic_[doc_index]
        return max(range(len(dist)), key=lambda k: dist[k])

    def transform(self, text: str, *, iterations: int = 60) -> List[float]:
        """Fold a new document in: Gibbs-sample only its assignments
        with topic-word distributions held fixed."""
        self._check_fitted()
        rng = random.Random(self.seed + 1)
        words = [self._word_index[w] for w in _topic_tokens(text)
                 if w in self._word_index]
        K, V = self.num_topics, len(self.vocabulary_)
        if not words:
            return [1.0 / K] * K
        n_dk = [0] * K
        assignments = []
        for _ in words:
            topic = rng.randrange(K)
            assignments.append(topic)
            n_dk[topic] += 1
        for _ in range(iterations):
            for pos, w in enumerate(words):
                topic = assignments[pos]
                n_dk[topic] -= 1
                weights = [
                    (n_dk[k] + self.alpha)
                    * (self._topic_word_counts[k][w] + self.beta)
                    / (self._topic_totals[k] + V * self.beta)
                    for k in range(K)
                ]
                total = sum(weights)
                draw = rng.random() * total
                cumulative = 0.0
                new_topic = K - 1
                for k, weight in enumerate(weights):
                    cumulative += weight
                    if draw <= cumulative:
                        new_topic = k
                        break
                assignments[pos] = new_topic
                n_dk[new_topic] += 1
        denom = len(words) + K * self.alpha
        return [(n_dk[k] + self.alpha) / denom for k in range(K)]

    def perplexity(self, documents: Optional[Sequence[str]] = None) -> float:
        """Perplexity on the training corpus (or given documents via
        fold-in).  Lower is better; only comparable across same vocab."""
        self._check_fitted()
        if documents is None:
            doc_topics = self.doc_topic_
            docs = self._docs
        else:
            doc_topics = [self.transform(d) for d in documents]
            docs = [[self._word_index[w] for w in _topic_tokens(d)
                     if w in self._word_index] for d in documents]
        V = len(self.vocabulary_)
        log_likelihood = 0.0
        total_tokens = 0
        for theta, doc in zip(doc_topics, docs):
            for w in doc:
                p = sum(
                    theta[k]
                    * (self._topic_word_counts[k][w] + self.beta)
                    / (self._topic_totals[k] + V * self.beta)
                    for k in range(self.num_topics)
                )
                log_likelihood += math.log(max(p, 1e-12))
                total_tokens += 1
        if total_tokens == 0:
            return float("inf")
        return math.exp(-log_likelihood / total_tokens)


# ---------------------------------------------------------------------------
# Keyword extraction: TF-IDF (corpus) and YAKE-like (single document)
# ---------------------------------------------------------------------------

def _keyword_tokens(text: str) -> List[str]:
    return [t for t in tokenize(text)
            if t not in STOPWORDS and len(t) > 2 and not t.isdigit()]


def tfidf_keywords(corpus: Sequence[str], doc_index: int, *,
                   top_n: int = 10) -> List[Tuple[str, float]]:
    """Top TF-IDF terms (unigrams + adjacent bigrams) of one document
    scored against the whole corpus."""
    if not 0 <= doc_index < len(corpus):
        raise IndexError("doc_index out of range")

    def terms(text: str) -> List[str]:
        toks = _keyword_tokens(text)
        return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]

    doc_terms = [terms(d) for d in corpus]
    df: Counter = Counter()
    for term_list in doc_terms:
        df.update(set(term_list))
    n_docs = len(corpus)
    tf = Counter(doc_terms[doc_index])
    total = sum(tf.values()) or 1
    scored = []
    for term, count in tf.items():
        idf = math.log((1 + n_docs) / (1 + df[term])) + 1.0
        scored.append((term, (count / total) * idf))
    scored.sort(key=lambda kv: kv[1], reverse=True)
    return scored[:top_n]


def yake_keywords(text: str, *, top_n: int = 10,
                  max_ngram: int = 2) -> List[Tuple[str, float]]:
    """YAKE-like single-document keyword extraction.

    Candidate unigrams/bigrams are scored by combining: normalized
    term frequency, early-position bonus, dispersion across sentences,
    and a length bonus.  Lower internal score = better keyword (as in
    YAKE); returned scores are inverted so higher = more important.
    Overlapping candidates are de-duplicated (a bigram suppresses its
    constituent unigrams when it ranks higher).
    """
    sentences = [s for s in re.split(r"[.!؟?؛\n]+", str(text)) if s.strip()]
    if not sentences:
        sentences = [str(text)]
    sent_tokens = [_keyword_tokens(s) for s in sentences]
    all_tokens = [t for toks in sent_tokens for t in toks]
    if not all_tokens:
        return []
    total = len(all_tokens)
    freq: Counter = Counter(all_tokens)
    first_pos: Dict[str, int] = {}
    for i, tok in enumerate(all_tokens):
        first_pos.setdefault(tok, i)
    dispersion: Dict[str, int] = {}
    for toks in sent_tokens:
        for tok in set(toks):
            dispersion[tok] = dispersion.get(tok, 0) + 1
    mean_freq = sum(freq.values()) / len(freq)
    std_freq = math.sqrt(
        sum((c - mean_freq) ** 2 for c in freq.values()) / len(freq)) or 1.0

    def term_score(term: str) -> float:
        words = term.split()
        # frequency component (YAKE TF-normalised)
        tf_norm = sum(freq[w] for w in words) / len(words)
        t_freq = tf_norm / (mean_freq + std_freq)
        # position: earlier first occurrence -> smaller (better) score
        pos = min(first_pos[w] for w in words)
        t_pos = math.log(math.log(3 + pos)) if pos > 0 else 0.1
        # dispersion: appearing in more sentences is better
        disp = max(dispersion.get(w, 1) for w in words) / len(sentences)
        t_disp = 1.0 - disp
        length_bonus = 1.0 + 0.15 * (len(words) - 1)
        # YAKE-style: lower is better
        return (t_pos * (1 + t_disp)) / (t_freq * length_bonus + 1e-9)

    candidates: Counter = Counter()
    for toks in sent_tokens:
        candidates.update(toks)
        if max_ngram >= 2:
            candidates.update(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    scored = sorted(((term, term_score(term)) for term in candidates),
                    key=lambda kv: kv[1])
    selected: List[Tuple[str, float]] = []
    used_words: set = set()
    for term, score in scored:
        words = set(term.split())
        if words & used_words and len(words) == 1:
            continue
        selected.append((term, round(1.0 / (1.0 + score), 4)))
        used_words.update(words)
        if len(selected) >= top_n:
            break
    return selected


def extract_keywords(text: str, *, corpus: Optional[Sequence[str]] = None,
                     top_n: int = 10) -> List[Tuple[str, float]]:
    """Keyword extraction entry point: TF-IDF if a corpus containing
    ``text`` is supplied, otherwise the YAKE-like single-doc scorer."""
    if corpus:
        try:
            idx = list(corpus).index(text)
        except ValueError:
            idx = None
        if idx is not None:
            return tfidf_keywords(corpus, idx, top_n=top_n)
    return yake_keywords(text, top_n=top_n)


if __name__ == "__main__":  # pragma: no cover - manual smoke demo
    clf = SentimentClassifier().fit()
    for sample in ("الخدمة ممتازة والطعام لذيذ جدا",
                   "التوصيل بطيء والطعام بارد وسيء",
                   "يفتح المتجر في الساعة التاسعة صباحا",
                   "السعر غالي لكن الطعم رائع والخدمة ممتازة"):
        print(clf.analyze(sample))
        print("  aspects:", extract_aspects(sample))
    cv = cross_validate()
    print("CV folds:", cv["fold_accuracies"],
          "mean:", round(cv["mean_accuracy"], 4),
          "macro-F1:", round(cv["pooled"]["macro_f1"], 4))
    print("confusion:", cv["pooled"]["confusion"])
    lda = LDA(num_topics=5, alpha=0.05, iterations=400, seed=7).fit(DEMO_CORPUS)
    for i, words in enumerate(lda.topics(6)):
        print(f"topic {i}:", "، ".join(words))
    print("perplexity:", round(lda.perplexity(), 2))
    print("keywords:", yake_keywords(DEMO_CORPUS[9] + ". " + DEMO_CORPUS[10]))
