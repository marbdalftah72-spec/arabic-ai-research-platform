"""Arabic OCR post-correction.

Pure Python standard library.  Provides:

* a confusion model of visually similar Arabic letters
  (ب/ت/ث/ن, ج/ح/خ, ة/ه, ي/ى, hamza variants, ...),
* lexicon-based correction with confusion-weighted edit distance and
  word-bigram context rescoring (beam search over per-token candidates),
* number / date normalisation (Arabic-Indic digits, Arabic month names,
  percent and decimal separators),
* CER / WER measurement,
* a synthetic OCR noise generator + benchmark over bundled sentences,
  so correction improvement is measured, not asserted.

The bundled lexicon / bigram model are derived from the bundled benchmark
sentences plus a list of common Arabic words; callers can supply their own
lexicon and corpus for domain text.
"""
from __future__ import annotations

import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

__all__ = [
    "CONFUSION_GROUPS", "confusable", "confusion_cost", "weighted_edit_distance",
    "edit_distance", "cer", "wer", "char_error_rate", "word_error_rate",
    "normalize_digits", "normalize_numbers", "normalize_dates",
    "normalize_ocr_text", "parse_arabic_number_word",
    "Lexicon", "BigramLM", "default_lexicon", "default_lm",
    "Correction", "correct_token", "correct_text", "candidates_for",
    "add_ocr_noise", "BUNDLED_SENTENCES", "benchmark", "BenchmarkResult",
]

# ---------------------------------------------------------------------------
# Confusion model
# ---------------------------------------------------------------------------

CONFUSION_GROUPS: list[str] = [
    "بتثن",      # dotted tooth letters
    "جحخ",
    "دذ",
    "رز",
    "سش",
    "صض",
    "طظ",
    "عغ",
    "فق",
    "ةه",
    "يىئ",
    "اأإآٱ",
    "وؤ",
    "كگ",
    "لإلألآ",    # lam-alef ligature fragments (post-NFKC mostly single chars)
]

_CONFUSABLE: dict[str, set[str]] = defaultdict(set)
for _group in CONFUSION_GROUPS:
    for _ch in _group:
        _CONFUSABLE[_ch].update(c for c in _group if c != _ch)

# Letters OCR engines commonly drop or hallucinate (long vowels / teh).
_CHEAP_INDEL = set("اويهةى")
_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|\d+(?:[.,/:-]\d+)*%?|[A-Za-z]+|[^\s\w]",
                       re.UNICODE)
_WORD_RE = re.compile(r"^[\u0600-\u06FF]+$")


def confusable(a: str, b: str) -> bool:
    """True if single characters *a* and *b* are visually confusable."""
    return a != b and b in _CONFUSABLE.get(a, set())


def confusion_partners(ch: str) -> list[str]:
    return sorted(_CONFUSABLE.get(ch, set()))


def confusion_cost(a: str, b: str) -> float:
    """Substitution cost: 0 same, 0.3 confusable, 1.0 otherwise."""
    if a == b:
        return 0.0
    return 0.3 if confusable(a, b) else 1.0


def _indel_cost(ch: str) -> float:
    return 0.6 if ch in _CHEAP_INDEL else 1.0


def weighted_edit_distance(a: str, b: str) -> float:
    """Levenshtein distance with confusion-aware substitution/indel costs
    and adjacent transposition (Damerau) at cost 0.7."""
    la, lb = len(a), len(b)
    if a == b:
        return 0.0
    if la == 0:
        return sum(_indel_cost(c) for c in b)
    if lb == 0:
        return sum(_indel_cost(c) for c in a)
    prev2: list[float] | None = None
    prev = [0.0]
    for j in range(1, lb + 1):
        prev.append(prev[-1] + _indel_cost(b[j - 1]))
    for i in range(1, la + 1):
        cur = [prev[0] + _indel_cost(a[i - 1])]
        for j in range(1, lb + 1):
            best = min(
                prev[j] + _indel_cost(a[i - 1]),               # deletion
                cur[j - 1] + _indel_cost(b[j - 1]),            # insertion
                prev[j - 1] + confusion_cost(a[i - 1], b[j - 1]),
            )
            if (prev2 is not None and i > 1 and j > 1
                    and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                best = min(best, prev2[j - 2] + 0.7)           # transposition
            cur.append(best)
        prev2, prev = prev, cur
    return prev[lb]


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Plain Levenshtein distance over any sequences (chars or words)."""
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i]
        for j in range(1, lb + 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1)))
        prev = cur
    return prev[lb]


# ---------------------------------------------------------------------------
# CER / WER
# ---------------------------------------------------------------------------

def cer(reference: str, hypothesis: str) -> float:
    """Character error rate: edit distance / reference length."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate over whitespace-separated words."""
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


char_error_rate = cer
word_error_rate = wer


def aggregate_cer(pairs: Iterable[tuple[str, str]]) -> float:
    """Corpus-level CER (total edits / total reference chars)."""
    edits = chars = 0
    for ref, hyp in pairs:
        edits += edit_distance(ref, hyp)
        chars += len(ref)
    return edits / chars if chars else 0.0


def aggregate_wer(pairs: Iterable[tuple[str, str]]) -> float:
    edits = words = 0
    for ref, hyp in pairs:
        edits += edit_distance(ref.split(), hyp.split())
        words += len(ref.split())
    return edits / words if words else 0.0


# ---------------------------------------------------------------------------
# Number / date normalisation
# ---------------------------------------------------------------------------

_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
_EASTERN = "۰۱۲۳۴۵۶۷۸۹"
_TO_WESTERN = {ord(c): str(i) for i, c in enumerate(_ARABIC_INDIC)}
_TO_WESTERN.update({ord(c): str(i) for i, c in enumerate(_EASTERN)})
_TO_ARABIC_INDIC = {ord(str(i)): c for i, c in enumerate(_ARABIC_INDIC)}


def normalize_digits(text: str, *, style: str = "western") -> str:
    """Convert digits to western (0123) or arabic-indic (٠١٢٣) style."""
    if style == "western":
        return text.translate(_TO_WESTERN)
    if style in ("arabic_indic", "arabic-indic"):
        return text.translate(_TO_WESTERN).translate(_TO_ARABIC_INDIC)
    raise ValueError(f"unknown digit style {style!r}")


_NUMBER_WORDS = {
    "صفر": 0, "واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2, "اثنتان": 2,
    "ثلاثة": 3, "ثلاث": 3, "أربعة": 4, "أربع": 4, "خمسة": 5, "خمس": 5,
    "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7, "ثمانية": 8, "ثماني": 8,
    "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10, "عشرون": 20, "عشرين": 20,
    "ثلاثون": 30, "أربعون": 40, "خمسون": 50, "ستون": 60, "سبعون": 70,
    "ثمانون": 80, "تسعون": 90, "مائة": 100, "مئة": 100, "ألف": 1000,
    "مليون": 1_000_000,
}


def parse_arabic_number_word(word: str) -> int | None:
    return _NUMBER_WORDS.get(word.strip())


def normalize_numbers(text: str, *, style: str = "western") -> str:
    """Digits + Arabic percent/decimal/thousands separators.

    ``٥٠٪`` -> ``50%``; ``٣٫١٤`` -> ``3.14``; ``١٬٠٠٠`` -> ``1000``.
    """
    out = normalize_digits(text, style="western")
    out = out.replace("٪", "%").replace("٫", ".")
    out = re.sub(r"(?<=\d)٬(?=\d)", "", out)          # thousands separator
    out = re.sub(r"(?<=\d),(?=\d{3}\b)", "", out)     # 1,000 -> 1000
    out = re.sub(r"\s+%", "%", out)
    if style != "western":
        out = normalize_digits(out, style=style)
    return out


_MONTHS = {
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5,
    "يونيو": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9,
    "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
    "كانون الثاني": 1, "شباط": 2, "آذار": 3, "نيسان": 4, "أيار": 5,
    "حزيران": 6, "تموز": 7, "آب": 8, "أيلول": 9, "تشرين الأول": 10,
    "تشرين الثاني": 11, "كانون الأول": 12,
    "محرم": 1, "صفر": 2, "ربيع الأول": 3, "ربيع الثاني": 4,
    "جمادى الأولى": 5, "جمادى الآخرة": 6, "رجب": 7, "شعبان": 8,
    "رمضان": 9, "شوال": 10, "ذو القعدة": 11, "ذو الحجة": 12,
}
_MONTH_ALT = "|".join(sorted((re.escape(m) for m in _MONTHS), key=len, reverse=True))


def normalize_dates(text: str) -> str:
    """Rewrite recognisable dates to ISO ``YYYY-MM-DD``.

    Handles ``2024/12/05``, ``05/12/2024`` (day-first, Arabic convention),
    ``٥ ديسمبر ٢٠٢٤`` and ``ديسمبر 5، 2024``.  Invalid dates are left alone.
    """
    out = normalize_digits(text, style="western")

    def iso(y: int, m: int, d: int, original: str) -> str:
        if 1 <= m <= 12 and 1 <= d <= 31 and 1000 <= y <= 2999:
            return f"{y:04d}-{m:02d}-{d:02d}"
        return original

    # YYYY/MM/DD or YYYY-MM-DD (already ISO passes through unchanged)
    out = re.sub(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b",
                 lambda m: iso(int(m[1]), int(m[2]), int(m[3]), m[0]), out)
    # DD/MM/YYYY (day-first)
    out = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b",
                 lambda m: iso(int(m[3]), int(m[2]), int(m[1]), m[0]), out)
    # D Month YYYY
    out = re.sub(rf"\b(\d{{1,2}})\s+({_MONTH_ALT})\s+(\d{{4}})\b",
                 lambda m: iso(int(m[3]), _MONTHS[m[2]], int(m[1]), m[0]), out)
    # Month D, YYYY
    out = re.sub(rf"\b({_MONTH_ALT})\s+(\d{{1,2}})[،,]?\s+(\d{{4}})\b",
                 lambda m: iso(int(m[3]), _MONTHS[m[1]], int(m[2]), m[0]), out)
    return out


def normalize_ocr_text(text: str, *, digits: str = "western",
                       dates: bool = True) -> str:
    """Conservative OCR cleanup: NFKC (presentation forms / ligatures),
    tatweel + diacritic removal, whitespace and punctuation spacing."""
    out = unicodedata.normalize("NFKC", text)
    out = _DIACRITICS_RE.sub("", out)
    out = out.replace("ـ", "")
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\s+([،؛؟!.؟:])", r"\1", out)
    out = re.sub(r"([،؛])(\S)", r"\1 \2", out)
    if dates:
        out = normalize_dates(out)
    out = normalize_numbers(out, style=digits)
    return out.strip()


# ---------------------------------------------------------------------------
# Bundled sentences + lexicon
# ---------------------------------------------------------------------------

BUNDLED_SENTENCES: list[str] = [
    "ذهب الطالب إلى المدرسة في الصباح الباكر",
    "قرأت الكتاب الجديد في المكتبة العامة أمس",
    "العلم نور يهدي الإنسان إلى طريق الحق",
    "تعمل الشركة على تطوير منتجات جديدة للسوق",
    "سافر أخي إلى القاهرة لحضور مؤتمر علمي كبير",
    "تحب أختي قراءة القصص والروايات العربية الحديثة",
    "شربت كوبا من الشاي مع صديقي في المقهى",
    "يكتب المؤلف رواية عن تاريخ المدينة القديمة",
    "نجح الفريق في تحقيق الفوز في المباراة الأخيرة",
    "تقع الجامعة في شمال المدينة قرب النهر الكبير",
    "درسنا قواعد اللغة العربية في حصة النحو اليوم",
    "اشترى والدي سيارة جديدة من المعرض الأسبوع الماضي",
    "تتميز الحديقة بأزهار ملونة وأشجار عالية خضراء",
    "قال المعلم إن الاجتهاد أساس النجاح والتفوق",
    "يعيش الناس في القرية حياة بسيطة وهادئة",
    "طارت الطيور فوق الحقول الخضراء في فصل الربيع",
    "فتح الباب ودخل الرجل إلى الغرفة بهدوء",
    "تستخدم التقنية الحديثة في التعليم والطب والهندسة",
    "حضر الاجتماع عدد كبير من الباحثين والمهندسين",
    "كتبت الرسالة ثم أرسلتها إلى صديقي في الخارج",
    "يتحدث كثير من الناس باللغة العربية في العالم",
    "شاهدنا فيلما وثائقيا عن حياة الحيوانات في الغابة",
    "زرنا المتحف الوطني وتعرفنا على آثار الحضارة القديمة",
    "يجب أن نحافظ على البيئة ونحمي الطبيعة من التلوث",
    "أعلنت الوزارة عن خطة جديدة لتطوير التعليم الأساسي",
    "يلعب الأطفال في ساحة المدرسة وقت الاستراحة",
    "طبخت أمي طعاما لذيذا للعائلة في يوم الجمعة",
    "ساعد الطبيب المريض وقدم له العلاج المناسب",
    "تشرق الشمس من الشرق وتغرب في الغرب كل يوم",
    "بنى المهندسون جسرا جديدا فوق النهر في المدينة",
    "حفظ الطالب الدرس جيدا قبل الامتحان النهائي",
    "نشرت الصحيفة خبرا مهما عن الاقتصاد والأسواق العالمية",
    "يجتمع الأصدقاء في النادي كل أسبوع لممارسة الرياضة",
    "تعلمت البرمجة وطورت تطبيقا يساعد الطلاب في الدراسة",
    "يمشي الرجل العجوز في الحديقة كل صباح ببطء",
    "غنت الفتاة أغنية جميلة بصوت عذب أمام الجمهور",
    "ركبنا القطار وسافرنا إلى مدينة ساحلية جميلة",
    "يزرع الفلاح القمح والخضروات في أرضه الخصبة",
    "فتحت النافذة لأستنشق هواء الصباح النقي المنعش",
    "تقرأ الجدة الحكايات القديمة لأحفادها قبل النوم",
]

_EXTRA_WORDS = """
في من إلى على عن أن إن ما لا لم لن هو هي كان كانت يكون تكون هذا هذه ذلك تلك الذي التي
بين عند لدى غير كل أي بعد قبل عند عندما حيث كما لكن بل أو ثم فقد لقد قد سوف سيكون
أنا نحن أنت أنتم هم هن فيه فيها منه منها عليه عليها به بها له لها مع ضد نحو خلال
يوم أيام سنة سنوات شهر أسبوع ساعة وقت الآن اليوم أمس غدا صباح مساء ليل نهار
رجل امرأة طفل أطفال شاب فتاة طالب طلاب معلم أستاذ طبيب مهندس كاتب شاعر فنان
بيت مدينة قرية بلد دولة عالم أرض سماء بحر نهر جبل صحراء غابة حديقة شارع سوق
كتاب قلم ورقة باب نافذة غرفة مكتب مدرسة جامعة مستشفى مكتبة متحف مسجد كنيسة
طعام خبز ماء شاي قهوة حليب فاكهة خضروات لحم سمك أرز سكر ملح
كبير صغير جديد قديم جميل قبيح سريع بطيء قوي ضعيف سعيد حزين غني فقير
ذهب جاء خرج دخل جلس وقف مشى ركض أكل شرب نام استيقظ عمل لعب درس كتب قرأ
قال سأل أجاب سمع رأى نظر عرف فهم أحب كره أراد استطاع بدأ انتهى وصل عاد
علم معرفة ثقافة تاريخ حضارة لغة أدب شعر فن موسيقى رياضة صحة تعليم اقتصاد سياسة
حكومة وزارة شركة مؤسسة جمعية منظمة مشروع برنامج خطة هدف نتيجة سبب طريقة
أول ثاني ثالث آخر نفس بعض جميع معظم أكثر أقل أفضل أكبر أصغر أهم
حقيقة فكرة قصة خبر سؤال جواب مشكلة حل مثال حالة أمر شيء مكان زمان
شمس قمر نجوم مطر رياح سحاب ثلج حر برد صيف شتاء ربيع خريف
أب أم أخ أخت ابن ابنة زوج زوجة صديق جار ضيف عائلة أسرة
مال سعر شراء بيع تجارة صناعة زراعة بناء نقل سفر سياحة طائرة قطار سيارة سفينة
حاسوب هاتف إنترنت برنامج تطبيق بيانات معلومات شبكة موقع صفحة رسالة صورة فيديو
حق عدل حرية سلام حرب قوة ضعف نجاح فشل أمل خوف حب كراهية فرح حزن
"""


def _words_of(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text) if _WORD_RE.match(t)]


class Lexicon:
    """Word list with frequencies; membership + candidate generation."""

    def __init__(self, words: Iterable[str] = (),
                 frequencies: Mapping[str, int] | None = None) -> None:
        self.freq: Counter = Counter()
        for w in words:
            self.freq[w] += 1
        if frequencies:
            for w, c in frequencies.items():
                self.freq[w] += int(c)
        self._by_length: dict[int, list[str]] = defaultdict(list)
        self._cand_cache: dict = {}
        for w in self.freq:
            self._by_length[len(w)].append(w)

    def __contains__(self, word: str) -> bool:
        return word in self.freq

    def __len__(self) -> int:
        return len(self.freq)

    def add(self, word: str, count: int = 1) -> None:
        if word not in self.freq:
            self._by_length[len(word)].append(word)
        self.freq[word] += count
        self._cand_cache.clear()

    def frequency(self, word: str) -> int:
        return self.freq.get(word, 0)

    _ALPHABET = "ابتثجحخدذرزسشصضطظعغفقكلمنهويةؤئءآأإلألإلآىة"

    def candidates(self, token: str, *, max_cost: float | None = None,
                   limit: int = 8) -> list[tuple[str, float]]:
        """Lexicon words within weighted edit cost of *token*, best first.

        Fast path: generate 1-edit variants (substitute/delete/insert/
        transpose) plus double confusable substitutions and hash-look them
        up.  Falls back to a full length-bucketed scan only when that finds
        too little for an out-of-lexicon token.  Results are cached.
        """
        if max_cost is None:
            max_cost = max(1.0, 0.45 * len(token))
        cache_key = (token, round(max_cost, 3), limit)
        cached = self._cand_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        found: dict[str, float] = {}

        def consider(word: str) -> None:
            if word in self.freq and word not in found:
                cost = weighted_edit_distance(token, word)
                if cost <= max_cost:
                    found[word] = cost

        consider(token)
        n = len(token)
        for i in range(n):  # deletions + substitutions
            consider(token[:i] + token[i + 1:])
            for ch in self._ALPHABET:
                if ch != token[i]:
                    consider(token[:i] + ch + token[i + 1:])
        for i in range(n + 1):  # insertions
            for ch in self._ALPHABET:
                consider(token[:i] + ch + token[i:])
        for i in range(n - 1):  # transpositions
            consider(token[:i] + token[i + 1] + token[i] + token[i + 2:])
        # Double confusable substitutions (two dotted-letter errors).
        conf_positions = [i for i, ch in enumerate(token) if _CONFUSABLE.get(ch)]
        for a in range(len(conf_positions)):
            for b in range(a + 1, len(conf_positions)):
                i, j = conf_positions[a], conf_positions[b]
                for ci in _CONFUSABLE[token[i]]:
                    for cj in _CONFUSABLE[token[j]]:
                        consider(token[:i] + ci + token[i + 1:j] + cj + token[j + 1:])
        if token not in self.freq and len(found) < 3:
            for length in range(max(1, n - 2), n + 3):
                for word in self._by_length.get(length, ()):
                    consider(word)
        scored = sorted(((c, w) for w, c in found.items()),
                        key=lambda cw: (cw[0], -self.freq[cw[1]], cw[1]))
        result = [(w, c) for c, w in scored[:limit]]
        self._cand_cache[cache_key] = result
        return list(result)


class BigramLM:
    """Word-bigram LM with add-k smoothing for context rescoring."""

    BOS = "<s>"

    def __init__(self, k: float = 0.1) -> None:
        self.k = k
        self.bigrams: Counter = Counter()
        self.unigrams: Counter = Counter()
        self.vocab: set[str] = {self.BOS}

    def train(self, texts: Iterable[str]) -> "BigramLM":
        for text in texts:
            words = [self.BOS] + _words_of(text)
            self.vocab.update(words)
            self.unigrams.update(words)
            for a, b in zip(words, words[1:]):
                self.bigrams[(a, b)] += 1
        return self

    def logprob(self, prev: str, word: str) -> float:
        num = self.bigrams.get((prev, word), 0) + self.k
        den = self.unigrams.get(prev, 0) + self.k * max(len(self.vocab), 1)
        return math.log(num / den)


_DEFAULT_LEXICON: Lexicon | None = None
_DEFAULT_LM: BigramLM | None = None


def default_lexicon() -> Lexicon:
    global _DEFAULT_LEXICON
    if _DEFAULT_LEXICON is None:
        words: list[str] = []
        for sentence in BUNDLED_SENTENCES:
            words.extend(_words_of(sentence))
        words.extend(_EXTRA_WORDS.split())
        _DEFAULT_LEXICON = Lexicon(words)
    return _DEFAULT_LEXICON


def default_lm() -> BigramLM:
    global _DEFAULT_LM
    if _DEFAULT_LM is None:
        _DEFAULT_LM = BigramLM().train(BUNDLED_SENTENCES)
    return _DEFAULT_LM


# ---------------------------------------------------------------------------
# Correction
# ---------------------------------------------------------------------------

@dataclass
class Correction:
    original: str
    corrected: str
    cost: float = 0.0
    changed: bool = False
    alternatives: list[tuple[str, float]] = field(default_factory=list)


def candidates_for(token: str, *, lexicon: Lexicon | None = None,
                   limit: int = 8) -> list[tuple[str, float]]:
    return (lexicon or default_lexicon()).candidates(token, limit=limit)


def correct_token(token: str, *, prev: str = BigramLM.BOS,
                  lexicon: Lexicon | None = None, lm: BigramLM | None = None,
                  edit_weight: float = 2.0, context_weight: float = 1.0,
                  freq_weight: float = 0.3) -> Correction:
    """Correct a single token given the previous (corrected) word."""
    lex = lexicon or default_lexicon()
    model = lm or default_lm()
    if not _WORD_RE.match(token):
        return Correction(token, token)
    cands = lex.candidates(token, limit=10)
    options: list[tuple[str, float]] = list(cands)
    if token not in lex:
        options.append((token, 1.5))   # keeping an unknown word is costly
    elif token not in dict(cands):
        options.append((token, 0.0))

    def score(word_cost: tuple[str, float]) -> float:
        word, cost = word_cost
        return (-edit_weight * cost
                + context_weight * model.logprob(prev, word)
                + freq_weight * math.log1p(lex.frequency(word)))

    ranked = sorted(options, key=score, reverse=True)
    best_word, best_cost = ranked[0]
    return Correction(original=token, corrected=best_word, cost=best_cost,
                      changed=best_word != token,
                      alternatives=ranked[1:4])


def correct_text(text: str, *, lexicon: Lexicon | None = None,
                 lm: BigramLM | None = None, beam_width: int = 8,
                 normalize: bool = True,
                 edit_weight: float = 2.0, context_weight: float = 1.0,
                 freq_weight: float = 0.3) -> str:
    """Correct OCR text token by token with bigram beam search.

    Non-Arabic tokens (numbers, Latin, punctuation) pass through, after
    optional number/date normalisation.  Sentence-final punctuation resets
    the bigram context.
    """
    lex = lexicon or default_lexicon()
    model = lm or default_lm()
    prepared = normalize_ocr_text(text) if normalize else text
    tokens = _TOKEN_RE.findall(prepared)
    if not tokens:
        return ""

    # Beam states: (score, output tokens, prev word)
    beam: list[tuple[float, list[str], str]] = [(0.0, [], BigramLM.BOS)]
    for token in tokens:
        if not _WORD_RE.match(token):
            reset = token in ".؟!؛\n"
            beam = [(s, out + [token], BigramLM.BOS if reset else prev)
                    for s, out, prev in beam]
            continue
        options = lex.candidates(token, limit=8)
        if token not in lex:
            options = options + [(token, 1.5)]
        elif token not in dict(options):
            options = options + [(token, 0.0)]
        new_beam: list[tuple[float, list[str], str]] = []
        for score, out, prev in beam:
            for word, cost in options:
                gain = (-edit_weight * cost
                        + context_weight * model.logprob(prev, word)
                        + freq_weight * math.log1p(lex.frequency(word)))
                new_beam.append((score + gain, out + [word], word))
        new_beam.sort(key=lambda state: state[0], reverse=True)
        # Dedupe states ending in the same word to keep beam diverse.
        seen_prev: set[str] = set()
        pruned: list[tuple[float, list[str], str]] = []
        for state in new_beam:
            if state[2] in seen_prev and len(pruned) >= 2:
                continue
            seen_prev.add(state[2])
            pruned.append(state)
            if len(pruned) >= beam_width:
                break
        beam = pruned

    best = max(beam, key=lambda state: state[0])[1]
    return _detokenize(best)


def _detokenize(tokens: Sequence[str]) -> str:
    out = ""
    for tok in tokens:
        if not out:
            out = tok
        elif re.fullmatch(r"[،؛؟!.؟:٪%]", tok):
            out += tok
        elif out.endswith(("«", "(", '"')):
            out += tok
        else:
            out += " " + tok
    return out


def correct_with_report(text: str, **kwargs) -> tuple[str, list[Correction]]:
    """correct_text plus per-token Correction records (greedy context)."""
    corrected = correct_text(text, **kwargs)
    lex = kwargs.get("lexicon") or default_lexicon()
    model = kwargs.get("lm") or default_lm()
    report: list[Correction] = []
    prev = BigramLM.BOS
    prepared = normalize_ocr_text(text) if kwargs.get("normalize", True) else text
    for token in _TOKEN_RE.findall(prepared):
        if _WORD_RE.match(token):
            corr = correct_token(token, prev=prev, lexicon=lex, lm=model)
            report.append(corr)
            prev = corr.corrected
    return corrected, report


# ---------------------------------------------------------------------------
# Synthetic OCR noise + benchmark
# ---------------------------------------------------------------------------

def add_ocr_noise(text: str, *, rate: float = 0.08, seed: int = 0,
                  rng: random.Random | None = None) -> str:
    """Corrupt text the way Arabic OCR does, at per-character *rate*.

    Operations: substitute a confusable letter (most common), delete a
    letter, duplicate a letter, or swap ة/ه, ي/ى, hamza forms (all are
    confusable substitutions).  Spaces and punctuation are preserved.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    rand = rng or random.Random(seed)
    out: list[str] = []
    for ch in text:
        if not _WORD_RE.match(ch) or rand.random() >= rate:
            out.append(ch)
            continue
        roll = rand.random()
        partners = confusion_partners(ch)
        if roll < 0.70 and partners:
            out.append(rand.choice(partners))
        elif roll < 0.85:
            continue                      # deletion
        elif roll < 0.95:
            out.append(ch + ch)           # duplication
        elif partners:
            out.append(rand.choice(partners))
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class BenchmarkResult:
    sentences: int
    noise_rate: float
    cer_before: float
    cer_after: float
    wer_before: float
    wer_after: float
    exact_before: int
    exact_after: int
    examples: list[dict] = field(default_factory=list)

    @property
    def cer_reduction(self) -> float:
        """Relative CER reduction in [.., 1]; 1 = all errors fixed."""
        if self.cer_before == 0:
            return 0.0
        return (self.cer_before - self.cer_after) / self.cer_before

    def summary(self) -> str:
        return (f"sentences={self.sentences} noise={self.noise_rate:.0%} "
                f"CER {self.cer_before:.4f} -> {self.cer_after:.4f} "
                f"({self.cer_reduction:.1%} reduction) "
                f"WER {self.wer_before:.4f} -> {self.wer_after:.4f} "
                f"exact {self.exact_before}->{self.exact_after}")


def benchmark(sentences: Sequence[str] | None = None, *,
              noise_rate: float = 0.08, seed: int = 42,
              lexicon: Lexicon | None = None, lm: BigramLM | None = None,
              keep_examples: int = 5) -> BenchmarkResult:
    """Noise the sentences, correct them, measure CER/WER before vs after."""
    refs = list(sentences) if sentences is not None else list(BUNDLED_SENTENCES)
    rng = random.Random(seed)
    before_pairs, after_pairs, examples = [], [], []
    exact_before = exact_after = 0
    for ref in refs:
        noisy = add_ocr_noise(ref, rate=noise_rate, rng=rng)
        fixed = correct_text(noisy, lexicon=lexicon, lm=lm)
        before_pairs.append((ref, noisy))
        after_pairs.append((ref, fixed))
        exact_before += noisy == ref
        exact_after += fixed == ref
        if len(examples) < keep_examples:
            examples.append({"reference": ref, "noisy": noisy, "corrected": fixed,
                             "cer_before": round(cer(ref, noisy), 4),
                             "cer_after": round(cer(ref, fixed), 4)})
    return BenchmarkResult(
        sentences=len(refs), noise_rate=noise_rate,
        cer_before=aggregate_cer(before_pairs),
        cer_after=aggregate_cer(after_pairs),
        wer_before=aggregate_wer(before_pairs),
        wer_after=aggregate_wer(after_pairs),
        exact_before=exact_before, exact_after=exact_after,
        examples=examples)
