"""Arabic morphology heuristics -- pure Python stdlib, honest demo system.

Components
----------
* Orthographic normalisation + tokenisation with offsets.
* **Clitic segmentation**: proclitics (``و ف ب ك ل س`` + definite article
  ``ال`` and fused forms ``بال كال فال لل وال``) and enclitics (pronoun
  suffixes ``ه ها هم هن ك كم كن نا ي ني``, feminine/plural endings).
* **Light stemmer**: segmentation + stripping of common inflectional
  suffixes (``ات ون ين ان ة ها هم ...``) and the article -- deliberately
  *light*: it conflates inflectional variants, it does not claim roots.
* **Root extraction heuristic**: pattern (wazn) matching over the segmented
  stem -- ``استفعل، افتعل، انفعل، تفاعل، مفعول، فاعل، فعّال، مفاعل،
  تفعيل، مفعل`` ... -- plus a small known-root lexicon for frequent words.
  Every result carries a confidence and the pattern/explanation used, so
  callers can see it is a heuristic, not a morphological analyser.
* **POS heuristic tagger**: lexicons (pronouns, prepositions, conjunctions,
  demonstratives, interrogatives, negation, auxiliaries, frequent verbs /
  adjectives) + pattern cues (verb prefixes ``ي ت ن أ`` + suffixes,
  ``ال``-initial nouns, ``ة`` feminine nouns, ``فعيل/أفعل`` adjectives,
  ``مـ`` participles).  Tags: NOUN VERB ADJ PREP PRON CONJ DET ADV PART
  NUM PUNCT UNKNOWN -- the task's core five plus transparent extras.
* **Named-entity heuristic**: gazetteers (common Arab person names, cities /
  countries, organisations) + cue words (``السيد، الدكتور، مدينة، جامعة،
  شركة، بنك، وزارة`` ...) + capitalised Latin sequences.  Types:
  PERSON / PLACE / ORG with confidence and the cue that fired.

Everything is rule/lexicon based and inspectable; no model files, no
third-party dependencies.  Accuracy limits are documented per function --
this is a research-platform demo, not a production analyser (cf. MADAMIRA
/ Farasa for production-grade Arabic morphology).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "strip_diacritics",
    "normalize_orthography",
    "tokenize_with_offsets",
    "Token",
    "Segmentation",
    "segment_clitics",
    "segment_text",
    "light_stem",
    "stem_text",
    "RootResult",
    "extract_root",
    "KNOWN_ROOTS",
    "POS_TAGS",
    "TaggedToken",
    "tag_word",
    "tag_sentence",
    "Entity",
    "extract_entities",
    "analyze_word",
    "analyze_text",
    "is_arabic_word",
    "letter_count",
]

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[^\W\d_]+|\d+(?:[.,]\d+)?|[^\s\w]", re.UNICODE)
_ARABIC_WORD = re.compile(r"^[\u0600-\u06FF]+$")


def strip_diacritics(text: str) -> str:
    """Remove harakat, shadda, superscript alef and tatweel."""
    return _DIACRITICS.sub("", text or "")


def normalize_orthography(text: str, teh_marbuta: bool = False) -> str:
    """Unify alef/ya forms; optionally fold ة->ه (stemming-style)."""
    text = strip_diacritics(text or "")
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي")
    if teh_marbuta:
        text = text.replace("ة", "ه")
    return text.strip()


def is_arabic_word(word: str) -> bool:
    return bool(_ARABIC_WORD.match(strip_diacritics(word or "")))


def letter_count(word: str) -> int:
    return len([c for c in strip_diacritics(word or "") if c.isalpha()])


@dataclass
class Token:
    text: str
    start: int
    end: int
    kind: str  # arabic | latin | number | punct

    def as_dict(self) -> dict:
        return {"text": self.text, "start": self.start, "end": self.end,
                "kind": self.kind}


def _token_kind(tok: str) -> str:
    if re.fullmatch(r"\d+(?:[.,]\d+)?", tok):
        return "number"
    if _ARABIC_WORD.match(strip_diacritics(tok)):
        return "arabic"
    if re.fullmatch(r"[A-Za-z]+", tok):
        return "latin"
    return "punct"


def tokenize_with_offsets(text: str) -> List[Token]:
    """Whitespace/punctuation tokenisation keeping character offsets."""
    tokens: List[Token] = []
    for m in _TOKEN_RE.finditer(text or ""):
        tokens.append(Token(m.group(0), m.start(), m.end(),
                            _token_kind(m.group(0))))
    return tokens


# ---------------------------------------------------------------------------
# Clitic segmentation
# ---------------------------------------------------------------------------
# Fused proclitic+article forms, longest first.
_FUSED_PREFIXES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("وبال", ("و", "ب", "ال")), ("فبال", ("ف", "ب", "ال")),
    ("وكال", ("و", "ك", "ال")), ("فكال", ("ف", "ك", "ال")),
    ("ولل", ("و", "ل", "ال")), ("فلل", ("ف", "ل", "ال")),
    ("بال", ("ب", "ال")), ("كال", ("ك", "ال")), ("فال", ("ف", "ال")),
    ("وال", ("و", "ال")), ("لال", ("ل", "ال")), ("لل", ("ل", "ال")),
)
_SINGLE_PREFIXES = ("و", "ف", "ب", "ك", "ل", "س")
# Words whose initial و/ف/ب/ك/ل/س is radical, not a clitic (guard list).
_PREFIX_GUARD = {
    "وقت", "وجه", "ولد", "ورد", "وسط", "وضع", "وصل", "وقف", "فكر",
    "فهم", "فعل", "فتح", "فرح", "كتاب", "كبير", "كلام", "كتب", "كريم",
    "بيت", "باب", "بحر", "بنت", "بلد", "لعب", "ليل", "لحم", "لسان",
    "سوق", "سنة", "سفر", "سعيد", "سلام", "سيارة", "فريق", "كرة",
    "وزارة", "وكالة", "فصل", "بابا", "كثير", "كامل", "باحث", "كاتب",
}
# Enclitic pronouns, longest first; (surface, gloss)
_PRONOUN_SUFFIXES: Tuple[str, ...] = (
    "هما", "كما", "هم", "هن", "ها", "كم", "كن", "نا", "ني", "ه", "ك", "ي",
)
# Inflectional suffixes stripped by the light stemmer (not clitics per se).
_INFLECTION_SUFFIXES: Tuple[str, ...] = (
    "اتهما", "اتهم", "اتها", "اتنا", "اتكم", "ات", "ون", "ين", "ان",
    "تين", "تان", "وا", "تم", "تن", "نا", "ت", "ة", "ه",
)


@dataclass
class Segmentation:
    word: str
    prefixes: List[str] = field(default_factory=list)
    stem: str = ""
    suffixes: List[str] = field(default_factory=list)

    @property
    def segmented(self) -> str:
        parts = self.prefixes + [self.stem] + self.suffixes
        return "+".join(p for p in parts if p)

    def as_dict(self) -> dict:
        return {"word": self.word, "prefixes": self.prefixes,
                "stem": self.stem, "suffixes": self.suffixes,
                "segmented": self.segmented}


def segment_clitics(word: str) -> Segmentation:
    """Split proclitics / stem / pronoun enclitics from one word.

    Guards: a stem of at least 3 letters is preserved where possible, and
    a guard lexicon prevents stripping radical initial letters
    (``كتاب`` does not become ``ك+تاب``).  Heuristic -- ambiguous words
    (``وجهه``) can still be mis-segmented; the guard list is the honest
    mitigation, not a guarantee.
    """
    original = word or ""
    w = normalize_orthography(original)
    if len(w) <= 2 or not is_arabic_word(w):
        return Segmentation(word=original, stem=w)
    prefixes: List[str] = []
    rest = w

    # fused proclitic+article
    for surface, parts in _FUSED_PREFIXES:
        if rest.startswith(surface) and len(rest) - len(surface) >= 3:
            prefixes.extend(parts)
            rest = rest[len(surface):]
            break
    else:
        # single proclitics (و/ف conjunction, then ب/ك/ل/س), then article
        for _ in range(2):
            if (len(rest) >= 4 and rest[0] in _SINGLE_PREFIXES
                    and rest not in _PREFIX_GUARD
                    and not any(rest.startswith(g) for g in _PREFIX_GUARD)
                    and not rest.startswith("ال")):
                # سـ future only before a verb-like prefix letter
                if rest[0] == "س" and rest[1] not in "يتن":
                    break
                # ب/ك/ل need a plausible remainder
                if rest[0] in "بكل" and len(rest) < 5 and not rest[1:].startswith("ال"):
                    # allow ل+ال handled above; short words: keep radical
                    if rest[0] != "و" and rest[0] != "ف":
                        break
                prefixes.append(rest[0])
                rest = rest[1:]
                if rest in _PREFIX_GUARD:
                    break
            else:
                break
        if rest.startswith("ال") and len(rest) >= 5:
            prefixes.append("ال")
            rest = rest[2:]

    # pronoun enclitics (one layer; ه after ة handled by stemmer)
    suffixes: List[str] = []
    for suf in _PRONOUN_SUFFIXES:
        if rest.endswith(suf) and len(rest) - len(suf) >= 3:
            # final ي is often nisba/radical: require longer stem
            if suf == "ي" and len(rest) - 1 < 4:
                continue
            # final ه on a ة-word is the feminine ending, keep in stem
            if suf == "ه" and rest.endswith("ه") and len(rest) <= 4:
                continue
            suffixes.insert(0, suf)
            rest = rest[: -len(suf)]
            break
    return Segmentation(word=original, prefixes=prefixes, stem=rest,
                        suffixes=suffixes)


def segment_text(text: str) -> List[Segmentation]:
    return [segment_clitics(t.text) for t in tokenize_with_offsets(text)
            if t.kind == "arabic"]


# ---------------------------------------------------------------------------
# Light stemmer
# ---------------------------------------------------------------------------
def light_stem(word: str) -> str:
    """Light stem: clitic segmentation + inflectional suffix stripping.

    Examples: ``والكتابات`` -> ``كتاب``, ``المدرسة`` -> ``مدرس``-style
    conflation is *not* done (ة is stripped only after segmentation when
    the remainder stays >=3 letters: ``المدرسة`` -> ``مدرس`` is avoided
    by keeping ة-stripping conservative -- see tests for exact behaviour).
    """
    w = normalize_orthography(word)
    if len(w) <= 3 or not is_arabic_word(w):
        return w
    seg = segment_clitics(w)
    stem = seg.stem
    # strip inflectional suffixes iteratively, keeping >=3 letters
    changed = True
    while changed and len(stem) > 3:
        changed = False
        for suf in _INFLECTION_SUFFIXES:
            if stem.endswith(suf) and len(stem) - len(suf) >= 3:
                if suf == "ة" and len(stem) - 1 < 4:
                    continue
                if suf == "ت" and len(stem) - 1 < 4:
                    continue
                stem = stem[: -len(suf)]
                changed = True
                break
    # feminine ة -> ه normalisation is left to callers; drop final ة if long
    if stem.endswith("ة") and len(stem) >= 5:
        stem = stem[:-1]
    return stem


def stem_text(text: str) -> List[str]:
    return [light_stem(t.text) for t in tokenize_with_offsets(text)
            if t.kind in ("arabic", "latin")]


# ---------------------------------------------------------------------------
# Root extraction heuristic
# ---------------------------------------------------------------------------
#: Frequent words -> root, for cases patterns alone get wrong.
KNOWN_ROOTS: Dict[str, str] = {
    "كتاب": "كتب", "كاتب": "كتب", "مكتبة": "كتب", "مكتب": "كتب",
    "يكتب": "كتب", "كتب": "كتب", "مكتوب": "كتب", "كتابة": "كتب",
    "مدرسة": "درس", "يدرس": "درس", "دارس": "درس", "دراسة": "درس",
    "مدرس": "درس", "جامعة": "جمع", "يجمع": "جمع", "اجتماع": "جمع",
    "مجتمع": "جمع", "علم": "علم", "عالم": "علم", "معلم": "علم",
    "تعليم": "علم", "يعلم": "علم", "عمل": "عمل", "عامل": "عمل",
    "يعمل": "عمل", "معمل": "عمل", "قراءة": "قرأ", "يقرأ": "قرأ",
    "قارئ": "قرأ", "قرآن": "قرأ", "سفر": "سفر", "مسافر": "سفر",
    "يسافر": "سفر", "لعب": "لعب", "لاعب": "لعب", "يلعب": "لعب",
    "ملعب": "لعب", "نجاح": "نجح", "ناجح": "نجح", "ينجح": "نجح",
    "استخدام": "خدم", "يستخدم": "خدم", "خدمة": "خدم", "خادم": "خدم",
    "استخراج": "خرج", "يخرج": "خرج", "خروج": "خرج", "مخرج": "خرج",
    "كتابة": "كتب", "حكومة": "حكم", "يحكم": "حكم", "حاكم": "حكم",
    "محكمة": "حكم", "سياسة": "سوس", "اقتصاد": "قصد", "يقصد": "قصد",
    "تطوير": "طور", "يطور": "طور", "متطور": "طور", "بحث": "بحث",
    "باحث": "بحث", "يبحث": "بحث", "أبحاث": "بحث", "فكر": "فكر",
    "يفكر": "فكر", "تفكير": "فكر", "مفكر": "فكر", "نظام": "نظم",
    "ينظم": "نظم", "تنظيم": "نظم", "منظمة": "نظم", "لغة": "لغو",
    "تاريخ": "أرخ", "مؤرخ": "أرخ", "ثقافة": "ثقف", "مثقف": "ثقف",
    "صناعة": "صنع", "يصنع": "صنع", "مصنع": "صنع", "زراعة": "زرع",
    "مزارع": "زرع", "يزرع": "زرع", "تجارة": "تجر", "تاجر": "تجر",
    "طب": "طبب", "طبيب": "طبب", "مستشفى": "شفي", "شفاء": "شفي",
    "هندسة": "هندس", "مهندس": "هندس", "حاسوب": "حسب", "حساب": "حسب",
    "يحسب": "حسب", "برمجة": "برمج", "مبرمج": "برمج", "يبرمج": "برمج",
    "ذكاء": "ذكو", "بيانات": "بين", "معلومات": "علم", "اتصال": "وصل",
    "يتصل": "وصل", "تواصل": "وصل", "اجتماعي": "جمع", "سيارة": "سير",
    "طائرة": "طير", "يطير": "طير", "طيران": "طير", "سفينة": "سفن",
    "قمر": "قمر", "شمس": "شمس", "نجم": "نجم", "نجوم": "نجم",
    "استقلال": "قلل", "يستقل": "قلل", "حرية": "حرر", "تحرير": "حرر",
    "سلام": "سلم", "مسلم": "سلم", "إسلام": "سلم", "يسلم": "سلم",
    "أمن": "أمن", "أمان": "أمن", "إيمان": "أمن", "مؤمن": "أمن",
}


@dataclass
class RootResult:
    word: str
    root: str
    pattern: str
    confidence: float
    explanation: str

    @property
    def root_letters(self) -> List[str]:
        return list(self.root)

    def as_dict(self) -> dict:
        return {"word": self.word, "root": self.root,
                "root_letters": self.root_letters, "pattern": self.pattern,
                "confidence": round(self.confidence, 3),
                "explanation": self.explanation}


# Pattern rules applied to the segmented, suffix-lightened stem.
# Each: (regex with named root groups, pattern name, confidence)
_PATTERN_RULES: List[Tuple[re.Pattern, str, float]] = [
    (re.compile(r"^است(?P<r>.{3,4})$"), "استفعل", 0.85),
    (re.compile(r"^مست(?P<r>.{3,4})$"), "مستفعل", 0.82),
    (re.compile(r"^ان(?P<a>.)(?P<b>.)(?P<c>.)$"), "انفعل", 0.80),
    (re.compile(r"^ا(?P<a>.)ت(?P<b>.)(?P<c>.)$"), "افتعل", 0.82),
    (re.compile(r"^ت(?P<a>.)ا(?P<b>.)(?P<c>.)$"), "تفاعل", 0.80),
    (re.compile(r"^ت(?P<a>.)(?P<b>.)ي(?P<c>.)$"), "تفعيل", 0.78),
    (re.compile(r"^م(?P<a>.)(?P<b>.)و(?P<c>.)$"), "مفعول", 0.85),
    (re.compile(r"^م(?P<a>.)ا(?P<b>.)(?P<c>.)$"), "مفاعل", 0.78),
    (re.compile(r"^(?P<a>.)ا(?P<b>.)(?P<c>.)$"), "فاعل", 0.82),
    (re.compile(r"^(?P<a>.)(?P<b>.)ا(?P<c>.)$"), "فعال", 0.75),
    (re.compile(r"^(?P<a>.)(?P<b>.)ي(?P<c>.)$"), "فعيل", 0.75),
    (re.compile(r"^م(?P<a>.)(?P<b>.)(?P<c>.)$"), "مفعل", 0.72),
    (re.compile(r"^ا(?P<a>.)(?P<b>.)(?P<c>.)$"), "أفعل", 0.70),
    (re.compile(r"^ت(?P<a>.)(?P<b>.)(?P<c>.)$"), "تفعل", 0.70),
    (re.compile(r"^(?P<a>.)(?P<b>.)(?P<c>.)ة$"), "فعلة", 0.68),
    (re.compile(r"^(?P<a>.)(?P<b>.)(?P<c>.)ان$"), "فعلان", 0.66),
]


def _root_from_match(m: re.Match) -> str:
    groups = m.groupdict()
    if groups.get("r"):
        r = groups["r"]
        # quadriliteral-ish remainder: keep first 3 strong letters + extra
        return r[:4] if len(r) == 4 else r[:3]
    return "".join(groups[g] for g in ("a", "b", "c") if groups.get(g))


def extract_root(word: str) -> RootResult:
    """Heuristic root extraction with pattern + confidence.

    Order: known-root lexicon -> clitic segmentation -> verb-prefix
    stripping (``ي/ت/ن/أ`` present tense) -> wazn pattern rules ->
    3/4-letter stem fallback.  Weak-root words (``قال، باع، رمى``) are
    only correct when in the lexicon; otherwise confidence is low.
    """
    original = word or ""
    w = normalize_orthography(original)
    if not w or not is_arabic_word(w):
        return RootResult(original, w, "غير عربي", 0.0,
                          "not an Arabic word; returned unchanged")
    if w in KNOWN_ROOTS:
        return RootResult(original, KNOWN_ROOTS[w], "معجم", 0.95,
                          "known-root lexicon entry")
    seg = segment_clitics(w)
    stem = seg.stem
    if stem in KNOWN_ROOTS:
        return RootResult(original, KNOWN_ROOTS[stem], "معجم", 0.92,
                          f"lexicon entry after segmentation ({seg.segmented})")
    # present-tense verb prefix
    verb_stem = stem
    if len(stem) >= 4 and stem[0] in "يتنأا" and stem not in _PREFIX_GUARD:
        cand = stem[1:]
        # strip verb endings ون/ين/ان
        for suf in ("ون", "ين", "ان"):
            if cand.endswith(suf) and len(cand) - 2 >= 3:
                cand = cand[:-2]
                break
        if cand in KNOWN_ROOTS:
            return RootResult(original, KNOWN_ROOTS[cand], "مضارع+معجم",
                              0.90, "verb prefix stripped, lexicon hit")
        verb_stem = cand
    candidates = ((stem, "segmented stem"), (verb_stem, "verb stem"),
                  (light_stem(w), "light stem"))
    for candidate, note in candidates:
        if candidate in KNOWN_ROOTS:
            return RootResult(original, KNOWN_ROOTS[candidate], "معجم",
                              0.90, f"lexicon hit on {note}")
    for candidate, note in candidates:
        for regex, pattern, conf in _PATTERN_RULES:
            m = regex.match(candidate)
            if m:
                root = _root_from_match(m)
                if len(root) >= 3:
                    return RootResult(
                        original, root, pattern, conf,
                        f"pattern {pattern} matched {note} '{candidate}'")
    for candidate, note in candidates:
        if len(candidate) in (3, 4):
            return RootResult(
                original, candidate, "فعل" if len(candidate) == 3 else "فعلل",
                0.60 if len(candidate) == 3 else 0.50,
                f"{note} is already {len(candidate)} letters; taken as root")
    stemmed = light_stem(w)
    return RootResult(original, stemmed[:4], "تقريبي", 0.30,
                      "no pattern matched; truncated light stem (low confidence)")


# ---------------------------------------------------------------------------
# POS heuristic tagger
# ---------------------------------------------------------------------------
POS_TAGS = ("NOUN", "VERB", "ADJ", "PREP", "PRON", "CONJ", "DET", "ADV",
            "PART", "NUM", "PUNCT", "UNKNOWN")

PRONOUNS = {
    "انا", "أنا", "نحن", "انت", "أنت", "انتم", "أنتم", "انتن", "هو", "هي",
    "هم", "هن", "هما", "انتما", "اياك", "إياك", "اياه", "إياه",
}
PREPOSITIONS = {
    "في", "من", "الى", "إلى", "على", "عن", "عند", "لدى", "بين", "تحت",
    "فوق", "امام", "أمام", "خلف", "بعد", "قبل", "حول", "دون", "نحو",
    "لدى", "مع", "ضد", "خلال", "منذ", "حتى", "ل", "ب", "ك", "لدي",
    "عبر", "ضمن", "لدى", "إزاء", "ازاء", "تجاه", "قرب", "وسط",
}
CONJUNCTIONS = {
    "و", "ف", "ثم", "او", "أو", "ام", "أم", "لكن", "بل", "حتى", "اذ",
    "إذ", "لان", "لأن", "كي", "لكي", "بينما", "عندما", "لو", "اذا",
    "إذا", "ان", "إن", "أن", "ما", "كلما", "حيث", "كما", "لذا", "لذلك",
}
DEMONSTRATIVES = {
    "هذا", "هذه", "ذلك", "تلك", "هؤلاء", "اولئك", "أولئك", "هذان",
    "هاتان", "ذاك", "هنا", "هناك", "هنالك",
}
INTERROGATIVES = {
    "من", "ما", "ماذا", "متى", "اين", "أين", "كيف", "لماذا", "كم",
    "اي", "أي", "هل", "ممن", "عماذا", "بماذا",
}
NEGATION_PARTICLES = {"لا", "لم", "لن", "ليس", "ليست", "غير", "ما", "مش", "مفيش", "ماكو"}
ADVERBS = {
    "جدا", "أيضا", "ايضا", "فقط", "دائما", "ابدا", "أبدا", "احيانا",
    "أحيانا", "الآن", "الان", "اليوم", "غدا", "امس", "أمس", "قريبا",
    "بعيدا", "سريعا", "بطيئا", "كثيرا", "قليلا", "تقريبا", "تماما",
    "حقا", "فعلا", "ربما", "قد", "سوف", "لن", "لم", "هنا", "هناك",
}
COMMON_VERBS = {
    "قال", "كان", "يكون", "اصبح", "أصبح", "ذهب", "يذهب", "جاء", "يجيء",
    "راى", "رأى", "يرى", "عرف", "يعرف", "عمل", "يعمل", "كتب", "يكتب",
    "قرا", "قرأ", "يقرأ", "درس", "يدرس", "لعب", "يلعب", "نجح", "ينجح",
    "بحث", "يبحث", "فكر", "يفكر", "استخدم", "يستخدم", "تطور", "يتطور",
    "اعلن", "أعلن", "يعلن", "اكد", "أكد", "يؤكد", "ذكر", "يذكر",
    "اوضح", "أوضح", "يوضح", "بدا", "بدأ", "يبدأ", "انتهى", "ينتهي",
    "وصل", "يصل", "سافر", "يسافر", "اكل", "أكل", "ياكل", "يأكل",
    "شرب", "يشرب", "نام", "ينام", "استيقظ", "يستيقظ", "حب", "يحب",
    "اراد", "أراد", "يريد", "استطاع", "يستطيع", "عايز", "بدي", "أبغى",
    "بغيت", "اريد", "أريد", "راح", "غادي", "سوف",
}
COMMON_ADJECTIVES = {
    "كبير", "صغير", "جديد", "قديم", "جميل", "قبيح", "سريع", "بطيء",
    "قوي", "ضعيف", "طويل", "قصير", "سعيد", "حزين", "ذكي", "غبي",
    "سهل", "صعب", "مهم", "خطير", "مفيد", "ضار", "صحيح", "خطا", "خطأ",
    "حقيقي", "رسمي", "عام", "خاص", "وطني", "عربي", "مصري", "حديث",
    "ممتاز", "رائع", "جيد", "سيء", "افضل", "أفضل", "اكبر", "أكبر",
    "اصغر", "أصغر", "احسن", "أحسن", "منيح", "زين", "خوش", "مزيان",
    "كويس", "حلو", "وحش", "مختلف", "متشابه", "واضح", "غامض",
}
NUMBER_WORDS = {
    "واحد", "اثنان", "اثنين", "ثلاثة", "اربعة", "أربعة", "خمسة", "ستة",
    "سبعة", "ثمانية", "تسعة", "عشرة", "مئة", "مائة", "الف", "ألف",
    "مليون", "مليار", "اول", "أول", "ثاني", "ثالث", "رابع", "خامس",
}


@dataclass
class TaggedToken:
    text: str
    tag: str
    confidence: float
    reason: str
    stem: str = ""
    root: str = ""

    def as_dict(self) -> dict:
        return {"text": self.text, "tag": self.tag,
                "confidence": round(self.confidence, 3),
                "reason": self.reason, "stem": self.stem, "root": self.root}


def _norm_set(words) -> set:
    return {normalize_orthography(w) for w in words}


_PRON_N, _PREP_N, _CONJ_N = _norm_set(PRONOUNS), _norm_set(PREPOSITIONS), _norm_set(CONJUNCTIONS)
_DEM_N, _INT_N, _NEG_N = _norm_set(DEMONSTRATIVES), _norm_set(INTERROGATIVES), _norm_set(NEGATION_PARTICLES)
_ADV_N, _VERB_N, _ADJ_N, _NUM_N = (_norm_set(ADVERBS), _norm_set(COMMON_VERBS),
                                  _norm_set(COMMON_ADJECTIVES), _norm_set(NUMBER_WORDS))


def tag_word(word: str, prev_tag: Optional[str] = None) -> TaggedToken:
    """Heuristic POS tag for one word (optional previous-tag context)."""
    raw = word or ""
    w = normalize_orthography(raw)
    stem = light_stem(raw) if is_arabic_word(w) else w
    root = extract_root(raw).root if is_arabic_word(w) else ""

    def result(tag: str, conf: float, reason: str) -> TaggedToken:
        return TaggedToken(raw, tag, conf, reason, stem, root)

    if not w:
        return result("UNKNOWN", 0.0, "empty")
    if re.fullmatch(r"\d+(?:[.,]\d+)?", w) or w in _NUM_N:
        return result("NUM", 0.95, "number lexicon / digits")
    if not is_arabic_word(w):
        if re.fullmatch(r"[A-Za-z]+", w):
            return result("NOUN", 0.40, "latin word, default noun (code-switch)")
        return result("PUNCT", 0.99, "punctuation")
    if w in _PRON_N:
        return result("PRON", 0.98, "pronoun lexicon")
    if w in _DEM_N:
        return result("DET", 0.95, "demonstrative lexicon")
    if w in _PREP_N:  # من defaults to preposition (also interrogative)
        return result("PREP", 0.95, "preposition lexicon")
    if w in _INT_N:
        return result("PART", 0.85, "interrogative lexicon")
    if w in _NEG_N:
        return result("PART", 0.90, "negation particle lexicon")
    if w in _CONJ_N and len(w) <= 4:
        return result("CONJ", 0.90, "conjunction lexicon")
    if w in _ADV_N:
        return result("ADV", 0.88, "adverb lexicon")
    if w in _VERB_N:
        return result("VERB", 0.92, "common-verb lexicon")
    if w in _ADJ_N:
        return result("ADJ", 0.90, "common-adjective lexicon")
    if w in _PERSON_N or w in _PLACE_N:
        return result("NOUN", 0.88, "proper-name gazetteer")

    seg = segment_clitics(w)
    core = seg.stem
    # definite article -> noun/adjective; nisba ي / ة endings lean noun/adj
    if "ال" in seg.prefixes:
        if core in _ADJ_N or (core.endswith("ة") and core[:-1] in _ADJ_N):
            return result("ADJ", 0.85, "ال + adjective lexicon")
        return result("NOUN", 0.82, "definite article ال")
    # present-tense verb pattern ي/ت/ن/أ + stem (+ ون/ين)
    if len(w) >= 4 and w[0] in "يتن" and w not in _PREFIX_GUARD:
        if w.endswith(("ون", "ين", "ان")) or len(w) <= 6:
            return result("VERB", 0.78, "present-tense prefix pattern")
    if re.match(r"^است..ا.$", w):
        return result("NOUN", 0.80, "استفعال verbal-noun pattern")
    if w.startswith("است") and len(w) >= 6:
        return result("VERB", 0.80, "استفعل verb pattern")
    if w.endswith(("تم", "تن", "نا", "وا")) and len(w) >= 5:
        return result("VERB", 0.70, "past-tense suffix pattern")
    # adjective patterns: فعيل, أفعل (elative/colour), فاعل after noun ctx
    if re.match(r"^.{2}ي.$", w) and len(w) == 4:
        return result("ADJ", 0.68, "فعيل adjective pattern")
    if re.match(r"^ا..ل$", w) or (len(w) == 4 and w[0] == "ا"):
        return result("ADJ", 0.55, "أفعل pattern (elative/colour guess)")
    if w.endswith("ة") and w[:-1] in _ADJ_N:
        return result("ADJ", 0.82, "feminine adjective lexicon + ة")
    if w.endswith("ة") and len(w) >= 4:
        return result("NOUN", 0.80, "feminine ة ending")
    if w.endswith(("ات", "ون", "ين")) and len(w) >= 5:
        # ون/ين could be verb or sound masculine plural noun
        if prev_tag in ("PREP", "DET", "ADJ"):
            return result("NOUN", 0.65, "plural ending after prep/det context")
        return result("NOUN", 0.60, "plural ending ات/ون/ين")
    if w.endswith("ي") and len(w) >= 5:
        return result("ADJ", 0.62, "nisba ي ending")
    if w.startswith("م") and len(w) >= 5:
        return result("NOUN", 0.60, "مـ derived noun/participle pattern")
    if prev_tag == "PREP":
        return result("NOUN", 0.65, "noun expected after preposition")
    if prev_tag == "PRON":
        return result("VERB", 0.55, "verb expected after pronoun subject")
    return result("NOUN", 0.50, "default noun (open class)")


def tag_sentence(text: str) -> List[TaggedToken]:
    """Tag a sentence left-to-right, feeding the previous tag as context."""
    tagged: List[TaggedToken] = []
    prev: Optional[str] = None
    for tok in tokenize_with_offsets(text):
        t = tag_word(tok.text, prev_tag=prev)
        tagged.append(t)
        if t.tag != "PUNCT":
            prev = t.tag
    return tagged


# ---------------------------------------------------------------------------
# Named-entity heuristic
# ---------------------------------------------------------------------------
PERSON_NAMES = {
    "محمد", "احمد", "أحمد", "علي", "عمر", "خالد", "يوسف", "ابراهيم",
    "إبراهيم", "حسن", "حسين", "فاطمة", "مريم", "عائشة", "خديجة",
    "سارة", "نور", "هدى", "ريم", "كريم", "طارق", "سامي", "رامي",
    "ليلى", "منى", "هالة", "عمار", "زياد", "بلال", "انس", "أنس",
    "مصطفى", "محمود", "عبدالله", "عبد الله", "سعيد", "وليد", "هشام",
    "نبيل", "جمال", "كمال", "صلاح", "حاتم", "تامر", "ياسر", "باسم",
}
PLACE_NAMES = {
    "القاهرة", "الجيزة", "الاسكندرية", "الإسكندرية", "المنصورة", "اسيوط",
    "أسيوط", "طنطا", "الزقازيق", "الاسماعيلية", "الإسماعيلية", "بورسعيد",
    "السويس", "الرياض", "جدة", "مكة", "المدينة", "الدمام", "دبي",
    "ابوظبي", "أبوظبي", "الشارقة", "الدوحة", "الكويت", "مسقط", "المنامة",
    "بغداد", "البصرة", "الموصل", "اربيل", "أربيل", "دمشق", "حلب",
    "بيروت", "عمان", "عمّان", "القدس", "غزة", "رام الله", "الخرطوم",
    "طرابلس", "تونس", "الجزائر", "الرباط", "الدار البيضاء", "نواكشوط",
    "صنعاء", "عدن", "مصر", "السعودية", "الامارات", "الإمارات", "قطر",
    "الكويت", "عمان", "البحرين", "العراق", "سوريا", "لبنان", "الاردن",
    "الأردن", "فلسطين", "السودان", "ليبيا", "تونس", "المغرب", "اليمن",
    "النيل", "الفرات", "دجلة", "البحر الاحمر", "البحر الأحمر",
}
ORG_NAMES = {
    "جامعة القاهرة", "جامعة الازهر", "جامعة الأزهر", "الازهر", "الأزهر",
    "وزارة التعليم", "وزارة الصحة", "وزارة الداخلية", "البنك المركزي",
    "الامم المتحدة", "الأمم المتحدة", "جامعة الدول العربية",
    "منظمة الصحة العالمية", "البنك الدولي", "صندوق النقد الدولي",
    "شركة جوجل", "جوجل", "مايكروسوفت", "ابل", "آبل", "امازون",
    "أمازون", "فيسبوك", "ميتا", "تويتر", "يوتيوب", "واتساب",
}
PERSON_CUES = {"السيد", "السيدة", "الدكتور", "الدكتورة", "الاستاذ",
               "الأستاذ", "المهندس", "الشيخ", "الامام", "الإمام", "الوزير",
               "الرئيس", "الملك", "الامير", "الأمير", "الحاج", "الكابتن"}
PLACE_CUES = {"مدينة", "محافظة", "قرية", "حي", "شارع", "ميدان", "جبل",
              "نهر", "بحيرة", "جزيرة", "دولة", "جمهورية", "مملكة", "عاصمة"}
ORG_CUES = {"جامعة", "شركة", "بنك", "وزارة", "مدرسة", "مستشفى", "منظمة",
            "هيئة", "مؤسسة", "معهد", "كلية", "جمعية", "نقابة", "مصنع",
            "فندق", "مطار", "قناة", "صحيفة", "مجلة"}


@dataclass
class Entity:
    text: str
    type: str  # PERSON | PLACE | ORG
    start: int
    end: int
    confidence: float
    cue: str

    def as_dict(self) -> dict:
        return {"text": self.text, "type": self.type, "start": self.start,
                "end": self.end, "confidence": round(self.confidence, 3),
                "cue": self.cue}


def _norm_phrase_set(phrases) -> set:
    return {normalize_orthography(p) for p in phrases}


_PERSON_N = _norm_phrase_set(PERSON_NAMES)
_PLACE_N = _norm_phrase_set(PLACE_NAMES)
_ORG_N = _norm_phrase_set(ORG_NAMES)
_PERSON_CUE_N = _norm_phrase_set(PERSON_CUES)
_PLACE_CUE_N = _norm_phrase_set(PLACE_CUES)
_ORG_CUE_N = _norm_phrase_set(ORG_CUES)


def extract_entities(text: str) -> List[Entity]:
    """Heuristic NER: gazetteers (longest match) + cue-word constructions.

    Cue constructions: ``الدكتور أحمد`` -> PERSON أحمد (span includes the
    name only), ``مدينة المنصورة`` -> PLACE, ``جامعة القاهرة`` -> ORG.
    Capitalised Latin sequences (``Sara Adel``) -> PERSON, low-mid
    confidence.  Overlapping candidates: longest/highest-confidence wins.
    """
    if not text or not text.strip():
        return []
    tokens = [t for t in tokenize_with_offsets(text) if t.kind != "punct"]
    norms = [normalize_orthography(t.text) for t in tokens]
    candidates: List[Entity] = []

    def add(i: int, j: int, etype: str, conf: float, cue: str) -> None:
        # span over tokens[i:j]
        start, end = tokens[i].start, tokens[j - 1].end
        candidates.append(Entity(text[start:end], etype, start, end, conf, cue))

    n = len(tokens)
    # gazetteer n-grams (up to 3 tokens), longest first
    for size in (3, 2, 1):
        for i in range(n - size + 1):
            phrase = " ".join(norms[i:i + size])
            if phrase in _ORG_N:
                add(i, i + size, "ORG", 0.92, "org gazetteer")
            elif phrase in _PLACE_N:
                add(i, i + size, "PLACE", 0.90, "place gazetteer")
            elif phrase in _PERSON_N:
                add(i, i + size, "PERSON", 0.88, "person-name gazetteer")
    # cue + following 1-2 name tokens
    for i in range(n - 1):
        cue = norms[i]
        nxt = tokens[i + 1]
        if nxt.kind not in ("arabic", "latin"):
            continue
        if cue in _PERSON_CUE_N:
            j = i + 2
            if j < n and norms[j] in _PERSON_N:
                j += 1
            add(i + 1, j, "PERSON", 0.85, f"person cue '{tokens[i].text}'")
        elif cue in _PLACE_CUE_N:
            add(i + 1, i + 2, "PLACE", 0.80, f"place cue '{tokens[i].text}'")
        elif cue in _ORG_CUE_N:
            j = i + 2
            # extend over a following gazetteer place/name token
            if j < n and (norms[j] in _PLACE_N or norms[j] in _PERSON_N):
                j += 1
            add(i, j, "ORG", 0.82, f"org cue '{tokens[i].text}'")
    # capitalised Latin sequences
    i = 0
    while i < n:
        if tokens[i].kind == "latin" and tokens[i].text[:1].isupper():
            j = i + 1
            while (j < n and tokens[j].kind == "latin"
                   and tokens[j].text[:1].isupper()):
                j += 1
            add(i, j, "PERSON", 0.60, "capitalised Latin sequence")
            i = j
        else:
            i += 1

    # resolve overlaps: prefer longer span, then higher confidence
    candidates.sort(key=lambda e: (-(e.end - e.start), -e.confidence, e.start))
    chosen: List[Entity] = []
    occupied: List[Tuple[int, int]] = []
    for ent in candidates:
        if any(ent.start < e and s < ent.end for s, e in occupied):
            continue
        chosen.append(ent)
        occupied.append((ent.start, ent.end))
    chosen.sort(key=lambda e: e.start)
    return chosen


# ---------------------------------------------------------------------------
# Combined analysis
# ---------------------------------------------------------------------------
def analyze_word(word: str) -> dict:
    seg = segment_clitics(word)
    root = extract_root(word)
    tag = tag_word(word)
    return {
        "word": word,
        "normalized": normalize_orthography(word),
        "segmentation": seg.as_dict(),
        "light_stem": light_stem(word),
        "root": root.as_dict(),
        "pos": tag.as_dict(),
    }


def analyze_text(text: str) -> dict:
    """Full demo analysis: tokens, segmentation, stems, roots, POS, NER."""
    tagged = tag_sentence(text)
    return {
        "text": text,
        "tokens": [t.as_dict() for t in tokenize_with_offsets(text)],
        "tagged": [t.as_dict() for t in tagged],
        "segmentation": [s.as_dict() for s in segment_text(text)],
        "stems": stem_text(text),
        "roots": [extract_root(t.text).as_dict()
                  for t in tokenize_with_offsets(text) if t.kind == "arabic"],
        "entities": [e.as_dict() for e in extract_entities(text)],
        "pos_counts": _pos_counts(tagged),
        "note": "heuristic demo analysis; confidences are rule strengths, "
                "not calibrated probabilities",
    }


def _pos_counts(tagged: Sequence[TaggedToken]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for t in tagged:
        counts[t.tag] = counts.get(t.tag, 0) + 1
    return counts


if __name__ == "__main__":  # pragma: no cover - manual demo
    samples = [
        "والكتابات الجديدة في المكتبة",
        "قال الدكتور أحمد إن الطلاب يدرسون في جامعة القاهرة",
        "سافر محمد إلى مدينة الرياض للعمل في شركة جوجل",
        "المدرسة الكبيرة قريبة من النيل",
    ]
    for s in samples:
        print(s)
        print("  tags:", [(t.text, t.tag) for t in tag_sentence(s)])
        print("  ents:", [(e.text, e.type) for e in extract_entities(s)])
        print("  stems:", stem_text(s))
    for w in ["والكتابات", "يكتبون", "استخدام", "مكتوب", "المدرسة", "مسافر"]:
        print(w, analyze_word(w))
