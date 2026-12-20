"""Arabic text normalization for research pipelines (pure stdlib).

Honest scope
------------
This module implements the well-understood, rule-based normalization steps
used before indexing, tokenization, deduplication and corpus statistics for
Arabic text.  It is *not* a morphological analyzer, a diacritizer, or a
spelling corrector: every transformation here is a character-level rewrite
that is either lossless (removing tatweel / bidi controls) or explicitly
lossy and opt-in through :class:`NormalizeConfig` (folding ة to ه, ى to ي,
hamza carriers to their base letters, Eastern Arabic numerals to Western
digits, ...).

Why folding exists at all: Arabic writers routinely vary alef forms
(أ / إ / آ / ا), final ya (ى / ي) and ta marbuta (ة / ه), and most text is
written without diacritics.  For *search, deduplication and counting* those
variants should usually compare equal; for *display or linguistic study*
they must not be destroyed.  Hence two presets:

``LIGHT_CONFIG``
    Removes diacritics, tatweel and bidi controls, unifies alef forms and
    folds Eastern numerals.  Keeps ة/ه, ى/ي and hamza carriers distinct.
``SEARCH_CONFIG`` (the default for :func:`normalize`)
    Everything in the light preset plus ة→ه, ى→ي, hamza folding and
    Persian/Urdu letter folding.  This is the form used for canonical
    comparison in :mod:`arabic_ai.corpus`.

All public functions accept ``str`` only and raise ``TypeError`` otherwise;
silently stringifying arbitrary objects hides bugs in a research pipeline.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Literal

__all__ = [
    "TATWEEL",
    "DIACRITICS",
    "ALEF_VARIANTS",
    "EASTERN_DIGITS",
    "WESTERN_DIGITS",
    "NormalizeConfig",
    "LIGHT_CONFIG",
    "SEARCH_CONFIG",
    "normalize",
    "normalize_arabic",
    "light_normalize",
    "search_normalize",
    "canonical_form",
    "remove_diacritics",
    "strip_tatweel",
    "strip_bidi_controls",
    "fold_alef_forms",
    "fold_ya_forms",
    "fold_ta_marbuta",
    "fold_hamza_forms",
    "fold_persian_letters",
    "convert_eastern_numerals",
    "to_eastern_numerals",
    "normalize_punctuation",
    "remove_punctuation",
    "normalize_whitespace",
    "is_arabic_char",
    "contains_arabic",
    "arabic_ratio",
    "count_diacritics",
    "has_diacritics",
    "script_counts",
]

# ---------------------------------------------------------------------------
# Character inventories
# ---------------------------------------------------------------------------

TATWEEL = "\u0640"  # ـ kashida, purely presentational elongation

# Arabic vowel marks / tanwin / shadda / sukun (U+064B..U+065F), superscript
# alef (U+0670), and the Quranic annotation marks (U+06D6..U+06ED).  These
# are combining marks; removing them yields the usual undiacritized spelling.
DIACRITICS: frozenset[str] = frozenset(
    chr(cp)
    for cp in (
        list(range(0x064B, 0x0660))  # ً ٌ ٍ َ ُ ِ ّ ْ ٓ ٔ ٕ ٖ ٗ ٘ ٙ ٚ ٛ ٜ ٝ ٞ ٟ
        + [0x0670]  # ٰ superscript alef
        + list(range(0x06D6, 0x06DD))  # Quranic marks
        + list(range(0x06DF, 0x06E5))
        + list(range(0x06E7, 0x06E9))
        + list(range(0x06EA, 0x06EE))
    )
)

_DIACRITICS_RE = re.compile("[" + re.escape("".join(sorted(DIACRITICS))) + "]")

# Zero-width / bidi formatting characters that sneak in from copy-paste and
# break token equality without carrying any linguistic content.
_BIDI_CONTROLS_RE = re.compile(
    "[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]"
)

# Alef variants -> bare alef.  Includes alef wasla (ٱ) used in Quranic text.
ALEF_VARIANTS: dict[str, str] = {
    "\u0622": "\u0627",  # آ alef madda
    "\u0623": "\u0627",  # أ alef hamza above
    "\u0625": "\u0627",  # إ alef hamza below
    "\u0671": "\u0627",  # ٱ alef wasla
    "\u0672": "\u0627",  # ٲ
    "\u0673": "\u0627",  # ٳ
    "\u0675": "\u0627",  # ٵ
}
_ALEF_TABLE = str.maketrans(ALEF_VARIANTS)

# Hamza carriers -> base letter (lossy).  Standalone hamza (ء) is handled
# separately by hamza_mode because deleting it changes syllable structure.
_HAMZA_CARRIER_TABLE = str.maketrans(
    {
        "\u0624": "\u0648",  # ؤ -> و
        "\u0626": "\u064a",  # ئ -> ي
        "\u0676": "\u0648",  # ٶ
        "\u0677": "\u0648",  # ٷ
        "\u0678": "\u064a",  # ٸ
    }
)
_HAMZA = "\u0621"  # ء

# Persian / Urdu letters that appear in mixed corpora -> Arabic equivalents.
# Only letters with an unambiguous Arabic counterpart are folded; گ چ پ ژ
# have no Arabic equivalent and are left untouched.
_PERSIAN_TABLE = str.maketrans(
    {
        "\u06cc": "\u064a",  # ی Farsi yeh -> ي
        "\u06a9": "\u0643",  # ک keheh -> ك
        "\u06be": "\u0647",  # ھ heh doachashmee -> ه
        "\u06c1": "\u0647",  # ہ heh goal -> ه
        "\u06d2": "\u064a",  # ے yeh barree -> ي
    }
)

EASTERN_DIGITS = "٠١٢٣٤٥٦٧٨٩"  # U+0660..U+0669 Arabic-Indic
_EXTENDED_EASTERN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"  # U+06F0..U+06F9 (Persian/Urdu)
WESTERN_DIGITS = "0123456789"

_TO_WESTERN_TABLE = str.maketrans(
    EASTERN_DIGITS + _EXTENDED_EASTERN_DIGITS, WESTERN_DIGITS * 2
)
_TO_EASTERN_TABLE = str.maketrans(WESTERN_DIGITS, EASTERN_DIGITS)

# Arabic punctuation -> ASCII equivalents (for pipelines that split on ASCII).
_PUNCT_TABLE = str.maketrans(
    {
        "؟": "?",  # Arabic question mark
        "،": ",",  # Arabic comma
        "؛": ";",  # Arabic semicolon
        "٪": "%",  # Arabic percent
        "٫": ".",  # Arabic decimal separator
        "٬": ",",  # Arabic thousands separator
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "…": "...",
        "–": "-",
        "—": "-",
    }
)

_ARABIC_RANGES = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)


def _require_str(text: object, name: str = "text") -> str:
    if not isinstance(text, str):
        raise TypeError(f"{name} must be str, got {type(text).__name__}")
    return text


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HamzaMode = Literal["keep", "fold", "remove"]


@dataclass(frozen=True)
class NormalizeConfig:
    """Switches for :func:`normalize`.  Frozen so presets can be shared.

    Attributes mirror the pipeline order in :func:`normalize`.  Defaults
    describe the search/canonical form; use :data:`LIGHT_CONFIG` when the
    ة/ه and ى/ي distinctions must survive.
    """

    unicode_form: str = "NFC"  # NFC | NFKC | "" (skip). NFKC expands ﷲ etc.
    strip_bidi_controls: bool = True
    remove_diacritics: bool = True
    remove_tatweel: bool = True
    fold_alef: bool = True
    fold_alef_maksura: bool = True  # ى -> ي
    fold_ta_marbuta: bool = True  # ة -> ه
    hamza_mode: HamzaMode = "fold"  # keep | fold carriers | remove ء too
    fold_persian_letters: bool = True
    fold_eastern_numerals: bool = True  # ٠١٢٣ -> 0123
    normalize_punctuation: bool = False  # ؟ -> ? etc. (off: ؟ is informative)
    remove_punctuation: bool = False
    lowercase_latin: bool = True
    collapse_whitespace: bool = True
    strip: bool = True

    def __post_init__(self) -> None:
        if self.unicode_form not in ("NFC", "NFKC", "NFD", "NFKD", ""):
            raise ValueError(f"unknown unicode_form: {self.unicode_form!r}")
        if self.hamza_mode not in ("keep", "fold", "remove"):
            raise ValueError(f"unknown hamza_mode: {self.hamza_mode!r}")

    def with_overrides(self, **overrides: object) -> "NormalizeConfig":
        """Return a copy with ``overrides`` applied (unknown keys raise)."""
        return replace(self, **overrides)  # type: ignore[arg-type]


SEARCH_CONFIG = NormalizeConfig()

LIGHT_CONFIG = NormalizeConfig(
    fold_alef_maksura=False,
    fold_ta_marbuta=False,
    hamza_mode="keep",
    fold_persian_letters=False,
)


# ---------------------------------------------------------------------------
# Individual steps (each usable on its own)
# ---------------------------------------------------------------------------


def remove_diacritics(text: str) -> str:
    """Remove Arabic vowel marks (tashkeel) and Quranic annotation marks.

    >>> remove_diacritics("السَّلَامُ عَلَيْكُمْ")
    'السلام عليكم'
    """
    return _DIACRITICS_RE.sub("", _require_str(text))


def strip_tatweel(text: str) -> str:
    """Remove tatweel/kashida elongation (ـ), e.g. ``كتـــاب`` -> ``كتاب``."""
    return _require_str(text).replace(TATWEEL, "")


def strip_bidi_controls(text: str) -> str:
    """Remove zero-width and bidi formatting characters (copy-paste junk)."""
    return _BIDI_CONTROLS_RE.sub("", _require_str(text))


def fold_alef_forms(text: str) -> str:
    """Unify أ إ آ ٱ (and rarer forms) to bare alef ا."""
    return _require_str(text).translate(_ALEF_TABLE)


def fold_ya_forms(text: str) -> str:
    """Fold alef maksura ى to ya ي (``موسى`` -> ``موسي``; lossy)."""
    return _require_str(text).replace("\u0649", "\u064a")


def fold_ta_marbuta(text: str) -> str:
    """Fold ta marbuta ة to ha ه (``مدرسة`` -> ``مدرسه``; lossy)."""
    return _require_str(text).replace("\u0629", "\u0647")


def fold_hamza_forms(text: str, mode: HamzaMode = "fold") -> str:
    """Handle hamza carriers according to ``mode``.

    ``keep``   leave everything untouched;
    ``fold``   ؤ->و, ئ->ي (standalone ء kept);
    ``remove`` fold carriers and delete standalone ء as well.
    """
    text = _require_str(text)
    if mode == "keep":
        return text
    if mode not in ("fold", "remove"):
        raise ValueError(f"unknown hamza mode: {mode!r}")
    text = text.translate(_HAMZA_CARRIER_TABLE)
    if mode == "remove":
        text = text.replace(_HAMZA, "")
    return text


def fold_persian_letters(text: str) -> str:
    """Fold Persian/Urdu ی ک ھ ہ ے to their Arabic equivalents."""
    return _require_str(text).translate(_PERSIAN_TABLE)


def convert_eastern_numerals(text: str, to: str = "western") -> str:
    """Convert digits between Eastern Arabic (٠١٢٣) and Western (0123).

    ``to`` is ``"western"`` (also folds Persian ۰۱۲۳) or ``"eastern"``.
    """
    text = _require_str(text)
    if to == "western":
        return text.translate(_TO_WESTERN_TABLE)
    if to == "eastern":
        return text.translate(_TO_EASTERN_TABLE)
    raise ValueError(f"to must be 'western' or 'eastern', got {to!r}")


def to_eastern_numerals(text: str) -> str:
    """Convert Western digits to Eastern Arabic digits (2026 -> ٢٠٢٦)."""
    return convert_eastern_numerals(text, to="eastern")


def normalize_punctuation(text: str) -> str:
    """Map Arabic punctuation to ASCII equivalents (؟->?, ،->,, ؛->;)."""
    return _require_str(text).translate(_PUNCT_TABLE)


def remove_punctuation(text: str) -> str:
    """Replace every Unicode punctuation character with a space.

    A space (not deletion) is used so ``كتاب،قلم`` does not fuse into one
    token.  Callers usually collapse whitespace afterwards.
    """
    text = _require_str(text)
    return "".join(
        " " if unicodedata.category(ch).startswith("P") else ch for ch in text
    )


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs (incl. NBSP) to single spaces; strip."""
    return re.sub(r"\s+", " ", _require_str(text).replace("\u00a0", " ")).strip()


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def normalize(
    text: str,
    config: NormalizeConfig | None = None,
    **overrides: object,
) -> str:
    """Normalize ``text`` with ``config`` (default :data:`SEARCH_CONFIG`).

    Keyword overrides patch individual config fields, e.g.
    ``normalize(text, fold_ta_marbuta=False)``.

    >>> normalize("السَّلَامُ عَلَيْكُمْ يا مُوسَى!")
    'السلام عليكم يا موسي!'
    >>> normalize("المدرسةُ كبيرةٌ", LIGHT_CONFIG)
    'المدرسة كبيرة'
    """
    text = _require_str(text)
    cfg = config if config is not None else SEARCH_CONFIG
    if overrides:
        cfg = cfg.with_overrides(**overrides)

    if cfg.unicode_form:
        text = unicodedata.normalize(cfg.unicode_form, text)  # type: ignore[arg-type]
    if cfg.strip_bidi_controls:
        text = strip_bidi_controls(text)
    if cfg.remove_diacritics:
        text = remove_diacritics(text)
    if cfg.remove_tatweel:
        text = strip_tatweel(text)
    if cfg.fold_persian_letters:
        text = fold_persian_letters(text)
    if cfg.fold_alef:
        text = fold_alef_forms(text)
    if cfg.fold_alef_maksura:
        text = fold_ya_forms(text)
    if cfg.fold_ta_marbuta:
        text = fold_ta_marbuta(text)
    if cfg.hamza_mode != "keep":
        text = fold_hamza_forms(text, cfg.hamza_mode)
    if cfg.fold_eastern_numerals:
        text = convert_eastern_numerals(text, to="western")
    if cfg.normalize_punctuation:
        text = normalize_punctuation(text)
    if cfg.remove_punctuation:
        text = remove_punctuation(text)
    if cfg.lowercase_latin:
        text = text.lower()
    if cfg.collapse_whitespace:
        text = re.sub(r"\s+", " ", text.replace("\u00a0", " "))
    if cfg.strip:
        text = text.strip()
    return text


def normalize_arabic(
    text: str,
    *,
    fold_teh: bool = True,
    fold_yeh: bool = True,
    **overrides: object,
) -> str:
    """Compatibility wrapper using the ``fold_teh``/``fold_yeh`` spellings.

    Sibling modules in this platform historically call
    ``normalize_arabic(text, fold_teh=..., fold_yeh=...)``; this keeps that
    calling convention working against the canonical pipeline.
    """
    overrides.setdefault("fold_ta_marbuta", fold_teh)
    overrides.setdefault("fold_alef_maksura", fold_yeh)
    return normalize(text, **overrides)


def light_normalize(text: str) -> str:
    """Light normalization: keep ة/ه, ى/ي and hamza carriers distinct."""
    return normalize(text, LIGHT_CONFIG)


def search_normalize(text: str) -> str:
    """Aggressive search/index normalization (the default pipeline)."""
    return normalize(text, SEARCH_CONFIG)


def canonical_form(text: str) -> str:
    """Canonical form for equality/dedup: search-normalized, no punctuation.

    Two documents that differ only in diacritics, tatweel, alef/ya/ta
    spellings, digit script, punctuation or spacing have the same
    canonical form.
    """
    return normalize(
        text,
        SEARCH_CONFIG.with_overrides(remove_punctuation=True),
    )


# ---------------------------------------------------------------------------
# Script diagnostics
# ---------------------------------------------------------------------------


def is_arabic_char(ch: str) -> bool:
    """True if the single character ``ch`` lies in an Arabic Unicode block."""
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError("is_arabic_char expects a single character")
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _ARABIC_RANGES)


def contains_arabic(text: str) -> bool:
    """True if ``text`` contains at least one Arabic-block character."""
    return any(is_arabic_char(ch) for ch in _require_str(text))


def arabic_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Arabic (0.0..1.0).

    Returns 0.0 for text with no letters.  Used by corpus quality filters
    to reject boilerplate / wrong-language documents.
    """
    letters = [ch for ch in _require_str(text) if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if is_arabic_char(ch)) / len(letters)


def count_diacritics(text: str) -> int:
    """Number of diacritic marks in ``text``."""
    return len(_DIACRITICS_RE.findall(_require_str(text)))


def has_diacritics(text: str) -> bool:
    """True if ``text`` carries any Arabic diacritic marks."""
    return count_diacritics(text) > 0


def script_counts(text: str) -> dict[str, int]:
    """Count characters by coarse script: arabic/latin/digit/other/space."""
    counts = {"arabic": 0, "latin": 0, "digit": 0, "space": 0, "other": 0}
    for ch in _require_str(text):
        if ch.isspace():
            counts["space"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        elif is_arabic_char(ch):
            counts["arabic"] += 1
        elif ch.isalpha() and ord(ch) < 0x0250:
            counts["latin"] += 1
        else:
            counts["other"] += 1
    return counts
