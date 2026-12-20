"""Arabic-aware text chunking for the Arabic AI research platform.

Pure Python standard library only.

This module is deliberately self-contained: it owns Arabic normalisation,
tokenisation, light stemming and every chunking strategy used by
:mod:`arabic_ai.rag`.  Keeping the text primitives here (rather than in the
RAG module) means other builders can reuse exactly the same normalisation
for retrieval, classification or evaluation, so a token produced at index
time is always identical to the token produced at query time.

Strategies
----------
``fixed``
    Fixed-size windows over words (or characters) with a word overlap.
``sentence``
    Groups of whole sentences, optionally overlapping by whole sentences.
``paragraph``
    Whole paragraphs, splitting only paragraphs that exceed a word cap.
``semantic``
    Sentence groups cut where the TF cosine similarity between neighbouring
    sentences drops below a threshold (a topic-shift detector).  This is a
    lexical approximation of embedding-based semantic chunking that needs
    no model download.
``recursive``
    Paragraph -> sentence -> fixed fall-back, in that order.

Every strategy returns :class:`Chunk` objects carrying character offsets
into the *original* document text whenever the strategy can compute them,
plus provenance metadata (document id, title, topic, strategy, index).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "ARABIC_STOPWORDS",
    "Chunk",
    "apply_overlap",
    "chunk_document",
    "chunk_documents",
    "chunk_stats",
    "deduplicate_chunks",
    "fixed_size_chunking",
    "light_stem",
    "merge_small_chunks",
    "normalize_arabic",
    "paragraph_chunking",
    "recursive_chunking",
    "remove_stopwords",
    "semantic_chunking",
    "sentence_chunking",
    "sentence_similarities",
    "split_paragraphs",
    "split_sentences",
    "tokenize",
    "word_count",
]

# --------------------------------------------------------------------------
# Arabic normalisation / tokenisation
# --------------------------------------------------------------------------

# Harakat, tanwin, shadda, superscript alef and friends.
_DIACRITICS = re.compile(
    "[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4"
    "\u06e7\u06e8\u06ea-\u06ed]"
)
_TATWEEL = "\u0640"
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_LETTER_MAP = str.maketrans(
    {
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
        "ۀ": "ه",
        "ﷲ": "الله",
    }
)
_TOKEN_RE = re.compile(r"[0-9]+|[a-zA-Z]+|[\u0621-\u064a\u066e-\u06d3]+")
_WHITESPACE_RE = re.compile(r"\s+")

#: Function words that carry no topical signal for retrieval.  They are
#: removed from index/query vectors but never from displayed text.
ARABIC_STOPWORDS: frozenset[str] = frozenset(
    """
    في من الى علي عن ان أن إن ما لا لم لن هو هي كان كانت يكون تكون هذا هذه
    ذلك تلك الذي التي الذين ال ما ماذا متي متى اين أين كيف لماذا هل كم اي أي
    مع عند لدى لدي بين بعد قبل تحت فوق دون غير كل ايضا أيضا قد لقد ثم او أو
    و ف ب ل ك س سوف لن لم لا ما من الى علي عن ان أن إن كما كي لكي حتى اذا إذا
    لو لولا اما أما بل لكن لاكن انما إنما ذو ذات نفس عين لدى لديه لديها منه
    منها فيه فيها به بها له لها عليه عليها اليه إليه اليها إليها عنه عنها
    نحن انت أنت انا أنا هم هن انتم أنتم هي هو يكن تكن اكن أكن لي لك لنا لهم
    اريد أريد عايز عاوز بدي ابغى أبغى ممكن من فضلك لو سمحت يعني
    مم باي وما وكم وكيف ومتى واين ولماذا ومن ما هي هو اعرف أخبرني اخبرني
    """.split()
)
# Store stopwords in normalised form so lookups never miss on ة/ى/إ variants.
ARABIC_STOPWORDS = frozenset(
    _DIACRITICS.sub("", w).translate(_LETTER_MAP) for w in ARABIC_STOPWORDS
)

# Single ب/ل are NOT stripped: برنامج/بغداد/لغة would lose a root letter.
_PREFIXES = ("وال", "بال", "كال", "فال", "ال", "لل", "و", "ف")
_SUFFIXES = ("اتهما", "اتهم", "اتها", "اته", "اتي", "اتك", "ات", "ون", "ين",
             "ان", "هما", "هم", "ها", "ه", "ي", "ك", "نا", "ني")


def normalize_arabic(text: str, *, keep_punctuation: bool = True) -> str:
    """Normalise Arabic text for matching (never for display).

    Steps: NFC, strip diacritics and tatweel, unify alef/ya/ta-marbuta/
    hamza carriers, convert Arabic-Indic digits to ASCII digits, lower-case
    Latin, collapse whitespace.  Punctuation is kept by default because
    sentence splitting needs it; pass ``keep_punctuation=False`` to replace
    every non-word character with a space.
    """
    if not text:
        return ""
    out = unicodedata.normalize("NFC", str(text))
    out = _DIACRITICS.sub("", out)
    out = out.replace(_TATWEEL, "")
    out = out.translate(_LETTER_MAP).translate(_ARABIC_INDIC)
    out = out.lower()
    if not keep_punctuation:
        out = re.sub(r"[^\w\s]", " ", out, flags=re.UNICODE)
    return _WHITESPACE_RE.sub(" ", out).strip()


@lru_cache(maxsize=16384)
def light_stem(token: str) -> str:
    """Very light Arabic stemmer: strip clitic prefixes / inflection suffixes.

    Intentionally conservative -- a stem is only produced when at least
    three characters remain, so short roots (``يد``, ``باب``) survive.
    Numbers and Latin tokens pass through untouched.
    """
    if len(token) <= 3 or token.isdigit() or token.isascii():
        return token
    stem = token
    for prefix in _PREFIXES:
        if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
            stem = stem[len(prefix):]
            break
    for suffix in _SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            stem = stem[: -len(suffix)]
            break
    return stem


def tokenize(
    text: str,
    *,
    stem: bool = True,
    remove_stopwords_flag: bool = False,
) -> list[str]:
    """Normalise *text* and return its tokens (Arabic, Latin, digits)."""
    return list(_tokenize_cached(str(text), stem, remove_stopwords_flag))


@lru_cache(maxsize=8192)
def _tokenize_cached(
    text: str, stem: bool, remove_stopwords_flag: bool
) -> tuple[str, ...]:
    # Chunk/sentence tokenisation repeats constantly during answering and
    # faithfulness checking; caching keeps per-question latency low.
    tokens = _TOKEN_RE.findall(normalize_arabic(text))
    if remove_stopwords_flag:
        # Filter on the surface form first: stemming التي -> الت would
        # otherwise let a stopword escape the list.
        tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]
    if stem:
        tokens = [light_stem(t) for t in tokens]
    if remove_stopwords_flag:
        # Second pass catches clitic forms: وكم -> كم, فما -> ما.
        tokens = [t for t in tokens if t not in ARABIC_STOPWORDS]
    return tuple(tokens)


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    """Drop Arabic stopwords from an already-tokenised sequence."""
    return [t for t in tokens if t not in ARABIC_STOPWORDS]


def word_count(text: str) -> int:
    """Whitespace word count (the unit chunk-size caps are expressed in)."""
    return len(str(text).split())


# --------------------------------------------------------------------------
# Sentence / paragraph splitting
# --------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!؟?؛…])\s+|\n{2,}")
_ABBREVIATIONS = ("د.", "أ.", "م.", "هـ.", "ص.", "ج.", "ق.م", "م.م")


def split_sentences(text: str) -> list[str]:
    """Split Arabic/Latin text into sentences on . ! ؟ ? ؛ and blank lines.

    Decimal numbers (``3.5``) and a small set of common abbreviations
    (``د.`` for doctor) do not create false boundaries.
    """
    if not text or not str(text).strip():
        return []
    protected = str(text)
    placeholders: dict[str, str] = {}
    # Protect decimals: 3.5 -> 3<PH>5
    def _protect_decimal(m: re.Match[str]) -> str:
        key = f"\ue000{len(placeholders)}\ue001"
        placeholders[key] = m.group(0)
        return key

    protected = re.sub(r"\d+\.\d+", _protect_decimal, protected)
    for abbr in _ABBREVIATIONS:
        if abbr in protected:
            key = f"\ue000{len(placeholders)}\ue001"
            placeholders[key] = abbr
            protected = protected.replace(abbr, key)
    parts = _SENTENCE_END.split(protected)
    sentences: list[str] = []
    for part in parts:
        if part is None:
            continue
        sentence = part.strip()
        for key, value in placeholders.items():
            sentence = sentence.replace(key, value)
        # A trailing fragment without terminal punctuation is still a
        # sentence; internal newlines become spaces for display stability.
        sentence = _WHITESPACE_RE.sub(" ", sentence).strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines; single newlines stay inside the paragraph."""
    if not text or not str(text).strip():
        return []
    return [p.strip() for p in re.split(r"\n\s*\n", str(text)) if p.strip()]


# --------------------------------------------------------------------------
# Chunk record
# --------------------------------------------------------------------------


@dataclass
class Chunk:
    """One retrievable unit of a document."""

    text: str
    doc_id: str = ""
    index: int = 0
    strategy: str = "sentence"
    start: int = -1
    end: int = -1
    title: str = ""
    topic: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self) -> None:
        self.text = str(self.text).strip()
        if not self.chunk_id:
            digest = hashlib.sha1(
                f"{self.doc_id}|{self.index}|{self.text}".encode("utf-8")
            ).hexdigest()[:10]
            base = self.doc_id or "doc"
            self.chunk_id = f"{base}#{self.index}-{digest}"

    @property
    def words(self) -> int:
        return word_count(self.text)

    @property
    def tokens(self) -> list[str]:
        return tokenize(self.text, remove_stopwords_flag=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "index": self.index,
            "strategy": self.strategy,
            "start": self.start,
            "end": self.end,
            "title": self.title,
            "topic": self.topic,
            "text": self.text,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Chunk":
        return cls(
            text=str(data.get("text", "")),
            doc_id=str(data.get("doc_id", "")),
            index=int(data.get("index", 0)),
            strategy=str(data.get("strategy", "sentence")),
            start=int(data.get("start", -1)),
            end=int(data.get("end", -1)),
            title=str(data.get("title", "")),
            topic=str(data.get("topic", "")),
            metadata=dict(data.get("metadata") or {}),
            chunk_id=str(data.get("chunk_id", "")),
        )


def _make_chunks(
    texts: Sequence[str],
    *,
    doc_id: str,
    strategy: str,
    title: str = "",
    topic: str = "",
    source_text: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    search_from = 0
    for i, text in enumerate(texts):
        clean = _WHITESPACE_RE.sub(" ", str(text)).strip()
        if not clean:
            continue
        start = end = -1
        if source_text:
            # Offsets are best-effort: exact for verbatim slices, and for
            # sentence groups we locate the first words of the chunk.
            probe = clean[:40]
            pos = source_text.find(probe, search_from)
            if pos < 0:
                pos = source_text.find(probe)
            if pos >= 0:
                start, end = pos, pos + len(clean)
                search_from = pos + 1
        chunks.append(
            Chunk(
                text=clean,
                doc_id=doc_id,
                index=len(chunks),
                strategy=strategy,
                start=start,
                end=end,
                title=title,
                topic=topic,
                metadata=dict(metadata or {}),
            )
        )
    return chunks


def _validate_window(size: int, overlap: int, size_name: str = "size") -> None:
    if size <= 0:
        raise ValueError(f"{size_name} must be positive, got {size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= size:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than {size_name} ({size})"
        )


# --------------------------------------------------------------------------
# Strategies
# --------------------------------------------------------------------------


def fixed_size_chunking(
    text: str,
    *,
    size: int = 60,
    overlap: int = 12,
    unit: str = "words",
    doc_id: str = "",
    title: str = "",
    topic: str = "",
) -> list[Chunk]:
    """Fixed-size windows with overlap, over words or characters.

    Word mode never cuts a word in half; character mode cuts exactly and
    then trims partial words at the edges when possible.
    """
    _validate_window(size, overlap)
    if unit not in ("words", "chars"):
        raise ValueError(f"unit must be 'words' or 'chars', got {unit!r}")
    if not text or not str(text).strip():
        return []
    pieces: list[str] = []
    if unit == "words":
        words = str(text).split()
        step = size - overlap
        for start in range(0, len(words), step):
            pieces.append(" ".join(words[start:start + size]))
            if start + size >= len(words):
                break
    else:
        raw = str(text)
        step = size - overlap
        for start in range(0, len(raw), step):
            pieces.append(raw[start:start + size].strip())
            if start + size >= len(raw):
                break
    return _make_chunks(
        pieces, doc_id=doc_id, strategy="fixed", title=title, topic=topic,
        source_text=str(text),
    )


def sentence_chunking(
    text: str,
    *,
    max_sentences: int = 3,
    overlap_sentences: int = 1,
    max_words: int | None = None,
    doc_id: str = "",
    title: str = "",
    topic: str = "",
) -> list[Chunk]:
    """Group whole sentences; a chunk never starts/ends mid-sentence.

    ``max_words`` additionally caps chunk length: a group is closed early
    when adding the next sentence would exceed the cap (a single oversized
    sentence still becomes its own chunk rather than being cut).
    """
    _validate_window(max_sentences, overlap_sentences, "max_sentences")
    if max_words is not None and max_words <= 0:
        raise ValueError("max_words must be positive")
    sentences = split_sentences(text)
    if not sentences:
        return []
    groups: list[list[str]] = []
    i = 0
    while i < len(sentences):
        group: list[str] = []
        j = i
        while j < len(sentences) and len(group) < max_sentences:
            candidate = group + [sentences[j]]
            if (
                max_words is not None
                and group
                and word_count(" ".join(candidate)) > max_words
            ):
                break
            group = candidate
            j += 1
        groups.append(group)
        if j >= len(sentences):
            break
        # Advance, retaining the requested sentence overlap.  Guard against
        # a zero-progress loop when max_words closed the group at 1 sentence
        # and overlap would re-emit it forever.
        advance = max(1, len(group) - overlap_sentences)
        i += advance
    return _make_chunks(
        [" ".join(g) for g in groups],
        doc_id=doc_id, strategy="sentence", title=title, topic=topic,
        source_text=str(text),
    )


def paragraph_chunking(
    text: str,
    *,
    max_words: int = 120,
    doc_id: str = "",
    title: str = "",
    topic: str = "",
) -> list[Chunk]:
    """One chunk per paragraph; oversized paragraphs fall back to sentences."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    pieces: list[str] = []
    for paragraph in split_paragraphs(text):
        if word_count(paragraph) <= max_words:
            pieces.append(paragraph)
        else:
            sub = sentence_chunking(
                paragraph, max_sentences=3, overlap_sentences=0,
                max_words=max_words,
            )
            pieces.extend(c.text for c in sub)
    return _make_chunks(
        pieces, doc_id=doc_id, strategy="paragraph", title=title,
        topic=topic, source_text=str(text),
    )


def _tf_cosine(left: Counter, right: Counter) -> float:
    if not left or not right:
        return 0.0
    common = set(left) & set(right)
    dot = sum(left[t] * right[t] for t in common)
    norm = math.sqrt(sum(v * v for v in left.values())) * math.sqrt(
        sum(v * v for v in right.values())
    )
    return dot / norm if norm else 0.0


def sentence_similarities(text: str) -> list[float]:
    """Cosine similarity between each pair of neighbouring sentences."""
    sentences = split_sentences(text)
    vectors = [
        Counter(tokenize(s, remove_stopwords_flag=True)) for s in sentences
    ]
    return [
        _tf_cosine(vectors[i], vectors[i + 1])
        for i in range(len(vectors) - 1)
    ]


def semantic_chunking(
    text: str,
    *,
    threshold: float = 0.08,
    max_sentences: int = 5,
    min_sentences: int = 1,
    max_words: int | None = None,
    doc_id: str = "",
    title: str = "",
    topic: str = "",
) -> list[Chunk]:
    """Cut where neighbouring-sentence similarity drops below *threshold*.

    Sentences about the same sub-topic share vocabulary, so a similarity
    trough is a reliable lexical proxy for a topic shift.  ``max_sentences``
    / ``max_words`` force a cut even inside a coherent run, and
    ``min_sentences`` prevents one-sentence fragments.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if max_sentences <= 0 or min_sentences <= 0:
        raise ValueError("sentence bounds must be positive")
    if min_sentences > max_sentences:
        raise ValueError("min_sentences cannot exceed max_sentences")
    sentences = split_sentences(text)
    if not sentences:
        return []
    vectors = [
        Counter(tokenize(s, remove_stopwords_flag=True)) for s in sentences
    ]
    groups: list[list[str]] = []
    current: list[str] = [sentences[0]]
    for i in range(1, len(sentences)):
        similarity = _tf_cosine(vectors[i - 1], vectors[i])
        words_if_added = word_count(" ".join(current + [sentences[i]]))
        forced = len(current) >= max_sentences or (
            max_words is not None and words_if_added > max_words
        )
        topic_shift = similarity < threshold and len(current) >= min_sentences
        if forced or topic_shift:
            groups.append(current)
            current = [sentences[i]]
        else:
            current.append(sentences[i])
    if current:
        groups.append(current)
    return _make_chunks(
        [" ".join(g) for g in groups],
        doc_id=doc_id, strategy="semantic", title=title, topic=topic,
        source_text=str(text),
    )


def recursive_chunking(
    text: str,
    *,
    max_words: int = 90,
    overlap_words: int = 12,
    doc_id: str = "",
    title: str = "",
    topic: str = "",
) -> list[Chunk]:
    """Paragraph, then sentence, then fixed -- first level that fits wins."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    _validate_window(max_words, overlap_words, "max_words")
    pieces: list[str] = []
    for paragraph in split_paragraphs(text) or [str(text)]:
        if word_count(paragraph) <= max_words:
            pieces.append(paragraph)
            continue
        for chunk in sentence_chunking(
            paragraph, max_sentences=3, overlap_sentences=0,
            max_words=max_words,
        ):
            if chunk.words <= max_words:
                pieces.append(chunk.text)
            else:  # one giant sentence: only fixed windows can cut it
                pieces.extend(
                    c.text
                    for c in fixed_size_chunking(
                        chunk.text, size=max_words, overlap=overlap_words
                    )
                )
    return _make_chunks(
        pieces, doc_id=doc_id, strategy="recursive", title=title,
        topic=topic, source_text=str(text),
    )


def apply_overlap(chunks: Sequence[Chunk], overlap_words: int) -> list[Chunk]:
    """Prepend the tail of each chunk to the next chunk (context carry-over).

    Useful after semantic/paragraph chunking, which otherwise produce
    chunks with hard boundaries.  The first chunk is unchanged.
    """
    if overlap_words < 0:
        raise ValueError("overlap_words must be >= 0")
    if overlap_words == 0 or len(chunks) < 2:
        return list(chunks)
    out: list[Chunk] = [chunks[0]]
    for previous, current in zip(chunks, chunks[1:]):
        tail = " ".join(previous.text.split()[-overlap_words:])
        out.append(
            Chunk(
                text=f"{tail} {current.text}" if tail else current.text,
                doc_id=current.doc_id,
                index=current.index,
                strategy=current.strategy,
                start=current.start,
                end=current.end,
                title=current.title,
                topic=current.topic,
                metadata={**current.metadata, "overlap_words": overlap_words},
            )
        )
    return out


# --------------------------------------------------------------------------
# Document-level dispatch and post-processing
# --------------------------------------------------------------------------

_STRATEGIES = ("fixed", "sentence", "paragraph", "semantic", "recursive")


def chunk_document(
    document: Mapping[str, Any] | str,
    *,
    strategy: str = "sentence",
    **kwargs: Any,
) -> list[Chunk]:
    """Chunk one document (mapping with text/id/title/topic, or raw text)."""
    if strategy not in _STRATEGIES:
        raise ValueError(
            f"unknown strategy {strategy!r}; expected one of {_STRATEGIES}"
        )
    if isinstance(document, str):
        text, doc_id, title, topic = document, "", "", ""
        metadata: dict[str, Any] = {}
    else:
        text = str(document.get("text") or document.get("content") or "")
        doc_id = str(document.get("id") or document.get("doc_id") or "")
        title = str(document.get("title") or "")
        topic = str(document.get("topic") or "")
        metadata = dict(document.get("metadata") or {})
    common = {"doc_id": doc_id, "title": title, "topic": topic}
    if strategy == "fixed":
        chunks = fixed_size_chunking(text, **common, **kwargs)
    elif strategy == "sentence":
        chunks = sentence_chunking(text, **common, **kwargs)
    elif strategy == "paragraph":
        chunks = paragraph_chunking(text, **common, **kwargs)
    elif strategy == "semantic":
        chunks = semantic_chunking(text, **common, **kwargs)
    else:
        chunks = recursive_chunking(text, **common, **kwargs)
    for chunk in chunks:
        chunk.metadata = {**metadata, **chunk.metadata}
    return chunks


def chunk_documents(
    documents: Iterable[Mapping[str, Any] | str],
    *,
    strategy: str = "sentence",
    **kwargs: Any,
) -> list[Chunk]:
    """Chunk many documents, preserving input order."""
    out: list[Chunk] = []
    for document in documents:
        out.extend(chunk_document(document, strategy=strategy, **kwargs))
    return out


def deduplicate_chunks(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Drop chunks whose normalised text repeats an earlier chunk."""
    seen: set[str] = set()
    out: list[Chunk] = []
    for chunk in chunks:
        key = normalize_arabic(chunk.text, keep_punctuation=False)
        if key and key not in seen:
            seen.add(key)
            out.append(chunk)
    return out


def merge_small_chunks(
    chunks: Sequence[Chunk], *, min_words: int = 8
) -> list[Chunk]:
    """Merge undersized chunks into their successor (same document only)."""
    if min_words <= 0:
        raise ValueError("min_words must be positive")
    out: list[Chunk] = []
    pending: Chunk | None = None
    for chunk in chunks:
        if pending is not None and pending.doc_id == chunk.doc_id:
            chunk = Chunk(
                text=f"{pending.text} {chunk.text}",
                doc_id=chunk.doc_id, index=chunk.index,
                strategy=chunk.strategy, start=pending.start,
                end=chunk.end, title=chunk.title, topic=chunk.topic,
                metadata=dict(chunk.metadata),
            )
            pending = None
        elif pending is not None:
            out.append(pending)
            pending = None
        if chunk.words < min_words:
            pending = chunk
        else:
            out.append(chunk)
    if pending is not None:
        if out and out[-1].doc_id == pending.doc_id:
            last = out.pop()
            out.append(
                Chunk(
                    text=f"{last.text} {pending.text}",
                    doc_id=last.doc_id, index=last.index,
                    strategy=last.strategy, start=last.start,
                    end=pending.end, title=last.title, topic=last.topic,
                    metadata=dict(last.metadata),
                )
            )
        else:
            out.append(pending)
    for i, chunk in enumerate(out):
        chunk.index = i
    return out


def chunk_stats(chunks: Sequence[Chunk]) -> dict[str, Any]:
    """Summary statistics for a chunk collection (for reports/tests)."""
    if not chunks:
        return {
            "count": 0, "total_words": 0, "mean_words": 0.0,
            "min_words": 0, "max_words": 0, "documents": 0,
            "strategies": {},
        }
    sizes = [c.words for c in chunks]
    return {
        "count": len(chunks),
        "total_words": sum(sizes),
        "mean_words": round(sum(sizes) / len(sizes), 2),
        "min_words": min(sizes),
        "max_words": max(sizes),
        "documents": len({c.doc_id for c in chunks}),
        "strategies": dict(Counter(c.strategy for c in chunks)),
    }
