"""Retrieval-augmented generation over Arabic documents (stdlib only).

No ``retrieval.py`` existed in this platform when this module was written,
so it ships a self-contained TF-IDF retriever (sparse dict vectors, cosine
similarity, smoothed IDF, sub-linear TF) with the same normalisation the
chunker uses.  If a shared retrieval module appears later, only
:class:`TFIDFIndex` needs to be swapped -- the public surface below
(ingestion, query rewriting, cited extractive answering, abstention,
faithfulness checking, conversation memory, evaluation) is independent of
the ranking backend.

Pipeline
--------
1. **Ingestion** -- ``.txt`` / ``.md`` / ``.jsonl`` files, directories, or
   in-memory mappings become :class:`Document` records.
2. **Chunking** -- delegated to :mod:`arabic_ai.chunking` (fixed / sentence
   / paragraph / semantic / recursive, all with overlap options).
3. **Indexing** -- TF-IDF over lightly-stemmed, stopword-filtered tokens;
   title tokens are boosted because titles are dense topic signals.
4. **Query rewriting** -- normalisation, dialect -> MSA replacement
   (Egyptian / Levantine / Gulf), synonym expansion at reduced weight.
5. **Answering** -- extractive composition: the best-supported sentences
   from the retrieved chunks, each followed by a ``[n]`` citation.  Nothing
   is generated that is not verbatim in a cited chunk, which makes the
   faithfulness check meaningful rather than decorative.
6. **Abstention** -- when the best retrieval score or the query-term
   coverage is too weak, the engine says it does not know instead of
   stitching together irrelevant sentences.
7. **Evaluation** -- :data:`EVAL_QUESTIONS` (45 Arabic questions over the
   bundled corpus, including unanswerable ones) scored for keyword answer
   accuracy, citation precision, abstention correctness and latency.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # package import (normal case)
    from .chunking import (
        ARABIC_STOPWORDS,
        Chunk,
        chunk_document,
        light_stem,
        normalize_arabic,
        split_sentences,
        tokenize,
    )
except ImportError:  # direct module import (tests adding src/arabic_ai)
    from chunking import (  # type: ignore[no-redef]
        ARABIC_STOPWORDS,
        Chunk,
        chunk_document,
        light_stem,
        normalize_arabic,
        split_sentences,
        tokenize,
    )

__all__ = [
    "ABSTENTION_TEXT",
    "Answer",
    "Citation",
    "ConversationMemory",
    "DIALECT_TO_MSA",
    "Document",
    "EVAL_QUESTIONS",
    "EvalQuestion",
    "FaithfulnessReport",
    "QueryRewriter",
    "RAGEngine",
    "RewrittenQuery",
    "RetrievedChunk",
    "SYNONYMS",
    "TFIDFIndex",
    "Turn",
    "default_data_path",
    "evaluate_engine",
    "faithfulness_check",
    "ingest_directory",
    "ingest_file",
    "load_bundled_documents",
    "load_bundled_engine",
    "load_jsonl",
    "load_markdown",
    "load_text",
    "main",
    "parse_jsonl",
    "parse_markdown",
]

ABSTENTION_TEXT = (
    "لا أملك دليلا كافيا في الوثائق المتاحة للإجابة عن هذا السؤال."
)

# --------------------------------------------------------------------------
# Documents and ingestion
# --------------------------------------------------------------------------


@dataclass
class Document:
    """One ingested document, before chunking."""

    id: str
    text: str
    title: str = ""
    topic: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = str(self.text).strip()
        if not self.id:
            raise ValueError("document id must not be empty")
        if not self.text:
            raise ValueError(f"document {self.id!r} has empty text")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, fallback_id: str = "") -> "Document":
        text = data.get("text") or data.get("content") or data.get("body") or ""
        doc_id = str(data.get("id") or data.get("doc_id") or fallback_id or "")
        if not doc_id:
            raise ValueError(f"document mapping has no id: {dict(data)!r:.120}")
        known = {"id", "doc_id", "text", "content", "body", "title",
                 "topic", "source", "metadata"}
        metadata = dict(data.get("metadata") or {})
        metadata.update({k: v for k, v in data.items() if k not in known})
        return cls(
            id=doc_id,
            text=str(text),
            title=str(data.get("title") or ""),
            topic=str(data.get("topic") or ""),
            source=str(data.get("source") or ""),
            metadata=metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "topic": self.topic,
            "source": self.source, "text": self.text,
            "metadata": dict(self.metadata),
        }


def parse_markdown(text: str) -> tuple[str, str]:
    """Return ``(title, plain_text)`` from Markdown source.

    The first ``#`` heading becomes the title; heading markers, emphasis,
    links, images, code fences and list bullets are stripped so they do
    not pollute the index.
    """
    title = ""
    lines: list[str] = []
    in_fence = False
    for raw in str(text).splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            heading_text = heading.group(2).strip()
            if not title and len(heading.group(1)) == 1:
                title = heading_text
            lines.append(heading_text)
            continue
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", line)          # images
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)        # links
        line = re.sub(r"(\*\*|__|\*|_|`)", "", line)                # emphasis
        line = re.sub(r"^([-*+]|\d+[.)])\s+", "", line)             # bullets
        line = re.sub(r"^>\s?", "", line)                           # quotes
        lines.append(line)
    plain = "\n".join(lines)
    plain = re.sub(r"\n{3,}", "\n\n", plain).strip()
    return title, plain


def load_text(path: str | Path, *, doc_id: str = "", topic: str = "") -> Document:
    """Load a ``.txt`` file as one document (id defaults to the file stem)."""
    p = Path(path)
    return Document(
        id=doc_id or p.stem,
        text=p.read_text(encoding="utf-8"),
        title=p.stem.replace("_", " "),
        topic=topic,
        source=str(p),
    )


def load_markdown(path: str | Path, *, doc_id: str = "", topic: str = "") -> Document:
    """Load a ``.md`` file, using its first H1 as the title."""
    p = Path(path)
    title, plain = parse_markdown(p.read_text(encoding="utf-8"))
    return Document(
        id=doc_id or p.stem,
        text=plain,
        title=title or p.stem.replace("_", " "),
        topic=topic,
        source=str(p),
    )


def parse_jsonl(text: str, *, source: str = "") -> list[Document]:
    """Parse JSONL text; blank lines skipped, bad lines raise with line no."""
    documents: list[Document] = []
    for lineno, line in enumerate(str(text).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {lineno}: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"line {lineno} is not a JSON object")
        doc = Document.from_mapping(record, fallback_id=f"doc-{lineno}")
        if source and not doc.source:
            doc.source = source
        documents.append(doc)
    return documents


def load_jsonl(path: str | Path) -> list[Document]:
    """Load every record of a ``.jsonl`` file as a document."""
    p = Path(path)
    return parse_jsonl(p.read_text(encoding="utf-8"), source=str(p))


def ingest_file(path: str | Path, *, topic: str = "") -> list[Document]:
    """Ingest one ``.txt`` / ``.md`` / ``.jsonl`` file (dispatch by suffix)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".txt":
        return [load_text(p, topic=topic)]
    if suffix in (".md", ".markdown"):
        return [load_markdown(p, topic=topic)]
    if suffix == ".jsonl":
        return load_jsonl(p)
    raise ValueError(
        f"unsupported file type {suffix!r} for {p}; expected .txt/.md/.jsonl"
    )


def ingest_directory(
    path: str | Path, *, recursive: bool = True, topic: str = ""
) -> list[Document]:
    """Ingest every supported file under a directory, in sorted order."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    pattern = "**/*" if recursive else "*"
    documents: list[Document] = []
    for file in sorted(root.glob(pattern)):
        if file.is_file() and file.suffix.lower() in (
            ".txt", ".md", ".markdown", ".jsonl",
        ):
            documents.extend(ingest_file(file, topic=topic))
    return documents


def default_data_path() -> Path:
    """Path of the bundled corpus, resolved relative to this file."""
    return Path(__file__).resolve().parents[2] / "data" / "rag_docs.jsonl"


def load_bundled_documents(path: str | Path | None = None) -> list[Document]:
    """Load the bundled Arabic corpus (university / clinic / AI / history)."""
    return load_jsonl(path or default_data_path())


# --------------------------------------------------------------------------
# Query rewriting: normalisation, dialect -> MSA, synonym expansion
# --------------------------------------------------------------------------

#: Dialect word -> Modern Standard Arabic equivalent(s).  Keys are stored
#: normalised; values may be multi-word.  Covers common Egyptian, Levantine
#: and Gulf forms that appear in real user questions to a clinic/university
#: assistant.
DIALECT_TO_MSA: dict[str, str] = {
    "عايز": "اريد", "عاوز": "اريد", "بدي": "اريد", "ابغى": "اريد",
    "ابغي": "اريد", "نفسي": "اريد", "ازاي": "كيف", "ازاى": "كيف",
    "كيفاش": "كيف", "امتى": "متى", "امتي": "متى", "ايمتى": "متى",
    "فين": "اين", "وين": "اين", "ليه": "لماذا", "ليش": "لماذا",
    "علشان": "لان", "عشان": "لان", "مشان": "لان", "كده": "هكذا",
    "هيك": "هكذا", "دلوقتي": "الان", "دلوقت": "الان", "هلق": "الان",
    "الحين": "الان", "اوي": "جدا", "اوى": "جدا", "كتير": "كثير",
    "كثيرا": "كثير", "مش": "لا", "مو": "لا", "مافي": "لا يوجد",
    "مافيش": "لا يوجد", "فيه": "يوجد", "في": "في", "دكتور": "طبيب",
    "الدكتور": "الطبيب", "عياده": "عيادة", "مستشفي": "مستشفى",
    "جامعه": "جامعة", "كليه": "كلية", "مدرسه": "مدرسة",
    "فلوس": "رسوم", "بكام": "كم سعر", "بكم": "كم سعر", "سعره": "سعر",
    "تكلفه": "رسوم", "احجز": "حجز", "احجزلي": "حجز", "ميعاد": "موعد",
    "مواعيد": "مواعيد", "معاد": "موعد", "شغل": "عمل", "وظيفه": "وظيفة",
    "عربيه": "سيارة", "عربية": "سيارة", "موبايل": "هاتف",
    "تليفون": "هاتف", "جواب": "اجابة", "سؤال": "سؤال",
    "حاجه": "شيء", "حاجة": "شيء", "ايه": "ما", "ايش": "ما",
    "شو": "ما", "شنو": "ما", "مين": "من", "كام": "كم", "قداش": "كم",
    "لسه": "حتى الان", "لسا": "حتى الان", "خلاص": "انتهى",
    "طيب": "حسنا", "ماشي": "حسنا", "تمام": "حسنا", "يبقى": "يكون",
    "هيكون": "يكون", "حيكون": "يكون", "عندي": "لدي", "عندك": "لديك",
    "معايا": "معي", "معاك": "معك", "بتاع": "خاص", "بتاعة": "خاصة",
    "اللي": "الذي", "اللى": "الذي", "ده": "هذا", "دي": "هذه",
    "دول": "هؤلاء", "هاد": "هذا", "هاي": "هذه", "هدول": "هؤلاء",
    "كمان": "ايضا", "برضه": "ايضا", "برضو": "ايضا", "زى": "مثل",
    "زي": "مثل", "متل": "مثل", "عشان": "لان", "لازم": "يجب",
    "ضروري": "يجب", "ممكن": "يمكن", "اقدر": "استطيع", "اقدرش": "لا استطيع",
    "عرف": "اعرف", "اعرف": "اعرف", "قوللي": "اخبرني", "قللي": "اخبرني",
    "وريني": "اعرض", "شوف": "انظر", "بص": "انظر", "روح": "اذهب",
    "تعالى": "تعال", "يروح": "يذهب", "ييجي": "ياتي", "يجي": "ياتي",
    "اخد": "اخذ", "خد": "خذ", "اديني": "اعطني", "هات": "احضر",
    "سنه": "سنة", "سنين": "سنوات", "يومين": "يومان", "اسبوع": "اسبوع",
    "شهرين": "شهران", "عيال": "اطفال", "ولاد": "اطفال", "عيادة": "عيادة",
    "ضرس": "ضرس", "سناني": "اسناني", "وجع": "الم", "بيوجعني": "يؤلمني",
    "تعبان": "مريض", "عيان": "مريض", "دواء": "دواء", "علاج": "علاج",
    "كشف": "كشف", "تحاليل": "تحليل", "اشعه": "اشعة", "اشعة": "اشعة",
}
# Normalise keys once so lookups match normalised query tokens exactly.
DIALECT_TO_MSA = {
    normalize_arabic(k): v for k, v in DIALECT_TO_MSA.items()
}

#: Synonym groups: a query term expands to its group-mates at lower weight.
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("جامعة", "كلية", "حرم جامعي"),
    ("طالب", "دارس", "متعلم"),
    ("طبيب", "دكتور", "معالج"),
    ("عيادة", "مركز طبي", "مستشفى"),
    ("موعد", "حجز", "ميعاد"),
    ("رسوم", "رسم", "سعر", "تكلفة", "مقابل"),
    ("امتحان", "اختبار", "تقييم"),
    ("مكتبة", "كتب", "مراجع"),
    ("مقرر", "مادة", "مساق"),
    ("ذكاء اصطناعي", "تعلم آلة", "نماذج"),
    ("وثائق", "مستندات", "ملفات"),
    ("مصدر", "مرجع", "استشهاد"),
    ("تطعيم", "لقاح", "تحصين"),
    ("سكري", "سكر الدم", "غدد صماء"),
    ("أسنان", "ضرس", "لثة"),
    ("تاريخ", "حضارة", "ماضي"),
    ("عالم", "باحث", "مفكر"),
    ("كتاب", "مجلد", "مؤلف"),
    ("مدينة", "عاصمة", "حاضرة"),
    ("نموذج", "خوارزمية", "نظام"),
    ("بيانات", "معلومات", "مدونة"),
    ("لغة", "لسان", "نصوص"),
    ("أطفال", "صغار", "رضع"),
    ("قبول", "التحاق", "تقديم"),
    ("غياب", "حضور", "محاضرات"),
    ("نتيجة", "تقدير", "معدل"),
    ("علاج", "دواء", "شفاء"),
    ("ألم", "وجع", "معاناة"),
    ("بحث", "دراسة", "تحليل"),
    ("إجابة", "جواب", "رد"),
)

SYNONYMS: dict[str, tuple[str, ...]] = {}
for _group in SYNONYM_GROUPS:
    _normalised = tuple(normalize_arabic(g) for g in _group)
    for _term in _normalised:
        SYNONYMS[_term] = tuple(t for t in _normalised if t != _term)


_SYNONYMS_BY_STEM: dict[str, tuple[str, ...]] = {}
for _term, _syns in SYNONYMS.items():
    _SYNONYMS_BY_STEM.setdefault(light_stem(_term), _syns)


@dataclass
class RewrittenQuery:
    """Result of query rewriting, with full provenance for debugging."""

    original: str
    normalized: str
    rewritten: str
    terms: dict[str, float]          # stemmed term -> weight
    dialect_replacements: list[tuple[str, str]] = field(default_factory=list)
    expansions: list[tuple[str, str]] = field(default_factory=list)
    context_terms: list[str] = field(default_factory=list)

    @property
    def content_terms(self) -> list[str]:
        return sorted(self.terms, key=lambda t: -self.terms[t])


class QueryRewriter:
    """Normalise + dialect-convert + synonym-expand an Arabic query."""

    def __init__(
        self,
        *,
        synonym_weight: float = 0.45,
        use_synonyms: bool = True,
        use_dialect: bool = True,
    ) -> None:
        if not 0.0 < synonym_weight <= 1.0:
            raise ValueError("synonym_weight must be within (0, 1]")
        self.synonym_weight = synonym_weight
        self.use_synonyms = use_synonyms
        self.use_dialect = use_dialect

    def rewrite(
        self, query: str, *, context_terms: Sequence[str] = ()
    ) -> RewrittenQuery:
        normalized = normalize_arabic(query, keep_punctuation=False)
        raw_tokens = normalized.split()
        replacements: list[tuple[str, str]] = []
        msa_tokens: list[str] = []
        for token in raw_tokens:
            if self.use_dialect and token in DIALECT_TO_MSA:
                replacement = DIALECT_TO_MSA[token]
                if normalize_arabic(replacement) != token:
                    replacements.append((token, replacement))
                msa_tokens.extend(normalize_arabic(replacement).split())
            else:
                msa_tokens.append(token)
        rewritten = " ".join(msa_tokens)

        terms: dict[str, float] = {}
        expansions: list[tuple[str, str]] = []
        for token in tokenize(rewritten, remove_stopwords_flag=True):
            terms[token] = max(terms.get(token, 0.0), 1.0)
        if self.use_synonyms:
            # Match synonyms on the normalised surface form (pre-stem), then
            # add their stemmed tokens at reduced weight.
            for surface in msa_tokens:
                # Exact surface, plus stemmed surface so رسومه still finds
                # the رسوم synonym group.
                synonyms = SYNONYMS.get(surface, ()) or _SYNONYMS_BY_STEM.get(
                    light_stem(surface), ()
                )
                for synonym in synonyms:
                    for token in tokenize(synonym, remove_stopwords_flag=True):
                        if terms.get(token, 0.0) < self.synonym_weight:
                            terms[token] = self.synonym_weight
                            expansions.append((surface, synonym))
        for token in context_terms:
            stemmed = tokenize(token, remove_stopwords_flag=True)
            for term in stemmed:
                terms.setdefault(term, 0.6)
        return RewrittenQuery(
            original=query,
            normalized=normalized,
            rewritten=rewritten,
            terms=terms,
            dialect_replacements=replacements,
            expansions=expansions,
            context_terms=list(context_terms),
        )


# --------------------------------------------------------------------------
# TF-IDF index (self-contained fallback retriever)
# --------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    """A chunk plus its retrieval score and matched query terms."""

    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...] = ()

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def text(self) -> str:
        return self.chunk.text


class TFIDFIndex:
    """Sparse TF-IDF index with cosine search over Arabic chunks.

    TF is sub-linear (``1 + log tf``), IDF is smoothed
    (``log((1+N)/(1+df)) + 1``), vectors are L2-normalised at build time so
    search is a sparse dot product.  Title tokens repeat ``title_boost``
    times.  The index supports incremental add/remove by refitting IDF,
    which is cheap at research-corpus scale and keeps scores honest.
    """

    def __init__(self, *, title_boost: int = 2) -> None:
        if title_boost < 0:
            raise ValueError("title_boost must be >= 0")
        self.title_boost = title_boost
        self.chunks: list[Chunk] = []
        self._vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._df: Counter = Counter()

    # -- construction ----------------------------------------------------
    def _chunk_tokens(self, chunk: Chunk) -> list[str]:
        tokens = tokenize(chunk.text, remove_stopwords_flag=True)
        if self.title_boost and chunk.title:
            tokens += tokenize(chunk.title, remove_stopwords_flag=True) * (
                self.title_boost
            )
        return tokens

    def fit(self, chunks: Sequence[Chunk]) -> "TFIDFIndex":
        self.chunks = list(chunks)
        self._refit()
        return self

    def add(self, chunks: Sequence[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._refit()

    def remove_document(self, doc_id: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        removed = before - len(self.chunks)
        if removed:
            self._refit()
        return removed

    def clear(self) -> None:
        self.chunks, self._vectors, self._idf, self._df = [], [], {}, Counter()

    def _refit(self) -> None:
        token_lists = [self._chunk_tokens(c) for c in self.chunks]
        self._df = Counter()
        for tokens in token_lists:
            self._df.update(set(tokens))
        n = len(self.chunks)
        self._idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in self._df.items()
        }
        self._vectors = [self._vectorise(Counter(t)) for t in token_lists]

    def _vectorise(self, counts: Counter) -> dict[str, float]:
        vector = {
            term: (1.0 + math.log(count)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
            if count > 0
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm:
            vector = {t: v / norm for t, v in vector.items()}
        return vector

    # -- search ----------------------------------------------------------
    def search(
        self,
        terms: Mapping[str, float] | str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Cosine-search with a weighted term dict or a raw query string."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if isinstance(terms, str):
            weighted = {
                t: 1.0 for t in tokenize(terms, remove_stopwords_flag=True)
            }
        else:
            weighted = dict(terms)
        if not weighted or not self.chunks:
            return []
        query_vector = self._vectorise(
            Counter({t: max(w, 0.01) for t, w in weighted.items()})
        )
        # _vectorise applies log-TF; for fractional weights rescale directly.
        query_vector = {
            t: w * self._idf.get(t, 1.0) for t, w in weighted.items()
        }
        norm = math.sqrt(sum(v * v for v in query_vector.values()))
        if norm:
            query_vector = {t: v / norm for t, v in query_vector.items()}
        scored: list[RetrievedChunk] = []
        for chunk, vector in zip(self.chunks, self._vectors):
            matched = tuple(t for t in query_vector if t in vector)
            if not matched:
                continue
            score = sum(query_vector[t] * vector[t] for t in matched)
            if score >= min_score and score > 0:
                scored.append(RetrievedChunk(chunk, round(score, 6), matched))
        scored.sort(key=lambda r: (-r.score, r.chunk.doc_id, r.chunk.index))
        return scored[:top_k]

    # -- introspection / persistence ------------------------------------
    @property
    def vocabulary_size(self) -> int:
        return len(self._idf)

    def __len__(self) -> int:
        return len(self.chunks)

    def stats(self) -> dict[str, Any]:
        return {
            "chunks": len(self.chunks),
            "documents": len({c.doc_id for c in self.chunks}),
            "vocabulary": self.vocabulary_size,
            "topics": dict(Counter(c.topic for c in self.chunks if c.topic)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "title_boost": self.title_boost,
            "chunks": [c.to_dict() for c in self.chunks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TFIDFIndex":
        index = cls(title_boost=int(data.get("title_boost", 2)))
        index.fit([Chunk.from_dict(c) for c in data.get("chunks", [])])
        return index

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "TFIDFIndex":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )


# --------------------------------------------------------------------------
# Conversation memory
# --------------------------------------------------------------------------

_FOLLOWUP_MARKERS = {
    "هو", "هي", "ذلك", "هذا", "هذه", "ذاك", "فيه", "فيها", "عنه", "عنها",
    "له", "لها", "مواعيده", "مواعيدها", "رسومه", "رسومها", "سعره", "ثمنه",
    "وماذا", "ومتى", "واين", "وكيف", "ولماذا", "وكم", "ايضا", "كذلك",
}


@dataclass
class Turn:
    """One question/answer exchange kept in conversation memory."""

    question: str
    answer: str
    abstained: bool = False
    cited_doc_ids: tuple[str, ...] = ()
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question, "answer": self.answer,
            "abstained": self.abstained,
            "cited_doc_ids": list(self.cited_doc_ids),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Turn":
        return cls(
            question=str(data.get("question", "")),
            answer=str(data.get("answer", "")),
            abstained=bool(data.get("abstained", False)),
            cited_doc_ids=tuple(data.get("cited_doc_ids") or ()),
            timestamp=float(data.get("timestamp") or time.time()),
        )


class ConversationMemory:
    """Bounded turn history with follow-up context extraction.

    A follow-up such as «وما مواعيده؟» carries almost no topical terms, so
    :meth:`context_terms_for` detects pronoun/short queries and lends them
    content terms from the most recent non-abstained question.  Standalone
    questions get no borrowed terms, avoiding topic bleed between turns.
    """

    def __init__(self, *, max_turns: int = 10) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        self.max_turns = max_turns
        self.turns: list[Turn] = []

    def add(self, turn: Turn) -> None:
        self.turns.append(turn)
        del self.turns[: max(0, len(self.turns) - self.max_turns)]

    def clear(self) -> None:
        self.turns.clear()

    def __len__(self) -> int:
        return len(self.turns)

    @property
    def last(self) -> Turn | None:
        return self.turns[-1] if self.turns else None

    def is_followup(self, question: str) -> bool:
        tokens = normalize_arabic(question, keep_punctuation=False).split()
        if not tokens:
            return False
        if any(t in _FOLLOWUP_MARKERS for t in tokens):
            return True
        content = tokenize(question, remove_stopwords_flag=True)
        return len(content) <= 2 and bool(self.turns)

    def context_terms_for(self, question: str, *, limit: int = 6) -> list[str]:
        if not self.turns or not self.is_followup(question):
            return []
        for turn in reversed(self.turns):
            if turn.abstained:
                continue
            terms = tokenize(turn.question, remove_stopwords_flag=True)
            # De-duplicate, keep order, cap the borrowed context.
            seen: list[str] = []
            for term in terms:
                if term not in seen:
                    seen.append(term)
            return seen[:limit]
        return []

    def summary(self) -> str:
        if not self.turns:
            return ""
        return " | ".join(t.question for t in self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {"max_turns": self.max_turns,
                "turns": [t.to_dict() for t in self.turns]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConversationMemory":
        memory = cls(max_turns=int(data.get("max_turns", 10)))
        memory.turns = [Turn.from_dict(t) for t in data.get("turns", [])]
        return memory


# --------------------------------------------------------------------------
# Faithfulness checking
# --------------------------------------------------------------------------

_CITATION_RE = re.compile(r"\[\d+\]")


@dataclass
class FaithfulnessReport:
    """How much of an answer is supported by its cited chunks."""

    score: float                       # supported / total content tokens
    supported_tokens: tuple[str, ...]
    unsupported_tokens: tuple[str, ...]
    passed: bool
    threshold: float = 0.8

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 4),
            "supported": list(self.supported_tokens),
            "unsupported": list(self.unsupported_tokens),
            "passed": self.passed,
            "threshold": self.threshold,
        }


def faithfulness_check(
    answer_text: str,
    cited_chunks: Sequence[Chunk | RetrievedChunk | str],
    *,
    threshold: float = 0.8,
) -> FaithfulnessReport:
    """Check that answer content tokens appear in the cited chunks.

    Citation markers ``[1]`` are stripped first; stopwords are ignored.
    Extractive answers score 1.0 by construction -- the check earns its
    keep when a caller post-edits an answer or plugs in a generative
    composer, and the tests prove it catches injected unsupported claims.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    clean = _CITATION_RE.sub(" ", answer_text or "")
    answer_tokens = tokenize(clean, remove_stopwords_flag=True)
    evidence: set[str] = set()
    for item in cited_chunks:
        text = item.text if hasattr(item, "text") else str(item)
        evidence.update(tokenize(text, remove_stopwords_flag=True))
        title = getattr(getattr(item, "chunk", item), "title", "")
        if title:
            evidence.update(tokenize(title, remove_stopwords_flag=True))
    if not answer_tokens:
        return FaithfulnessReport(1.0, (), (), True, threshold)
    supported = tuple(t for t in answer_tokens if t in evidence)
    unsupported = tuple(t for t in answer_tokens if t not in evidence)
    score = len(supported) / len(answer_tokens)
    return FaithfulnessReport(
        score=score, supported_tokens=supported,
        unsupported_tokens=unsupported, passed=score >= threshold,
        threshold=threshold,
    )


# --------------------------------------------------------------------------
# Cited extractive answering
# --------------------------------------------------------------------------


@dataclass
class Citation:
    """A numbered reference from an answer sentence to its source chunk."""

    number: int
    doc_id: str
    chunk_id: str
    title: str
    topic: str
    score: float
    snippet: str

    def render(self) -> str:
        label = self.title or self.doc_id
        return f"[{self.number}] {label} ({self.doc_id})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number, "doc_id": self.doc_id,
            "chunk_id": self.chunk_id, "title": self.title,
            "topic": self.topic, "score": round(self.score, 4),
            "snippet": self.snippet,
        }


@dataclass
class Answer:
    """A cited answer (or an abstention) with full retrieval provenance."""

    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    confidence: float = 0.0
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    rewritten: RewrittenQuery | None = None
    faithfulness: FaithfulnessReport | None = None
    latency_ms: float = 0.0

    @property
    def cited_doc_ids(self) -> list[str]:
        return [c.doc_id for c in self.citations]

    def render(self, *, with_sources: bool = True) -> str:
        if self.abstained or not with_sources or not self.citations:
            return self.text
        sources = "\n".join(c.render() for c in self.citations)
        return f"{self.text}\n\nالمصادر:\n{sources}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 4),
            "latency_ms": round(self.latency_ms, 3),
            "citations": [c.to_dict() for c in self.citations],
            "retrieved": [
                {"doc_id": r.doc_id, "chunk_id": r.chunk.chunk_id,
                 "score": round(r.score, 4),
                 "matched_terms": list(r.matched_terms)}
                for r in self.retrieved
            ],
            "rewritten_query": (
                self.rewritten.rewritten if self.rewritten else None
            ),
            "faithfulness": (
                self.faithfulness.to_dict() if self.faithfulness else None
            ),
        }


def _sentence_score(sentence: str, terms: Mapping[str, float]) -> float:
    """Weighted query-term coverage of one candidate answer sentence."""
    tokens = set(tokenize(sentence, remove_stopwords_flag=True))
    if not tokens or not terms:
        return 0.0
    return sum(w for t, w in terms.items() if t in tokens)


class RAGEngine:
    """End-to-end Arabic RAG: ingest -> chunk -> index -> rewrite -> answer."""

    def __init__(
        self,
        *,
        chunk_strategy: str = "sentence",
        chunk_kwargs: Mapping[str, Any] | None = None,
        top_k: int = 5,
        max_answer_sentences: int = 3,
        abstain_threshold: float = 0.12,
        min_coverage: float = 0.5,
        title_boost: int = 2,
        rewriter: QueryRewriter | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        if top_k <= 0 or max_answer_sentences <= 0:
            raise ValueError("top_k and max_answer_sentences must be positive")
        if not 0.0 <= abstain_threshold <= 1.0:
            raise ValueError("abstain_threshold must be within [0, 1]")
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must be within [0, 1]")
        self.chunk_strategy = chunk_strategy
        # Sentence chunks of 2 with 1 overlap: dense enough for TF-IDF,
        # small enough that a citation points at the actual evidence.
        self.chunk_kwargs = dict(
            chunk_kwargs
            or {"max_sentences": 2, "overlap_sentences": 1}
            if chunk_strategy == "sentence"
            else (chunk_kwargs or {})
        )
        self.top_k = top_k
        self.max_answer_sentences = max_answer_sentences
        self.abstain_threshold = abstain_threshold
        self.min_coverage = min_coverage
        self.index = TFIDFIndex(title_boost=title_boost)
        self.rewriter = rewriter or QueryRewriter()
        self.memory = memory or ConversationMemory()
        self.documents: dict[str, Document] = {}

    # -- ingestion -------------------------------------------------------
    def add_document(self, document: Document | Mapping[str, Any]) -> int:
        """Add one document; returns the number of chunks indexed."""
        doc = (
            document if isinstance(document, Document)
            else Document.from_mapping(document)
        )
        if doc.id in self.documents:  # replace, never duplicate
            self.index.remove_document(doc.id)
        self.documents[doc.id] = doc
        chunks = chunk_document(
            doc.to_dict(), strategy=self.chunk_strategy, **self.chunk_kwargs
        )
        self.index.add(chunks)
        return len(chunks)

    def add_documents(
        self, documents: Iterable[Document | Mapping[str, Any]]
    ) -> int:
        """Add many documents efficiently (single index refit at the end)."""
        prepared: list[Document] = []
        for document in documents:
            doc = (
                document if isinstance(document, Document)
                else Document.from_mapping(document)
            )
            if doc.id in self.documents:
                self.index.remove_document(doc.id)
            self.documents[doc.id] = doc
            prepared.append(doc)
        chunks: list[Chunk] = []
        for doc in prepared:
            chunks.extend(
                chunk_document(
                    doc.to_dict(), strategy=self.chunk_strategy,
                    **self.chunk_kwargs,
                )
            )
        if chunks:
            self.index.add(chunks)
        return len(chunks)

    def ingest_file(self, path: str | Path) -> int:
        return self.add_documents(ingest_file(path))

    def ingest_directory(self, path: str | Path, **kwargs: Any) -> int:
        return self.add_documents(ingest_directory(path, **kwargs))

    def remove_document(self, doc_id: str) -> bool:
        existed = self.documents.pop(doc_id, None) is not None
        self.index.remove_document(doc_id)
        return existed

    def stats(self) -> dict[str, Any]:
        return {
            "documents": len(self.documents),
            "chunk_strategy": self.chunk_strategy,
            **self.index.stats(),
        }

    # -- retrieval -------------------------------------------------------
    def retrieve(
        self, question: str, *, top_k: int | None = None,
        use_memory: bool = False,
    ) -> tuple[RewrittenQuery, list[RetrievedChunk]]:
        context = (
            self.memory.context_terms_for(question) if use_memory else []
        )
        rewritten = self.rewriter.rewrite(question, context_terms=context)
        results = self.index.search(
            rewritten.terms, top_k=top_k or self.top_k
        )
        return rewritten, results

    def _coverage(
        self, rewritten: RewrittenQuery, results: Sequence[RetrievedChunk]
    ) -> float:
        """Fraction of full-weight query terms present in retrieved chunks."""
        # Borrowed conversation context counts as core evidence: in
        # «وما رسومه؟» the topic lives in the previous turn, not the query.
        core = {t for t, w in rewritten.terms.items() if w >= 0.99}
        core.update(rewritten.context_terms)
        if not core or not results:
            return 0.0
        present: set[str] = set()
        for result in results[:3]:
            present.update(result.matched_terms)
        return len(core & present) / len(core)

    # -- answering -------------------------------------------------------
    def ask(
        self, question: str, *, use_memory: bool = False,
        top_k: int | None = None,
    ) -> Answer:
        """Answer *question* extractively with ``[n]`` citations, or abstain."""
        started = time.perf_counter()
        if not question or not str(question).strip():
            raise ValueError("question must not be empty")
        rewritten, results = self.retrieve(
            question, top_k=top_k, use_memory=use_memory
        )
        best = results[0].score if results else 0.0
        coverage = self._coverage(rewritten, results)
        # Abstain on weak evidence: a low cosine *or* a query whose core
        # terms are mostly absent from the corpus both mean "not covered",
        # even if some chunk shares a stray common word.
        if (
            not results
            or best < self.abstain_threshold
            or coverage < self.min_coverage
        ):
            answer = Answer(
                question=question, text=ABSTENTION_TEXT, abstained=True,
                confidence=round(best, 4), retrieved=results,
                rewritten=rewritten,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            if use_memory:
                self.memory.add(Turn(question, answer.text, abstained=True))
            return answer

        # Rank candidate sentences across retrieved chunks.  Sentence score
        # dominates; chunk score breaks ties toward better-ranked evidence.
        # Sentences addressing the actual question (core terms or their
        # synonyms) outrank sentences matching only borrowed context.
        core_terms = {t for t, w in rewritten.terms.items() if w >= 0.99}
        core_expanded = set(core_terms)
        for surface, synonym in rewritten.expansions:
            if set(tokenize(surface, remove_stopwords_flag=True)) & core_terms:
                core_expanded.update(
                    tokenize(synonym, remove_stopwords_flag=True)
                )
        candidates: list[tuple[float, int, str, RetrievedChunk]] = []
        seen_sentences: set[str] = set()
        for rank, result in enumerate(results):
            # Sentences from chunks far weaker than the best match are
            # usually topical neighbours, not evidence; citing them hurts
            # citation precision without improving the answer.
            if result.score < max(0.15, 0.5 * best):
                continue
            for sentence in split_sentences(result.chunk.text):
                key = normalize_arabic(sentence, keep_punctuation=False)
                if key in seen_sentences:
                    continue
                seen_sentences.add(key)
                score = _sentence_score(sentence, rewritten.terms)
                if set(tokenize(sentence, remove_stopwords_flag=True)) & core_expanded:
                    score += 2.0
                if score > 0:
                    candidates.append(
                        (score + result.score, -rank, sentence, result)
                    )
        candidates.sort(key=lambda c: (-c[0], c[1]))
        chosen = candidates[: self.max_answer_sentences]
        if not chosen:  # retrieval matched title only; no sentence evidence
            answer = Answer(
                question=question, text=ABSTENTION_TEXT, abstained=True,
                confidence=round(best, 4), retrieved=results,
                rewritten=rewritten,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            if use_memory:
                self.memory.add(Turn(question, answer.text, abstained=True))
            return answer

        citations: list[Citation] = []
        citation_numbers: dict[str, int] = {}
        parts: list[str] = []
        cited_chunks: list[Chunk] = []
        for _score, _rank, sentence, result in chosen:
            chunk = result.chunk
            if chunk.chunk_id not in citation_numbers:
                number = len(citations) + 1
                citation_numbers[chunk.chunk_id] = number
                citations.append(
                    Citation(
                        number=number, doc_id=chunk.doc_id,
                        chunk_id=chunk.chunk_id, title=chunk.title,
                        topic=chunk.topic, score=result.score,
                        snippet=chunk.text[:200],
                    )
                )
                cited_chunks.append(chunk)
            text = sentence.rstrip()
            if text and text[-1] not in ".؟!":
                text += "."
            parts.append(f"{text} [{citation_numbers[chunk.chunk_id]}]")
        answer_text = " ".join(parts)
        report = faithfulness_check(answer_text, cited_chunks)
        confidence = round(min(1.0, 0.5 * best + 0.5 * coverage), 4)
        answer = Answer(
            question=question, text=answer_text, citations=citations,
            abstained=False, confidence=confidence, retrieved=results,
            rewritten=rewritten, faithfulness=report,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        if use_memory:
            self.memory.add(
                Turn(question, answer_text, abstained=False,
                     cited_doc_ids=tuple(answer.cited_doc_ids))
            )
        return answer

    def chat(self, question: str) -> Answer:
        """Ask with conversation memory enabled (follow-ups borrow context)."""
        return self.ask(question, use_memory=True)

    def evaluate(
        self, questions: Sequence["EvalQuestion"] | None = None
    ) -> dict[str, Any]:
        return evaluate_engine(self, questions)


def load_bundled_engine(**engine_kwargs: Any) -> RAGEngine:
    """Build an engine pre-loaded with the bundled Arabic corpus."""
    engine = RAGEngine(**engine_kwargs)
    engine.add_documents(load_bundled_documents())
    return engine


# --------------------------------------------------------------------------
# Evaluation set: 45 Arabic questions over the bundled corpus
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalQuestion:
    """One evaluation item; ``expected_doc_ids=()`` means must abstain."""

    question: str
    expected_doc_ids: tuple[str, ...]
    keywords: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.expected_doc_ids)


def _q(question: str, doc: str, *keywords: str) -> EvalQuestion:
    return EvalQuestion(question, (doc,), tuple(keywords))


EVAL_QUESTIONS: tuple[EvalQuestion, ...] = (
    # University (9)
    _q("متى يبدأ التقديم للقبول في الجامعة ومتى ينتهي؟", "uni_admission", "يوليو", "سبتمبر"),
    _q("ما أوراق التقديم المطلوبة للقبول في الجامعة؟", "uni_admission", "شهادة الثانوية", "شهادة الميلاد"),
    _q("كم رسوم فتح ملف التقديم في الجامعة؟", "uni_admission", "خمسمائة"),
    _q("كم كتابا يحق للطالب استعارته من مكتبة الجامعة وكم مدة الاستعارة؟", "uni_library", "ثلاثة كتب", "أربعة عشر"),
    _q("ما مواعيد مكتبة الجامعة المركزية؟", "uni_library", "الثامنة صباحا", "الثامنة مساء"),
    _q("كم غرامة تأخير إعادة الكتاب إلى المكتبة؟", "uni_library", "خمسة جنيهات"),
    _q("كم سنة يمتد برنامج بكالوريوس الذكاء الاصطناعي وكم ساعة معتمدة؟", "uni_ai_program", "أربع سنوات", "ساعة معتمدة"),
    _q("ما مقررات برنامج الذكاء الاصطناعي الجامعي؟", "uni_ai_program", "تعلم الآلة", "رؤية الحاسوب"),
    _q("متى يحرم الطالب من دخول الامتحان بسبب الغياب؟", "uni_exams", "خمسة وعشرين"),
    _q("متى يصدر الإنذار الأكاديمي للطالب؟", "uni_exams", "إنذار أكاديمي", "معدله"),
    # Clinic (10)
    _q("ازاي احجز ميعاد كشف في عيادة النور؟", "clinic_booking", "حجز"),
    _q("ما مواعيد عيادة النور وما رسم الكشف الأول؟", "clinic_booking", "التاسعة", "ثلاثمائة"),
    _q("قبل كم ساعة يجب إلغاء موعد العيادة؟", "clinic_booking", "أربع ساعات"),
    _q("ما أعراض ارتفاع سكر الدم؟", "clinic_diabetes", "العطش", "التبول"),
    _q("كم ساعة يجب الامتناع عن الطعام قبل تحليل سكر الدم الصائم؟", "clinic_diabetes", "ثماني ساعات"),
    _q("كل كم شهر ينصح بمتابعة السكر التراكمي لمريض السكري؟", "clinic_diabetes", "ثلاثة أشهر"),
    _q("متى يعطى تطعيم الحصبة للأطفال؟", "clinic_vaccines", "تسعة أشهر"),
    _q("ماذا تفعل الأم ببطاقة تطعيم الطفل؟", "clinic_vaccines", "بطاقة التطعيم"),
    _q("كل كم شهر ينصح بتنظيف الأسنان وإزالة الجير؟", "clinic_dental", "ستة أشهر"),
    _q("مم تصنع زراعة الأسنان التي تعوض السن المفقود؟", "clinic_dental", "التيتانيوم"),
    # AI (9)
    _q("ما فرط التخصيص في تعلم الآلة؟", "ai_ml", "فرط التخصيص", "تعميم"),
    _q("كيف يعمل التعلم الموجه في تعلم الآلة؟", "ai_ml", "مصنفة"),
    _q("لماذا تقسم البيانات إلى مجموعة تدريب ومجموعة اختبار؟", "ai_ml", "مجموعة اختبار"),
    _q("ما تحديات معالجة اللغة العربية؟", "ai_nlp_arabic", "الصرف", "اللهجات"),
    _q("كيف يساعد التطبيع في معالجة اللغة العربية؟", "ai_nlp_arabic", "التطبيع", "الهمزة"),
    _q("ما الاسترجاع المعزز بالتوليد وكيف تقلل الاستشهادات الهلوسة؟", "ai_rag", "الاستشهادات", "هلوسة"),
    _q("ما دور التضمينات وقواعد بيانات المتجهات في الاسترجاع؟", "ai_rag", "التضمينات", "المتجهات"),
    _q("كيف ينشأ التحيز في نماذج الذكاء الاصطناعي؟", "ai_ethics", "التحيز", "بيانات تدريبه"),
    _q("ما معنى الشفافية في أخلاقيات الذكاء الاصطناعي؟", "ai_ethics", "الشفافية"),
    # History (8)
    _q("كم مجلدا ضمت مكتبة قرطبة الملكية؟", "hist_andalus", "أربعمائة ألف"),
    _q("من بنى مدينة الزهراء قرب قرطبة؟", "hist_andalus", "الزهراء", "الناصر"),
    _q("متى سقطت غرناطة آخر ممالك الأندلس؟", "hist_andalus", "غرناطة"),
    _q("من فك رموز الهيروغليفية وبفضل ماذا؟", "hist_egypt", "شامبليون", "حجر رشيد"),
    _q("بأي خطوط كتب نص حجر رشيد؟", "hist_egypt", "الهيروغليفية", "اليونانية"),
    _q("من أسس مدينة بغداد ومتى؟", "hist_baghdad", "المنصور", "بغداد"),
    _q("من وضع كتاب الجبر والمقابلة؟", "hist_baghdad", "الخوارزمي", "الجبر"),
    _q("ما مفهوم العصبية عند ابن خلدون؟", "hist_ibn_khaldun", "العصبية"),
    _q("أين ألف ابن خلدون مقدمته الشهيرة؟", "hist_ibn_khaldun", "قلعة ابن سلامة"),
    # Unanswerable: correct behaviour is abstention (7)
    EvalQuestion("ما حالة الطقس غدا في مدينة الإسكندرية؟", ()),
    EvalQuestion("كم سعر الذهب اليوم بالجنيه المصري؟", ()),
    EvalQuestion("من فاز في مباراة كرة القدم أمس؟", ()),
    EvalQuestion("ما وصفة عمل كعكة الشوكولاتة في المنزل؟", ()),
    EvalQuestion("كيف أحجز رحلة سياحية إلى سطح القمر؟", ()),
    EvalQuestion("ما أفضل سهم للاستثمار في البورصة هذا الأسبوع؟", ()),
    EvalQuestion("ما قصة الفيلم الجديد المعروض في السينما؟", ()),
)


def evaluate_engine(
    engine: RAGEngine,
    questions: Sequence[EvalQuestion] | None = None,
) -> dict[str, Any]:
    """Measure keyword accuracy, citation precision, abstention, latency.

    * **answer_accuracy** -- answerable questions whose answer contains
      every expected keyword (normalised substring match).
    * **citation_precision** -- cited documents that are expected,
      over all citations emitted for answerable questions.
    * **abstention_correctness** -- abstained exactly when unanswerable.
    * **latency_ms** -- mean / p95 / max wall time per question.
    """
    items = list(questions if questions is not None else EVAL_QUESTIONS)
    if not items:
        raise ValueError("evaluation set must not be empty")
    results: list[dict[str, Any]] = []
    answerable = correct = 0
    citations_total = citations_correct = 0
    abstention_correct = 0
    latencies: list[float] = []
    for item in items:
        started = time.perf_counter()
        answer = engine.ask(item.question)
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)
        abstention_ok = answer.abstained == (not item.answerable)
        abstention_correct += int(abstention_ok)
        keyword_ok: bool | None = None
        if item.answerable:
            answerable += 1
            normalised_answer = normalize_arabic(answer.text)
            keyword_ok = (not answer.abstained) and all(
                normalize_arabic(kw) in normalised_answer
                for kw in item.keywords
            )
            correct += int(keyword_ok)
            for citation in answer.citations:
                citations_total += 1
                citations_correct += int(
                    citation.doc_id in item.expected_doc_ids
                )
        results.append(
            {
                "question": item.question,
                "answerable": item.answerable,
                "abstained": answer.abstained,
                "abstention_ok": abstention_ok,
                "keyword_ok": keyword_ok,
                "cited_doc_ids": answer.cited_doc_ids,
                "expected_doc_ids": list(item.expected_doc_ids),
                "confidence": answer.confidence,
                "latency_ms": round(latency, 3),
            }
        )
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]
    return {
        "questions": len(items),
        "answerable": answerable,
        "unanswerable": len(items) - answerable,
        "answer_accuracy": round(correct / answerable, 4) if answerable else 0.0,
        "correct_answers": correct,
        "citation_precision": (
            round(citations_correct / citations_total, 4)
            if citations_total else 0.0
        ),
        "citations": citations_total,
        "abstention_correctness": round(abstention_correct / len(items), 4),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 3),
            "p95": round(p95, 3),
            "max": round(max(latencies), 3),
        },
        "results": results,
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Arabic RAG over bundled documents (extractive, cited)."
    )
    parser.add_argument("question", nargs="*", help="question to answer")
    parser.add_argument("--eval", action="store_true",
                        help="run the 45-question evaluation set")
    parser.add_argument("--data", default=None,
                        help="path to a .jsonl/.txt/.md corpus")
    parser.add_argument("--strategy", default="sentence",
                        choices=["fixed", "sentence", "paragraph",
                                 "semantic", "recursive"])
    args = parser.parse_args(argv)
    engine = RAGEngine(chunk_strategy=args.strategy)
    if args.data:
        engine.ingest_file(args.data)
    else:
        engine.add_documents(load_bundled_documents())
    if args.eval:
        report = engine.evaluate()
        summary = {k: v for k, v in report.items() if k != "results"}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    question = " ".join(args.question).strip()
    if not question:
        parser.error("provide a question or --eval")
    print(engine.ask(question).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
