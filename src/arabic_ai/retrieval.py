"""Arabic information retrieval from scratch (pure Python stdlib).

* BM25 (Okapi) inverted index with per-term score explanation
* TF-IDF cosine retriever and LSA retriever (from ``embeddings``)
* Exact cosine vector store + random-projection LSH approximate NN
* Hybrid retrieval: reciprocal-rank fusion (RRF) and weighted
  normalised-score fusion, Rocchio pseudo-relevance feedback,
  embedding-based query expansion
* Feature-based reranker (hand-crafted features + logistic regression
  trained by gradient descent on labelled pairs)
* IR metrics: Recall@k, Precision@k, Hit@k, MRR, MAP, nDCG@k
* A labelled Arabic benchmark set built in code (72 documents,
  48 queries with graded relevance) and a benchmark runner that
  reports metrics + latency for BM25 / TF-IDF / LSA / hybrid.
"""
from __future__ import annotations

import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

try:  # package import (normal) with a flat-module fallback for scripts
    from .embeddings import (
        LSAEmbedder, TfidfVectorizer, Word2Vec, cosine, dot, sparse_dot,
        normalize_arabic, normalize_vector, sparse_cosine, tokenize,
    )
except ImportError:  # pragma: no cover
    from embeddings import (  # type: ignore
        LSAEmbedder, TfidfVectorizer, Word2Vec, cosine, dot, sparse_dot,
        normalize_arabic, normalize_vector, sparse_cosine, tokenize,
    )

__all__ = [
    "Document", "SearchResult", "BM25Index", "TfidfRetriever",
    "LSARetriever", "VectorStore", "LSHIndex", "reciprocal_rank_fusion",
    "weighted_score_fusion", "HybridRetriever", "rocchio_expand",
    "expand_query_with_embeddings", "RerankerFeatures", "LinearReranker",
    "recall_at_k", "precision_at_k", "hit_at_k", "reciprocal_rank",
    "average_precision", "ndcg_at_k", "evaluate_rankings",
    "build_benchmark_dataset", "run_benchmark", "format_benchmark_table",
    "make_snippet",
]


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.text}"


@dataclass
class SearchResult:
    doc_id: str
    score: float
    rank: int = 0
    title: str = ""
    snippet: str = ""
    source: str = ""          # which retriever produced it (hybrid debug)
    metadata: dict = field(default_factory=dict)


def _ranked(pairs, docs_by_id, source="", query=""):
    out = []
    for i, (doc_id, score) in enumerate(pairs):
        doc = docs_by_id.get(doc_id)
        out.append(SearchResult(
            doc_id=doc_id, score=float(score), rank=i + 1,
            title=doc.title if doc else "",
            snippet=make_snippet(doc.text, query) if doc and query else "",
            source=source,
            metadata=dict(doc.metadata) if doc else {}))
    return out


def make_snippet(text: str, query: str, width: int = 160) -> str:
    """Window of ``text`` around the first query-term hit."""
    if not text:
        return ""
    terms = set(tokenize(query))
    words = text.split()
    hit = 0
    if terms:
        for i, w in enumerate(normalize_arabic(text).split()):
            if w.strip(".,;:!?()[]\"«»") in terms:
                hit = i
                break
    start = max(0, hit - 8)
    snippet = " ".join(words[start:start + 28])
    if start > 0:
        snippet = "… " + snippet
    if start + 28 < len(words):
        snippet += " …"
    return snippet[:width + 4]


# --------------------------------------------------------------------------
# BM25
# --------------------------------------------------------------------------

class BM25Index:
    """Okapi BM25 over an inverted index.

    score(q,d) = sum_t idf(t) * tf*(k1+1) / (tf + k1*(1-b+b*|d|/avgdl))
    with the Robertson idf  log(1 + (N-df+0.5)/(df+0.5))  (always >= 0).
    Title tokens are repeated ``title_boost`` times (field weighting by
    repetition -- simple and effective).
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75,
                 title_boost: int = 2, remove_stopwords: bool = True,
                 stem: bool = False):
        self.k1, self.b = k1, b
        self.title_boost = title_boost
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.docs: dict[str, Document] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.avgdl = 0.0
        self._total_len = 0

    def _tokens(self, doc: Document) -> list[str]:
        title = tokenize(doc.title, remove_stopwords=self.remove_stopwords,
                         stem=self.stem)
        body = tokenize(doc.text, remove_stopwords=self.remove_stopwords,
                        stem=self.stem)
        return title * self.title_boost + body

    def add(self, doc: Document) -> None:
        if doc.doc_id in self.docs:
            self.remove(doc.doc_id)
        toks = self._tokens(doc)
        self.docs[doc.doc_id] = doc
        self.doc_len[doc.doc_id] = len(toks)
        self._total_len += len(toks)
        for term, tf in Counter(toks).items():
            self.postings[term][doc.doc_id] = tf
        self.avgdl = self._total_len / max(1, len(self.docs))

    def add_many(self, docs) -> "BM25Index":
        for d in docs:
            self.add(d)
        return self

    def remove(self, doc_id: str) -> bool:
        doc = self.docs.pop(doc_id, None)
        if doc is None:
            return False
        self._total_len -= self.doc_len.pop(doc_id, 0)
        for term in set(self._tokens(doc)):
            posting = self.postings.get(term, {})
            posting.pop(doc_id, None)
            if not posting:
                self.postings.pop(term, None)
        self.avgdl = self._total_len / max(1, len(self.docs))
        return True

    def __len__(self) -> int:
        return len(self.docs)

    def idf(self, term: str) -> float:
        df = len(self.postings.get(normalize_arabic(term), {}))
        n = len(self.docs)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5)) if n else 0.0

    def _term_score(self, term: str, doc_id: str,
                    idf: float | None = None) -> float:
        tf = self.postings.get(term, {}).get(doc_id, 0)
        if tf == 0:
            return 0.0
        dl = self.doc_len[doc_id]
        denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
        return (self.idf(term) if idf is None else idf) \
            * tf * (self.k1 + 1) / denom

    def score(self, query: str, doc_id: str) -> float:
        terms = tokenize(query, remove_stopwords=self.remove_stopwords,
                         stem=self.stem)
        return sum(self._term_score(t, doc_id) for t in set(terms))

    def explain(self, query: str, doc_id: str) -> dict[str, float]:
        """Per-term contribution to the BM25 score."""
        terms = tokenize(query, remove_stopwords=self.remove_stopwords,
                         stem=self.stem)
        return {t: self._term_score(t, doc_id) for t in sorted(set(terms))}

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        terms = set(tokenize(query, remove_stopwords=self.remove_stopwords,
                             stem=self.stem))
        candidates: set[str] = set()
        for t in terms:
            candidates.update(self.postings.get(t, {}))
        idfs = {t: self.idf(t) for t in terms}
        scored = [(d, sum(self._term_score(t, d, idfs[t]) for t in terms))
                  for d in candidates]
        scored = [(d, s) for d, s in scored if s > 0]
        scored.sort(key=lambda ds: (-ds[1], ds[0]))
        return _ranked(scored[:k], self.docs, source="bm25", query=query)


# --------------------------------------------------------------------------
# TF-IDF / LSA retrievers
# --------------------------------------------------------------------------

class TfidfRetriever:
    def __init__(self, vectorizer: TfidfVectorizer | None = None):
        self.vectorizer = vectorizer or TfidfVectorizer(
            analyzer="word+char", word_ngram_range=(1, 2),
            char_ngram_range=(3, 5), remove_stopwords=True)
        self.docs: list[Document] = []
        self.doc_vectors: list[dict] = []

    def index(self, docs) -> "TfidfRetriever":
        self.docs = list(docs)
        self.doc_vectors = self.vectorizer.fit_transform(
            [d.full_text for d in self.docs])
        return self

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        q = self.vectorizer.transform_one(query)
        if self.vectorizer.norm == "l2":
            scored = [(self.docs[i].doc_id, sparse_dot(q, v))
                      for i, v in enumerate(self.doc_vectors)]
        else:
            scored = [(self.docs[i].doc_id, sparse_cosine(q, v))
                      for i, v in enumerate(self.doc_vectors)]
        scored = [(d, s) for d, s in scored if s > 0]
        scored.sort(key=lambda ds: (-ds[1], ds[0]))
        return _ranked(scored[:k], {d.doc_id: d for d in self.docs},
                       source="tfidf", query=query)


class LSARetriever:
    def __init__(self, n_components: int = 24, seed: int = 42):
        self.embedder = LSAEmbedder(n_components=n_components, seed=seed)
        self.docs: list[Document] = []

    def index(self, docs) -> "LSARetriever":
        self.docs = list(docs)
        self.embedder.fit([d.full_text for d in self.docs])
        return self

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        pairs = [(self.docs[i].doc_id, s)
                 for i, s in self.embedder.search(query, k=k)]
        return _ranked(pairs, {d.doc_id: d for d in self.docs},
                       source="lsa", query=query)


# --------------------------------------------------------------------------
# Vector store: exact cosine + random-projection LSH
# --------------------------------------------------------------------------

class VectorStore:
    """Exact nearest neighbours by cosine over dense vectors."""

    def __init__(self, dim: int | None = None):
        self.dim = dim
        self.vectors: dict[str, list[float]] = {}
        self.metadata: dict[str, dict] = {}

    def add(self, doc_id: str, vector, metadata: dict | None = None) -> None:
        vec = [float(x) for x in vector]
        if self.dim is None:
            self.dim = len(vec)
        if len(vec) != self.dim:
            raise ValueError(f"dim mismatch: {len(vec)} != {self.dim}")
        self.vectors[doc_id] = normalize_vector(vec)
        self.metadata[doc_id] = dict(metadata or {})

    def add_many(self, items) -> "VectorStore":
        for item in items:
            self.add(*item) if len(item) == 3 else self.add(item[0], item[1])
        return self

    def remove(self, doc_id: str) -> bool:
        self.metadata.pop(doc_id, None)
        return self.vectors.pop(doc_id, None) is not None

    def get(self, doc_id: str):
        v = self.vectors.get(doc_id)
        return list(v) if v is not None else None

    def __len__(self) -> int:
        return len(self.vectors)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.vectors

    def search(self, query, k: int = 10, *,
               filter_fn=None, exclude: str | None = None) -> list[SearchResult]:
        q = normalize_vector([float(x) for x in query])
        scored = []
        for doc_id, vec in self.vectors.items():
            if doc_id == exclude:
                continue
            if filter_fn is not None and not filter_fn(
                    doc_id, self.metadata.get(doc_id, {})):
                continue
            scored.append((doc_id, dot(q, vec)))
        scored.sort(key=lambda ds: (-ds[1], ds[0]))
        return [SearchResult(doc_id=d, score=s, rank=i + 1, source="exact",
                             metadata=dict(self.metadata.get(d, {})))
                for i, (d, s) in enumerate(scored[:k])]

    def most_similar_to_doc(self, doc_id: str, k: int = 10):
        vec = self.vectors.get(doc_id)
        if vec is None:
            return []
        return self.search(vec, k=k, exclude=doc_id)


class LSHIndex:
    """Random-projection (sign) LSH for cosine similarity.

    ``n_tables`` independent hash tables, each keyed by the sign pattern
    of ``n_bits`` random hyperplanes.  Two vectors with cosine theta
    collide in one table with probability (1 - angle/pi)^n_bits.
    Query = union of matching buckets across tables, re-ranked exactly,
    so results are approximate only in *recall*, never in scoring.
    """

    def __init__(self, dim: int, *, n_tables: int = 8, n_bits: int = 10,
                 seed: int = 42):
        self.dim, self.n_tables, self.n_bits = dim, n_tables, n_bits
        rng = random.Random(seed)
        self.planes = [[[rng.gauss(0, 1) for _ in range(dim)]
                        for _ in range(n_bits)] for _ in range(n_tables)]
        self.tables: list[dict[int, list[str]]] = [
            defaultdict(list) for _ in range(n_tables)]
        self.vectors: dict[str, list[float]] = {}
        self.metadata: dict[str, dict] = {}

    def _hash(self, table: int, vec) -> int:
        h = 0
        for bit, plane in enumerate(self.planes[table]):
            if dot(plane, vec) >= 0:
                h |= (1 << bit)
        return h

    def add(self, doc_id: str, vector, metadata: dict | None = None) -> None:
        vec = normalize_vector([float(x) for x in vector])
        if len(vec) != self.dim:
            raise ValueError(f"dim mismatch: {len(vec)} != {self.dim}")
        if doc_id in self.vectors:
            self.remove(doc_id)
        self.vectors[doc_id] = vec
        self.metadata[doc_id] = dict(metadata or {})
        for t in range(self.n_tables):
            self.tables[t][self._hash(t, vec)].append(doc_id)

    def add_many(self, items) -> "LSHIndex":
        for item in items:
            self.add(*item) if len(item) == 3 else self.add(item[0], item[1])
        return self

    def remove(self, doc_id: str) -> bool:
        vec = self.vectors.pop(doc_id, None)
        if vec is None:
            return False
        self.metadata.pop(doc_id, None)
        for t in range(self.n_tables):
            bucket = self.tables[t].get(self._hash(t, vec), [])
            if doc_id in bucket:
                bucket.remove(doc_id)
        return True

    def __len__(self) -> int:
        return len(self.vectors)

    def candidates(self, query) -> set[str]:
        q = normalize_vector([float(x) for x in query])
        out: set[str] = set()
        for t in range(self.n_tables):
            out.update(self.tables[t].get(self._hash(t, q), []))
        return out

    def search(self, query, k: int = 10) -> list[SearchResult]:
        q = normalize_vector([float(x) for x in query])
        cand = self.candidates(q)
        scored = sorted(((d, dot(q, self.vectors[d])) for d in cand),
                        key=lambda ds: (-ds[1], ds[0]))
        return [SearchResult(doc_id=d, score=s, rank=i + 1, source="lsh",
                             metadata=dict(self.metadata.get(d, {})))
                for i, (d, s) in enumerate(scored[:k])]

    def recall_vs_exact(self, queries, k: int = 10) -> float:
        """Mean |LSH top-k ∩ exact top-k| / k over the given queries."""
        if not queries:
            return 0.0
        exact = VectorStore(self.dim)
        exact.vectors = dict(self.vectors)
        total = 0.0
        for q in queries:
            want = {r.doc_id for r in exact.search(q, k=k)}
            got = {r.doc_id for r in self.search(q, k=k)}
            total += len(want & got) / max(1, len(want))
        return total / len(queries)

    def stats(self) -> dict:
        sizes = [len(b) for t in self.tables for b in t.values() if b]
        return {"docs": len(self.vectors), "tables": self.n_tables,
                "bits": self.n_bits, "buckets": len(sizes),
                "avg_bucket": sum(sizes) / len(sizes) if sizes else 0.0,
                "max_bucket": max(sizes) if sizes else 0}


# --------------------------------------------------------------------------
# Fusion + hybrid retrieval
# --------------------------------------------------------------------------

def reciprocal_rank_fusion(rankings, *, k: int = 60,
                           weights=None) -> list[tuple[str, float]]:
    """RRF: score(d) = sum_r w_r / (k + rank_r(d)).  Rank-based, so the
    wildly different score scales of BM25 vs cosine do not matter."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            doc_id = item.doc_id if isinstance(item, SearchResult) else item
            scores[doc_id] += w / (k + rank)
    return sorted(scores.items(), key=lambda ds: (-ds[1], ds[0]))


def weighted_score_fusion(rankings, *, weights=None) -> list[tuple[str, float]]:
    """Min-max normalise each ranking's scores, then weighted sum."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        if not ranking:
            continue
        vals = [r.score for r in ranking]
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        for r in ranking:
            scores[r.doc_id] += w * (r.score - lo) / span
    return sorted(scores.items(), key=lambda ds: (-ds[1], ds[0]))


class HybridRetriever:
    """BM25 + dense (LSA by default) fused with RRF.

    ``alpha`` weights the lexical ranking, ``1-alpha`` the dense one.
    Candidate depth per retriever is ``depth`` before fusion.
    """

    def __init__(self, *, alpha: float = 0.5, depth: int = 30,
                 rrf_k: int = 60, n_components: int = 24,
                 fusion: str = "rrf"):
        self.alpha, self.depth, self.rrf_k = alpha, depth, rrf_k
        self.fusion = fusion
        self.bm25 = BM25Index()
        self.dense = LSARetriever(n_components=n_components)
        self.docs: dict[str, Document] = {}

    def index(self, docs) -> "HybridRetriever":
        docs = list(docs)
        self.docs = {d.doc_id: d for d in docs}
        self.bm25 = BM25Index().add_many(docs)
        self.dense = LSARetriever(
            n_components=self.dense.embedder.n_components).index(docs)
        return self

    def search(self, query: str, k: int = 10) -> list[SearchResult]:
        lexical = self.bm25.search(query, k=self.depth)
        dense = self.dense.search(query, k=self.depth)
        weights = [self.alpha, 1.0 - self.alpha]
        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion([lexical, dense],
                                           k=self.rrf_k, weights=weights)
        else:
            fused = weighted_score_fusion([lexical, dense], weights=weights)
        return _ranked(fused[:k], self.docs, source="hybrid", query=query)

    def search_components(self, query: str, k: int = 10) -> dict:
        """All three rankings, for debugging / error analysis."""
        return {"bm25": self.bm25.search(query, k=k),
                "dense": self.dense.search(query, k=k),
                "hybrid": self.search(query, k=k)}


def rocchio_expand(query_vector: dict, doc_vectors: list[dict], *,
                   alpha: float = 1.0, beta: float = 0.75,
                   top_terms: int = 20) -> dict:
    """Rocchio pseudo-relevance feedback on sparse TF-IDF vectors:
    q' = alpha*q + beta * mean(top docs), pruned to ``top_terms``."""
    out: dict = defaultdict(float)
    for j, w in query_vector.items():
        out[j] += alpha * w
    if doc_vectors:
        for vec in doc_vectors:
            for j, w in vec.items():
                out[j] += beta * w / len(doc_vectors)
    pruned = sorted(((j, w) for j, w in out.items() if w > 0),
                    key=lambda jw: -jw[1])[:top_terms]
    return dict(pruned)


def expand_query_with_embeddings(query: str, model: Word2Vec, *,
                                 per_term: int = 2,
                                 min_similarity: float = 0.3) -> str:
    """Append nearest neighbours of each query term (synonym expansion)."""
    extra: list[str] = []
    for tok in tokenize(query, remove_stopwords=True):
        if tok in model:
            for word, sim in model.most_similar(tok, k=per_term):
                if sim >= min_similarity and word not in extra:
                    extra.append(word)
    return (query + " " + " ".join(extra)).strip()


# --------------------------------------------------------------------------
# Reranker: hand-crafted features + logistic regression
# --------------------------------------------------------------------------

class RerankerFeatures:
    """Feature extraction for a (query, document) pair.

    Features: bm25, tfidf_cosine, title_overlap, term_coverage,
    exact_phrase, proximity (min window covering query terms, inverted),
    doc_length (log, inverted), char_overlap (char 3-gram Jaccard),
    query_term_density, first_position (inverted).
    """

    FEATURE_NAMES = ["bm25", "tfidf_cosine", "title_overlap",
                     "term_coverage", "exact_phrase", "proximity",
                     "doc_length", "char_overlap", "term_density",
                     "first_position"]

    def __init__(self, bm25: BM25Index | None = None,
                 tfidf: TfidfRetriever | None = None):
        self.bm25 = bm25
        self.tfidf = tfidf

    def extract(self, query: str, doc: Document) -> list[float]:
        q_terms = tokenize(query, remove_stopwords=True)
        q_set = set(q_terms)
        title_terms = set(tokenize(doc.title, remove_stopwords=True))
        body_tokens = tokenize(doc.text, remove_stopwords=True)
        body_set = set(body_tokens)
        all_set = title_terms | body_set

        bm25_score = self.bm25.score(query, doc.doc_id) if self.bm25 else 0.0
        tfidf_cos = 0.0
        if self.tfidf is not None and self.tfidf.docs:
            ids = [d.doc_id for d in self.tfidf.docs]
            if doc.doc_id in ids:
                qv = self.tfidf.vectorizer.transform_one(query)
                tfidf_cos = sparse_cosine(
                    qv, self.tfidf.doc_vectors[ids.index(doc.doc_id)])
        title_overlap = (len(q_set & title_terms) / len(q_set)
                         if q_set else 0.0)
        coverage = len(q_set & all_set) / len(q_set) if q_set else 0.0
        phrase = 1.0 if normalize_arabic(query).strip() and \
            normalize_arabic(query).strip() in normalize_arabic(doc.full_text) \
            else 0.0
        # proximity: smallest window covering >=2 distinct query terms
        positions = [i for i, t in enumerate(body_tokens) if t in q_set]
        if len(positions) >= 2 and len(q_set) >= 2:
            best = min(positions[i + 1] - positions[i]
                       for i in range(len(positions) - 1))
            proximity = 1.0 / (1.0 + best)
        elif positions:
            proximity = 0.5
        else:
            proximity = 0.0
        doc_length = 1.0 / (1.0 + math.log1p(len(body_tokens)))
        def char3(s):
            s = normalize_arabic(s).replace(" ", "")
            return {s[i:i + 3] for i in range(len(s) - 2)}
        qc, dc = char3(query), char3(doc.full_text)
        char_overlap = len(qc & dc) / len(qc | dc) if qc | dc else 0.0
        density = (sum(1 for t in body_tokens if t in q_set)
                   / max(1, len(body_tokens)))
        first_pos = (1.0 / (1.0 + positions[0])) if positions else 0.0
        return [bm25_score, tfidf_cos, title_overlap, coverage, phrase,
                proximity, doc_length, char_overlap, density, first_pos]


class LinearReranker:
    """Logistic-regression reranker over ``RerankerFeatures``.

    Train on labelled (query, doc, label) triples with full-batch
    gradient descent + L2; features are standardised with train-set
    mean/std.  ``rerank`` reorders a candidate list by P(relevant).
    """

    def __init__(self, *, lr: float = 0.1, epochs: int = 300,
                 l2: float = 1e-3, seed: int = 42):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.weights: list[float] = []
        self.bias = 0.0
        self.mean_: list[float] = []
        self.std_: list[float] = []
        self.loss_history_: list[float] = []
        self.extractor = RerankerFeatures()

    def _standardise(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mean_, self.std_)]

    def fit_features(self, X: list[list[float]], y: list[int]) -> "LinearReranker":
        if not X:
            raise ValueError("no training data")
        dim = len(X[0])
        self.mean_ = [sum(row[j] for row in X) / len(X) for j in range(dim)]
        self.std_ = []
        for j in range(dim):
            var = sum((row[j] - self.mean_[j]) ** 2 for row in X) / len(X)
            self.std_.append(math.sqrt(var) or 1.0)
        Xs = [self._standardise(row) for row in X]
        rng = random.Random(self.seed)
        self.weights = [rng.gauss(0, 0.01) for _ in range(dim)]
        self.bias = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            grad_w = [0.0] * dim
            grad_b, loss = 0.0, 0.0
            for x, label in zip(Xs, y):
                z = self.bias + sum(w * v for w, v in zip(self.weights, x))
                p = 1.0 / (1.0 + math.exp(-z)) if -35 < z < 35 else \
                    (1.0 if z >= 35 else 0.0)
                err = p - label
                for j in range(dim):
                    grad_w[j] += err * x[j]
                grad_b += err
                loss += -(label * math.log(p + 1e-10)
                          + (1 - label) * math.log(1 - p + 1e-10))
            n = len(Xs)
            for j in range(dim):
                self.weights[j] -= self.lr * (grad_w[j] / n
                                              + self.l2 * self.weights[j])
            self.bias -= self.lr * grad_b / n
            self.loss_history_.append(loss / n)
        return self

    def fit(self, triples, extractor: RerankerFeatures | None = None):
        """triples: iterable of (query, Document, label 0/1)."""
        self.extractor = extractor or self.extractor
        X, y = [], []
        for query, doc, label in triples:
            X.append(self.extractor.extract(query, doc))
            y.append(int(label))
        return self.fit_features(X, y)

    def predict_proba_features(self, x: list[float]) -> float:
        xs = self._standardise(x)
        z = self.bias + sum(w * v for w, v in zip(self.weights, xs))
        return 1.0 / (1.0 + math.exp(-z)) if -35 < z < 35 else \
            (1.0 if z >= 35 else 0.0)

    def score(self, query: str, doc: Document) -> float:
        return self.predict_proba_features(
            self.extractor.extract(query, doc))

    def rerank(self, query: str, results: list[SearchResult],
               docs_by_id: dict[str, Document]) -> list[SearchResult]:
        rescored = []
        for r in results:
            doc = docs_by_id.get(r.doc_id)
            if doc is None:
                continue
            rescored.append(SearchResult(
                doc_id=r.doc_id, score=self.score(query, doc),
                title=r.title, snippet=r.snippet, source="reranked",
                metadata=r.metadata))
        rescored.sort(key=lambda r: (-r.score, r.doc_id))
        for i, r in enumerate(rescored):
            r.rank = i + 1
        return rescored

    def feature_importance(self) -> list[tuple[str, float]]:
        names = RerankerFeatures.FEATURE_NAMES
        pairs = list(zip(names, self.weights))
        return sorted(pairs, key=lambda nw: -abs(nw[1]))


# --------------------------------------------------------------------------
# IR metrics
# --------------------------------------------------------------------------

def _relevant(relevance: dict) -> set:
    return {d for d, g in relevance.items() if g > 0}


def recall_at_k(ranked_ids, relevance: dict, k: int = 10) -> float:
    rel = _relevant(relevance)
    if not rel:
        return 0.0
    return len(set(ranked_ids[:k]) & rel) / len(rel)


def precision_at_k(ranked_ids, relevance: dict, k: int = 10) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked_ids[:k]) & _relevant(relevance)) / k


def hit_at_k(ranked_ids, relevance: dict, k: int = 10) -> float:
    return 1.0 if set(ranked_ids[:k]) & _relevant(relevance) else 0.0


def reciprocal_rank(ranked_ids, relevance: dict) -> float:
    rel = _relevant(relevance)
    for i, d in enumerate(ranked_ids, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def average_precision(ranked_ids, relevance: dict) -> float:
    rel = _relevant(relevance)
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked_ids, start=1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def ndcg_at_k(ranked_ids, relevance: dict, k: int = 10) -> float:
    dcg = sum((2 ** relevance.get(d, 0) - 1) / math.log2(i + 1)
              for i, d in enumerate(ranked_ids[:k], start=1))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1)
               for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def evaluate_rankings(rankings: dict, qrels: dict, *, ks=(1, 3, 5, 10)) -> dict:
    """Mean metrics over queries. rankings/qrels keyed by query id."""
    qids = [q for q in qrels if _relevant(qrels[q])]
    if not qids:
        return {}
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = sum(recall_at_k(rankings.get(q, []),
                                             qrels[q], k) for q in qids) / len(qids)
        out[f"precision@{k}"] = sum(precision_at_k(rankings.get(q, []),
                                                   qrels[q], k) for q in qids) / len(qids)
        out[f"ndcg@{k}"] = sum(ndcg_at_k(rankings.get(q, []),
                                         qrels[q], k) for q in qids) / len(qids)
        out[f"hit@{k}"] = sum(hit_at_k(rankings.get(q, []),
                                       qrels[q], k) for q in qids) / len(qids)
    out["mrr"] = sum(reciprocal_rank(rankings.get(q, []), qrels[q])
                     for q in qids) / len(qids)
    out["map"] = sum(average_precision(rankings.get(q, []), qrels[q])
                     for q in qids) / len(qids)
    out["queries"] = float(len(qids))
    return out


# --------------------------------------------------------------------------
# Labelled Arabic benchmark set (built in code)
# --------------------------------------------------------------------------
# 12 topics x 6 documents = 72 docs; 4 queries per topic = 48 queries.
# Each query lists the in-topic document indices judged relevant with
# grades (2 = highly relevant, 1 = relevant).  Cross-topic documents
# share only generic vocabulary, so a good system should rank the
# judged documents first; synonym-heavy queries (marked in comments)
# are where LSA / hybrid are expected to beat pure lexical matching.

_BENCH_TOPICS = [
    ("ai", [
        ("الشبكات العصبية العميقة", "الشبكات العصبية العميقة تتعلم تمثيلات معقدة من البيانات الضخمة وتستخدم في التعرف على الصور ومعالجة اللغة الطبيعية والترجمة الالية"),
        ("تعلم الالة الخاضع للاشراف", "تعلم الالة الخاضع للاشراف يدرب النموذج على بيانات مصنفة للتنبؤ بالتصنيف والانحدار وتقاس الدقة على بيانات اختبار منفصلة"),
        ("معالجة اللغة العربية", "معالجة اللغة الطبيعية العربية تواجه تحديات الصرف والتشكيل وتعدد اللهجات وتستخدم النماذج اللغوية لفهم النص وتحليله"),
        ("الرؤية الحاسوبية", "الرؤية الحاسوبية تمكن الحاسوب من فهم الصور والفيديو واكتشاف الاجسام وتتبع الحركة باستخدام الشبكات الالتفافية"),
        ("التعلم المعزز", "التعلم المعزز يدرب وكيلا ذكيا على اتخاذ القرارات عبر المكافأة والعقاب ويستخدم في الالعاب والروبوتات والتحكم"),
        ("اخلاقيات الذكاء الاصطناعي", "اخلاقيات الذكاء الاصطناعي تناقش التحيز في البيانات والشفافية والمسؤولية عند اتخاذ النماذج قرارات مؤثرة على البشر"),
    ], [
        ("الشبكات العصبية والتعرف على الصور", {0: 2, 3: 2}),
        ("تدريب نموذج على بيانات مصنفة", {1: 2, 0: 1}),
        ("فهم النص العربي واللهجات", {2: 2, 0: 1}),
        ("وكيل يتعلم بالمكافأة والعقاب", {4: 2}),
    ]),
    ("med", [
        ("ضغط الدم والقلب", "ارتفاع ضغط الدم يجهد القلب والشرايين ويزيد خطر الجلطات وينصح الطبيب بتقليل الملح وممارسة الرياضة وقياس الضغط بانتظام"),
        ("اللقاحات والمناعة", "اللقاح يدرب جهاز المناعة على مقاومة الفيروسات والبكتيريا ويحمي المجتمع من انتشار الاوبئة والعدوى"),
        ("مرض السكري", "مرض السكري يحدث بسبب اضطراب الانسولين وارتفاع سكر الدم ويحتاج المريض الى حمية غذائية ومتابعة دورية للسكر"),
        ("الجراحة بالروبوت", "الجراحة بمساعدة الروبوت تمنح الجراح دقة عالية وشقوقا صغيرة وتقلل النزيف وتسرع تعافي المريض بعد العملية"),
        ("الصحة النفسية", "الصحة النفسية تتأثر بالتوتر والقلق والاكتئاب ويساعد النوم الجيد والعلاج النفسي والدعم الاجتماعي على التعافي"),
        ("التغذية الصحية", "التغذية الصحية المتوازنة بالخضار والفواكه والبروتين تقوي المناعة وتقي من السمنة وامراض القلب والسكري"),
    ], [
        ("ارتفاع ضغط الدم وخطر الجلطات", {0: 2, 5: 1}),
        ("لقاح يحمي من الفيروسات والعدوى", {1: 2}),
        ("الانسولين وارتفاع سكر الدم", {2: 2, 5: 1}),
        ("التوتر والقلق والاكتئاب", {4: 2}),
    ]),
    ("econ", [
        ("التضخم واسعار الفائدة", "التضخم يرفع اسعار السلع ويضعف القوة الشرائية ويرفع البنك المركزي سعر الفائدة لتهدئة الطلب والاسعار"),
        ("سوق الاسهم", "سوق الاسهم يتيح تداول حصص الشركات ويتأثر بارباح الشركات واخبار الاقتصاد وثقة المستثمرين والمضاربة"),
        ("النمو الاقتصادي والبطالة", "النمو الاقتصادي يزيد الانتاج والدخل ويخلق فرص عمل بينما ترتفع البطالة عند تراجع الاستثمار والطلب"),
        ("التجارة الدولية", "التجارة الدولية تربط الدول بالصادرات والواردات وتتأثر بالجمارك وسعر الصرف والاتفاقيات التجارية"),
        ("الموازنة العامة", "الموازنة العامة توازن ايرادات الدولة من الضرائب مع مصروفاتها على الخدمات وقد ينشأ عجز يمول بالاقتراض"),
        ("ريادة الاعمال", "ريادة الاعمال تبني شركات ناشئة مبتكرة تحتاج تمويلا وسوقا وفريقا وتواجه مخاطر الفشل والمنافسة"),
    ], [
        ("البنك المركزي وسعر الفائدة والتضخم", {0: 2}),
        ("تداول اسهم الشركات والمستثمرين", {1: 2}),
        ("البطالة وفرص العمل والنمو", {2: 2}),
        ("الصادرات والواردات والجمارك", {3: 2}),
    ]),
    ("sport", [
        ("كرة القدم والبطولات", "كرة القدم اللعبة الاكثر شعبية ويتنافس الفريق في البطولة على اللقب بعد مباريات قوية واهداف حاسمة"),
        ("التدريب واللياقة", "تدريب اللاعب اليومي يحسن اللياقة والسرعة والقوة ويحتاج غذاء متوازنا ونوما كافيا لتجنب الاصابات"),
        ("الالعاب الاولمبية", "الالعاب الاولمبية تجمع رياضيي العالم في منافسات العدو والسباحة ورفع الاثقال وتمنح الميداليات للفائزين"),
        ("خطة المدرب التكتيكية", "المدرب يضع خطة تكتيكية لدراسة نقاط ضعف الخصم وتوزيع اللاعبين في الملعب والضغط على حامل الكرة"),
        ("السباحة والغوص", "السباحة رياضة مائية تقوي العضلات والقلب ويتعلم السباح تقنيات التنفس والانطلاق من منصة القفز"),
        ("ماراثون الجري", "سباق الماراثون اختبار تحمل طويل يقطع العداء فيه مسافة كبيرة ويحتاج تدريبا متدرجا وترطيبا مستمرا"),
    ], [
        ("مباراة كرة قدم وبطولة واهداف", {0: 2, 3: 1}),
        ("لياقة اللاعب والتدريب اليومي", {1: 2, 5: 1}),
        ("ميداليات الالعاب الاولمبية", {2: 2}),
        ("خطة المدرب ونقاط ضعف الخصم", {3: 2, 0: 1}),
    ]),
    ("hist", [
        ("الحضارة الفرعونية", "الحضارة الفرعونية في مصر القديمة بنت الاهرامات والمعابد وبرعت في الفلك والتحنيط وكتابة الهيروغليفية"),
        ("الامبراطورية الرومانية", "الامبراطورية الرومانية توسعت بالجيوش والقانون وبنت الطرق والقنوات وحكمت البحر المتوسط قرونا طويلة"),
        ("الحضارة الاسلامية والعلم", "ازدهر العلم في الحضارة الاسلامية في الطب والفلك والرياضيات وترجم العلماء كتب اليونان واضافوا اكتشافات جديدة"),
        ("الثورة الفرنسية", "الثورة الفرنسية اسقطت الملكية وغيرت نظام الحكم ورفعت شعارات الحرية والمساواة والعدالة الاجتماعية"),
        ("طريق الحرير", "طريق الحرير ربط الصين باوروبا عبر قوافل التجارة ونقل الحرير والتوابل والافكار بين الحضارات القديمة"),
        ("المخطوطات والاثار", "المؤرخ يدرس المخطوطات والاثار والنقوش لاعادة بناء احداث الماضي وفهم حياة المجتمعات القديمة"),
    ], [
        ("الاهرامات والمعابد في مصر القديمة", {0: 2}),
        ("الجيوش والقانون في روما القديمة", {1: 2}),
        ("علماء الحضارة الاسلامية والرياضيات", {2: 2}),
        ("قوافل التجارة وطريق الحرير", {4: 2}),
    ]),
    ("phys", [
        ("قوانين نيوتن للحركة", "قوانين نيوتن تصف حركة الاجسام والقوة والتسارع وينص القانون الثاني على ان القوة تساوي الكتلة في التسارع"),
        ("النسبية والزمكان", "نظرية النسبية لاينشتاين تربط الزمان والمكان وتصف الجاذبية كانحناء في الزمكان وتتنبأ بتمدد الزمن"),
        ("ميكانيكا الكم", "ميكانيكا الكم تدرس سلوك الجسيمات الصغيرة والالكترونات والفوتونات ومبدأ عدم اليقين والتراكب الكمي"),
        ("الكهرباء والمغناطيسية", "الكهرباء والمغناطيسية وجهان لقوة واحدة وتصف معادلات ماكسويل المجالات الكهرومغناطيسية والموجات والضوء"),
        ("الديناميكا الحرارية", "الديناميكا الحرارية تدرس الحرارة والطاقة والانتروبيا وقوانين انتقال الحرارة في المحركات والثلاجات"),
        ("البصريات والعدسات", "البصريات تدرس انكسار الضوء وانعكاسه في العدسات والمرايا وتطبيقات التلسكوب والمجهر والكاميرا"),
    ], [
        ("القوة والكتلة والتسارع", {0: 2}),
        ("اينشتاين والجاذبية والزمكان", {1: 2}),
        ("الالكترونات والفوتونات وعدم اليقين", {2: 2}),
        ("الحرارة والطاقة والانتروبيا", {4: 2}),
    ]),
    ("chem", [
        ("الجدول الدوري للعناصر", "الجدول الدوري يرتب العناصر الكيميائية حسب العدد الذري ويجمع العناصر المتشابهة في الخصائص في مجموعات"),
        ("الروابط الكيميائية", "الروابط الكيميائية تربط الذرات في الجزيئات ومنها الرابطة التساهمية والايونية وتحدد خصائص المركبات"),
        ("الاحماض والقواعد", "الاحماض والقواعد تتفاعل لتنتج ملحا وماء ويقاس الرقم الهيدروجيني لمعرفة قوة الحمض او القاعدة"),
        ("التفاعلات العضوية", "الكيمياء العضوية تدرس مركبات الكربون والهيدروكربونات وتفاعلاتها في صناعة الادوية والبلاستيك والوقود"),
        ("الاكسدة والاختزال", "تفاعلات الاكسدة والاختزال تنقل الالكترونات بين المواد وتستخدم في البطاريات والخلايا الكهروكيميائية"),
        ("المحاليل والتركيز", "المحلول خليط متجانس من مذاب ومذيب ويحسب التركيز بالمولارية ويؤثر في سرعة التفاعل الكيميائي"),
    ], [
        ("ترتيب العناصر حسب العدد الذري", {0: 2}),
        ("الرابطة التساهمية والايونية", {1: 2}),
        ("الرقم الهيدروجيني والاحماض", {2: 2}),
        ("مركبات الكربون والهيدروكربونات", {3: 2}),
    ]),
    ("geo", [
        ("الانهار والدلتا", "الانهار تحمل المياه والطمي وتكون الدلتا الخصبة عند المصب وتروي الاراضي الزراعية والمدن"),
        ("المناخ والطقس", "المناخ يصف حالة الطقس على المدى الطويل ويتأثر بخطوط العرض والتيارات البحرية والارتفاع عن سطح البحر"),
        ("الغابات المطيرة", "الغابات المطيرة الاستوائية غنية بالتنوع الحيوي وتمتص ثاني اكسيد الكربون وتنتج الاكسجين وتحمي التربة"),
        ("الصحاري والواحات", "الصحراء منطقة جافة قليلة المطر وتقوم الواحات حول الابار والعيون حيث تنمو النخيل والمحاصيل"),
        ("الزلازل والبراكين", "الزلازل تحدث من حركة الصفائح التكتونية وتقاس قوتها بمقياس ريختر بينما تثور البراكين بالحمم والرماد"),
        ("التلوث البيئي", "التلوث البيئي يلوث الهواء والماء والتربة بالنفايات والغازات ويهدد صحة الانسان والكائنات الحية"),
    ], [
        ("النهر والدلتا والطمي", {0: 2}),
        ("الطقس وخطوط العرض والتيارات البحرية", {1: 2}),
        ("التنوع الحيوي في الغابات الاستوائية", {2: 2}),
        ("حركة الصفائح ومقياس ريختر", {4: 2}),
    ]),
    ("lit", [
        ("الشعر الجاهلي", "الشعر الجاهلي صور حياة البادية والفروسية والاطلال في المعلقات الطويلة باوزان وقوافي محكمة"),
        ("الرواية العربية الحديثة", "الرواية العربية الحديثة تعالج قضايا المجتمع والهوية بشخصيات معقدة وسرد متعدد الاصوات والازمنة"),
        ("المسرح والدراما", "المسرح يقدم الحكاية بالحوار والتمثيل امام الجمهور ويعالج الصراع الانساني في التراجيديا والكوميديا"),
        ("النقد الادبي", "النقد الادبي يحلل النصوص والاسلوب والصور البلاغية ويقيم العمل الادبي بمعايير جمالية وفكرية"),
        ("ادب الاطفال", "ادب الاطفال يقدم قصصا مبسطة وخيالا واسعا يعلم القيم واللغة وينمي حب القراءة عند الصغار"),
        ("الخطابة والبلاغة", "البلاغة العربية تدرس التشبيه والاستعارة والكناية وتجعل الخطابة مؤثرة في السامعين بالصور والمعاني"),
    ], [
        ("المعلقات والاطلال والفروسية", {0: 2}),
        ("رواية وشخصيات وسرد وهوية", {1: 2}),
        ("حوار وتمثيل امام الجمهور", {2: 2}),
        ("التشبيه والاستعارة والكناية", {5: 2, 3: 1}),
    ]),
    ("agri", [
        ("الري الحديث", "الري بالتنقيط يوفر الماء ويوصل الرطوبة الى جذور النبات بدقة ويزيد انتاج المحاصيل في الاراضي الجافة"),
        ("التربة والاسمدة", "خصوبة التربة تعتمد على العناصر الغذائية والمادة العضوية وتضاف الاسمدة لتعويض نقص النيتروجين والفوسفور"),
        ("مكافحة الافات", "مكافحة الافات الزراعية تحمي المحصول من الحشرات والامراض بالمبيدات والمكافحة الحيوية والاصناف المقاومة"),
        ("زراعة القمح", "القمح محصول غذائي اساسي يزرع في الشتاء ويحتاج ماء معتدلا وتربة خصبة ويحصد في الربيع"),
        ("البيوت المحمية", "البيوت المحمية تتحكم في الحرارة والرطوبة والضوء لزراعة الخضار طوال العام بانتاجية عالية"),
        ("تربية النحل", "تربية النحل تنتج العسل وتلقح الازهار والمحاصيل وتحتاج خلايا سليمة وحماية من المبيدات والامراض"),
    ], [
        ("الري بالتنقيط وتوفير الماء", {0: 2}),
        ("خصوبة التربة والاسمدة والنيتروجين", {1: 2}),
        ("حماية المحصول من الحشرات والافات", {2: 2}),
        ("النحل والعسل وتلقيح الازهار", {5: 2}),
    ]),
    ("astro", [
        ("الكواكب والمجموعة الشمسية", "المجموعة الشمسية تضم ثمانية كواكب تدور حول الشمس منها الارض والمريخ والمشتري وزحل بحلقاته الجليدية"),
        ("الثقوب السوداء", "الثقب الاسود منطقة جاذبية هائلة تبتلع الضوء والمادة ويتكون من انهيار نجم ضخم في نهاية حياته"),
        ("التلسكوبات الفضائية", "التلسكوب الفضائي يرصد النجوم والمجرات البعيدة دون تشويش الغلاف الجوي ويلتقط صورا للكون المبكر"),
        ("القمر والكسوف", "القمر يدور حول الارض ويسبب المد والجزر ويحدث الكسوف عندما يحجب القمر ضوء الشمس عن الارض"),
        ("المجرات والنجوم", "المجرة تجمع ضخم من النجوم والغاز والغبار ومجرتنا درب التبانة حلزونية تضم مليارات النجوم"),
        ("رحلات الفضاء", "رحلات الفضاء ترسل روادا واقمارا صناعية الى المدار لدراسة الارض والكواكب واختبار تقنيات الصواريخ"),
    ], [
        ("كواكب تدور حول الشمس والمريخ", {0: 2}),
        ("جاذبية هائلة تبتلع الضوء", {1: 2}),
        ("رصد المجرات البعيدة بالتلسكوب", {2: 2, 4: 1}),
        ("الكسوف وحجب ضوء الشمس", {3: 2}),
    ]),
    ("law", [
        ("الدستور والحقوق", "الدستور اعلى قانون في الدولة ينظم سلطات الحكم ويحمي حقوق المواطنين وحرياتهم الاساسية"),
        ("العقود والالتزامات", "العقد اتفاق ملزم بين طرفين ينشئ التزامات متبادلة ويشترط الرضا والمحل المشروع والسبب الصحيح"),
        ("القانون الجنائي", "القانون الجنائي يحدد الجرائم والعقوبات ويحمي المجتمع ويضمن محاكمة عادلة وحق الدفاع للمتهم"),
        ("الملكية الفكرية", "الملكية الفكرية تحمي حقوق المؤلف وبراءات الاختراع والعلامات التجارية من التقليد والاستغلال غير المشروع"),
        ("القضاء والمحاكم", "القضاء المستقل يفصل في المنازعات بين الافراد والدولة وتصدر المحاكم احكاما ملزمة قابلة للطعن"),
        ("قانون العمل", "قانون العمل ينظم علاقة العامل بصاحب العمل والاجور وساعات العمل والاجازات والحماية من الفصل التعسفي"),
    ], [
        ("الدستور وحقوق المواطنين والحريات", {0: 2}),
        ("عقد ملزم والتزامات بين طرفين", {1: 2}),
        ("الجرائم والعقوبات والمحاكمة العادلة", {2: 2, 4: 1}),
        ("براءات الاختراع وحقوق المؤلف", {3: 2}),
    ]),
]


def build_benchmark_dataset():
    """Return (documents, queries, qrels).

    documents: list[Document] (72).  queries: list of dicts
    {qid, text, topic}.  qrels: {qid: {doc_id: grade}} (48 queries).
    """
    documents: list[Document] = []
    queries: list[dict] = []
    qrels: dict[str, dict[str, int]] = {}
    for topic, docs, topic_queries in _BENCH_TOPICS:
        for i, (title, body) in enumerate(docs):
            documents.append(Document(
                doc_id=f"{topic}-{i}", title=title, text=body,
                metadata={"topic": topic}))
        for j, (qtext, rel) in enumerate(topic_queries):
            qid = f"{topic}-q{j}"
            queries.append({"qid": qid, "text": qtext, "topic": topic})
            qrels[qid] = {f"{topic}-{i}": grade for i, grade in rel.items()}
    return documents, queries, qrels


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1,
              max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[idx]


def run_benchmark(*, k: int = 10, lsa_components: int = 24,
                  alpha: float = 0.5, repeats: int = 3) -> dict:
    """Benchmark BM25 vs TF-IDF vs LSA vs hybrid on the labelled set.

    Latency is measured per query over ``repeats`` passes (indexing
    time reported separately).  Returns a plain dict ready to print
    or serialise.
    """
    documents, queries, qrels = build_benchmark_dataset()
    systems = {}
    builders = {
        "BM25": lambda: BM25Index().add_many(documents),
        "TF-IDF": lambda: TfidfRetriever().index(documents),
        "LSA": lambda: LSARetriever(n_components=lsa_components).index(documents),
        "Hybrid(BM25+LSA,RRF)": lambda: HybridRetriever(
            alpha=alpha, n_components=lsa_components).index(documents),
    }
    for name, build in builders.items():
        t0 = time.perf_counter()
        engine = build()
        index_ms = (time.perf_counter() - t0) * 1000.0
        rankings: dict[str, list[str]] = {}
        latencies_ms: list[float] = []
        for _ in range(max(1, repeats)):
            for q in queries:
                t0 = time.perf_counter()
                results = engine.search(q["text"], k=k)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                rankings[q["qid"]] = [r.doc_id for r in results]
        metrics = evaluate_rankings(rankings, qrels, ks=(1, 3, 5, 10))
        systems[name] = {
            "metrics": metrics,
            "index_ms": index_ms,
            "latency_ms_mean": sum(latencies_ms) / len(latencies_ms),
            "latency_ms_p50": _percentile(latencies_ms, 50),
            "latency_ms_p95": _percentile(latencies_ms, 95),
        }
    return {"documents": len(documents), "queries": len(queries),
            "k": k, "systems": systems}


def format_benchmark_table(benchmark: dict) -> str:
    """Markdown table: one row per system."""
    header = ("| System | Recall@5 | Recall@10 | MRR | MAP | nDCG@10 | "
              "Hit@1 | index ms | query ms (mean) | query ms (p95) |")
    sep = "|" + "---|" * 10
    lines = [f"Documents: {benchmark['documents']}  "
             f"Queries: {benchmark['queries']}", "", header, sep]
    for name, data in benchmark["systems"].items():
        m = data["metrics"]
        lines.append(
            f"| {name} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | "
            f"{m['mrr']:.3f} | {m['map']:.3f} | {m['ndcg@10']:.3f} | "
            f"{m['hit@1']:.3f} | {data['index_ms']:.1f} | "
            f"{data['latency_ms_mean']:.3f} | {data['latency_ms_p95']:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - manual benchmark run
    print(format_benchmark_table(run_benchmark()))
