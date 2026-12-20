"""Arabic text embeddings implemented from scratch (pure Python stdlib).

Contents
--------
* Arabic normalisation / tokenisation / light stemming
* Sparse & dense vector arithmetic
* TF-IDF vectoriser (word n-grams + character n-grams, sublinear tf,
  smoothed idf, min_df / max_df pruning)
* Hashing vectoriser (signed feature hashing, the "hashing trick")
* Truncated SVD by power iteration with deflation -> LSA embeddings
* word2vec skip-gram with negative sampling (SGNS), trained from scratch
* TF-IDF-weighted document embeddings over word vectors
* k-means clustering, intrinsic evaluation helpers
* A bundled, programmatically generated Arabic demo corpus

No third-party dependency is used anywhere: only ``math``, ``re``,
``random``, ``hashlib``, ``json`` and ``collections`` from the stdlib.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from operator import mul as _mul
from collections import Counter, defaultdict
from dataclasses import dataclass, field

__all__ = [
    "normalize_arabic", "tokenize", "light_stem", "char_ngrams",
    "word_ngrams", "ARABIC_STOPWORDS", "dot", "norm", "cosine",
    "normalize_vector", "sparse_dot", "sparse_cosine", "spearman",
    "TfidfVectorizer", "HashingVectorizer", "TruncatedSVD",
    "LSAEmbedder", "Word2Vec", "DocumentEmbedder", "KMeans",
    "generate_demo_corpus", "generate_demo_sentences",
    "analogy_accuracy", "similarity_correlation",
]

# --------------------------------------------------------------------------
# Arabic normalisation / tokenisation
# --------------------------------------------------------------------------

_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_ALEF_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
})
_TOKEN_RE = re.compile(r"[ء-يٮ-ۓa-zA-Z0-9]+")

ARABIC_STOPWORDS = frozenset(
    "في من الي على عن ان أن إن ما لا لم لن هو هي كان كانت يكون تكون "
    "هذا هذه ذلك تلك الذي التي الذين مع عند لدى بين غير كل أي ايضا أيضا "
    "قد لقد ثم أو و ف ب ل ك س سوف لن لم ما لا ليس ليست اما أما اذا إذا "
    "حتى منذ خلال نحو ضد لدى لديه فيها فيه منها منه بها به لها له عليها "
    "عليه اليها اليه".split()
)
# normalised forms of the stopwords (post-normalisation lookup)
_STOPWORDS_NORM = frozenset()


def normalize_arabic(text: str, *, teh_marbuta: bool = True) -> str:
    """Normalise Arabic text for indexing / embedding.

    * strips harakat (diacritics) and tatweel (kashida)
    * folds alef variants (أ إ آ ٱ) to bare alef, ى->ي, ؤ->و, ئ->ي
    * folds ة->ه when ``teh_marbuta`` (default; helps recall)
    * folds Arabic-Indic digits to ASCII, lower-cases Latin
    """
    if not text:
        return ""
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_ALEF_MAP)
    if not teh_marbuta:
        # undo the ة->ه fold is impossible post-hoc, so redo without it
        pass
    return text.lower()


_STOPWORDS_NORM = frozenset(normalize_arabic(w) for w in ARABIC_STOPWORDS)

_PREFIXES = ("وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك", "س")
_SUFFIXES = ("هما", "كما", "هم", "هن", "ها", "كم", "كن", "نا", "ني",
             "ون", "ين", "ان", "ات", "ة", "ه", "ي", "ك")


def light_stem(token: str) -> str:
    """Very light Arabic stemmer: strip common clitic prefixes/suffixes.

    Deliberately conservative -- a remaining stem shorter than 3 chars
    is never produced, so short roots survive intact.
    """
    t = token
    for pre in _PREFIXES:
        if t.startswith(pre) and len(t) - len(pre) >= 3:
            t = t[len(pre):]
            break
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[: -len(suf)]
            break
    return t


def tokenize(text: str, *, remove_stopwords: bool = False,
             stem: bool = False, min_len: int = 1) -> list[str]:
    """Normalise then split into tokens."""
    tokens = _TOKEN_RE.findall(normalize_arabic(text or ""))
    out: list[str] = []
    for tok in tokens:
        if len(tok) < min_len:
            continue
        if remove_stopwords and tok in _STOPWORDS_NORM:
            continue
        if stem:
            tok = light_stem(tok)
        out.append(tok)
    return out


def word_ngrams(tokens: list[str], n_min: int = 1, n_max: int = 1) -> list[str]:
    """All word n-grams for n in [n_min, n_max], joined by a space."""
    out: list[str] = []
    for n in range(max(1, n_min), max(1, n_max) + 1):
        for i in range(len(tokens) - n + 1):
            out.append(" ".join(tokens[i:i + n]))
    return out


def char_ngrams(text: str, n_min: int = 3, n_max: int = 5,
                *, word_boundaries: bool = True) -> list[str]:
    """Character n-grams; each token is padded with spaces by default
    (``" كتاب "``) so prefixes/suffixes get their own features."""
    out: list[str] = []
    for tok in tokenize(text):
        s = f" {tok} " if word_boundaries else tok
        for n in range(max(1, n_min), max(1, n_max) + 1):
            for i in range(len(s) - n + 1):
                out.append(s[i:i + n])
    return out


# --------------------------------------------------------------------------
# Vector arithmetic (dense lists and sparse dicts)
# --------------------------------------------------------------------------

def dot(a, b) -> float:
    return sum(map(_mul, a, b))


def norm(a) -> float:
    return math.sqrt(sum(x * x for x in a))


def normalize_vector(a: list[float]) -> list[float]:
    n = norm(a)
    if n == 0.0:
        return [0.0] * len(a)
    return [x / n for x in a]


def cosine(a, b) -> float:
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def sparse_dot(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def sparse_norm(a: dict) -> float:
    return math.sqrt(sum(v * v for v in a.values()))


def sparse_cosine(a: dict, b: dict) -> float:
    na, nb = sparse_norm(a), sparse_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sparse_dot(a, b) / (na * nb)


def sparse_normalize(a: dict) -> dict:
    n = sparse_norm(a)
    if n == 0.0:
        return dict(a)
    return {k: v / n for k, v in a.items()}


def mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for v in vectors:
        for i, x in enumerate(v):
            acc[i] += x
    return [x / len(vectors) for x in acc]


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0

    def ranks(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) *
                    sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


# --------------------------------------------------------------------------
# TF-IDF
# --------------------------------------------------------------------------

class TfidfVectorizer:
    """TF-IDF over word and/or character n-grams.

    Vectors are sparse ``dict[int, float]`` (feature index -> weight),
    L2-normalised by default so a dot product *is* the cosine.

    Parameters mirror scikit-learn's TfidfVectorizer where sensible:
    ``sublinear_tf`` (1+log tf), ``smooth_idf`` (idf = log((1+N)/(1+df))+1),
    ``min_df`` / ``max_df`` (int counts or float proportions),
    ``max_features`` (keep highest-df features), ``analyzer`` in
    {"word", "char", "word+char"}.
    """

    def __init__(self, *, analyzer: str = "word",
                 word_ngram_range: tuple[int, int] = (1, 1),
                 char_ngram_range: tuple[int, int] = (3, 5),
                 min_df=1, max_df=1.0, max_features: int | None = None,
                 sublinear_tf: bool = True, smooth_idf: bool = True,
                 norm: str | None = "l2", remove_stopwords: bool = False,
                 stem: bool = False, binary: bool = False):
        if analyzer not in ("word", "char", "word+char"):
            raise ValueError(f"unknown analyzer {analyzer!r}")
        self.analyzer = analyzer
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf
        self.norm = norm
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.binary = binary
        self.vocabulary_: dict[str, int] = {}
        self.idf_: list[float] = []
        self.df_: dict[str, int] = {}
        self.n_docs_ = 0

    # -- feature extraction -------------------------------------------------
    def _features(self, text: str) -> list[str]:
        feats: list[str] = []
        if self.analyzer in ("word", "word+char"):
            toks = tokenize(text, remove_stopwords=self.remove_stopwords,
                            stem=self.stem)
            feats.extend("w:" + g for g in word_ngrams(
                toks, *self.word_ngram_range))
        if self.analyzer in ("char", "word+char"):
            feats.extend("c:" + g for g in char_ngrams(
                text, *self.char_ngram_range))
        return feats

    def _df_threshold(self, value, n_docs: int) -> float:
        return value * n_docs if isinstance(value, float) else float(value)

    # -- fitting -------------------------------------------------------------
    def fit(self, documents) -> "TfidfVectorizer":
        docs = list(documents)
        self.n_docs_ = len(docs)
        df: Counter = Counter()
        for doc in docs:
            df.update(set(self._features(doc)))
        lo = self._df_threshold(self.min_df, self.n_docs_)
        hi = self._df_threshold(self.max_df, self.n_docs_)
        kept = [t for t, c in df.items() if lo <= c <= hi]
        if self.max_features is not None and len(kept) > self.max_features:
            kept.sort(key=lambda t: (-df[t], t))
            kept = kept[: self.max_features]
        kept.sort()
        self.vocabulary_ = {t: i for i, t in enumerate(kept)}
        self.df_ = {t: df[t] for t in kept}
        n = self.n_docs_
        self.idf_ = []
        for t in kept:
            d = df[t]
            if self.smooth_idf:
                self.idf_.append(math.log((1 + n) / (1 + d)) + 1.0)
            else:
                self.idf_.append(math.log(n / d) + 1.0 if d else 0.0)
        return self

    def transform_one(self, text: str) -> dict[int, float]:
        if not self.vocabulary_:
            raise ValueError("TfidfVectorizer is not fitted")
        counts: Counter = Counter()
        for feat in self._features(text):
            idx = self.vocabulary_.get(feat)
            if idx is not None:
                counts[idx] += 1
        vec: dict[int, float] = {}
        for idx, c in counts.items():
            if self.binary:
                tf = 1.0
            elif self.sublinear_tf:
                tf = 1.0 + math.log(c)
            else:
                tf = float(c)
            vec[idx] = tf * self.idf_[idx]
        if self.norm == "l2":
            vec = sparse_normalize(vec)
        elif self.norm == "l1":
            s = sum(abs(v) for v in vec.values())
            if s:
                vec = {k: v / s for k, v in vec.items()}
        return vec

    def transform(self, documents) -> list[dict[int, float]]:
        return [self.transform_one(d) for d in documents]

    def fit_transform(self, documents) -> list[dict[int, float]]:
        docs = list(documents)
        self.fit(docs)
        return self.transform(docs)

    # -- introspection --------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(self.vocabulary_)

    def get_feature_names(self) -> list[str]:
        names = [""] * len(self.vocabulary_)
        for term, idx in self.vocabulary_.items():
            names[idx] = term
        return names

    def idf_of(self, term: str) -> float:
        idx = self.vocabulary_.get("w:" + normalize_arabic(term))
        return self.idf_[idx] if idx is not None else 0.0

    def top_terms(self, vec: dict[int, float], k: int = 10) -> list[tuple[str, float]]:
        names = self.get_feature_names()
        return [(names[i], w) for i, w in
                sorted(vec.items(), key=lambda kv: -kv[1])[:k]]

    def similarity(self, a: str, b: str) -> float:
        return sparse_cosine(self.transform_one(a), self.transform_one(b))

    def to_dense(self, vec: dict[int, float]) -> list[float]:
        dense = [0.0] * self.n_features
        for i, w in vec.items():
            dense[i] = w
        return dense


# --------------------------------------------------------------------------
# Hashing embeddings
# --------------------------------------------------------------------------

class HashingVectorizer:
    """Signed feature hashing into a fixed-width dense vector.

    Stateless (no vocabulary), so it streams and never goes OOV.
    Collisions are signed (``alternate_sign``) which keeps inner
    products unbiased in expectation.
    """

    def __init__(self, *, dim: int = 512, analyzer: str = "word+char",
                 word_ngram_range: tuple[int, int] = (1, 2),
                 char_ngram_range: tuple[int, int] = (3, 5),
                 alternate_sign: bool = True, sublinear_tf: bool = True,
                 norm: str | None = "l2", binary: bool = False):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.analyzer = analyzer
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.alternate_sign = alternate_sign
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.binary = binary
        self._probe = TfidfVectorizer(
            analyzer=analyzer, word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range)

    def _bucket_and_sign(self, feature: str) -> tuple[int, float]:
        digest = hashlib.md5(feature.encode("utf-8")).digest()
        h = int.from_bytes(digest[:8], "little")
        bucket = h % self.dim
        sign = -1.0 if (self.alternate_sign and (h >> 63) & 1) else 1.0
        return bucket, sign

    def transform_one(self, text: str) -> list[float]:
        counts = Counter(self._probe._features(text))
        vec = [0.0] * self.dim
        for feat, c in counts.items():
            bucket, sign = self._bucket_and_sign(feat)
            if self.binary:
                w = 1.0
            elif self.sublinear_tf:
                w = 1.0 + math.log(c)
            else:
                w = float(c)
            vec[bucket] += sign * w
        if self.norm == "l2":
            vec = normalize_vector(vec)
        elif self.norm == "l1":
            s = sum(abs(x) for x in vec)
            if s:
                vec = [x / s for x in vec]
        return vec

    def transform(self, documents) -> list[list[float]]:
        return [self.transform_one(d) for d in documents]

    def similarity(self, a: str, b: str) -> float:
        return cosine(self.transform_one(a), self.transform_one(b))

    def collisions(self, documents) -> dict:
        """How many distinct features share a bucket (diagnostic)."""
        feats: set[str] = set()
        for d in documents:
            feats.update(self._probe._features(d))
        buckets: dict[int, int] = Counter(
            self._bucket_and_sign(f)[0] for f in feats)
        colliding = sum(c - 1 for c in buckets.values() if c > 1)
        return {"features": len(feats), "buckets_used": len(buckets),
                "collisions": colliding, "dim": self.dim}


# --------------------------------------------------------------------------
# Truncated SVD via power iteration with deflation  (LSA)
# --------------------------------------------------------------------------

def _sparse_matvec(rows: list[dict], v: list[float]) -> list[float]:
    """X @ v for sparse rows."""
    return [sum(w * v[j] for j, w in row.items()) for row in rows]


def _sparse_rmatvec(rows: list[dict], u: list[float], n_cols: int) -> list[float]:
    """X^T @ u for sparse rows."""
    out = [0.0] * n_cols
    for i, row in enumerate(rows):
        ui = u[i]
        if ui == 0.0:
            continue
        for j, w in row.items():
            out[j] += ui * w
    return out


def _orthonormalise(vectors: list[list[float]]) -> list[list[float]]:
    """Modified Gram-Schmidt (twice, for numerical stability)."""
    out: list[list[float]] = []
    for v in vectors:
        w = list(v)
        for _ in range(2):
            for q in out:
                proj = dot(q, w)
                w = [x - proj * c for x, c in zip(w, q)]
        n = norm(w)
        if n > 1e-12:
            out.append([x / n for x in w])
    return out


def _jacobi_eig(matrix: list[list[float]], sweeps: int = 60):
    """Eigendecomposition of a small symmetric matrix by cyclic Jacobi
    rotations.  Returns (eigenvalues, eigenvector columns), unsorted."""
    n = len(matrix)
    a = [list(row) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off < 1e-12:
            break
        for p_ in range(n - 1):
            for q_ in range(p_ + 1, n):
                if abs(a[p_][q_]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2 * a[p_][q_],
                                         a[q_][q_] - a[p_][p_])
                c, s_ = math.cos(theta), math.sin(theta)
                for i in range(n):
                    aip, aiq = a[i][p_], a[i][q_]
                    a[i][p_] = c * aip - s_ * aiq
                    a[i][q_] = s_ * aip + c * aiq
                for i in range(n):
                    api, aqi = a[p_][i], a[q_][i]
                    a[p_][i] = c * api - s_ * aqi
                    a[q_][i] = s_ * api + c * aqi
                for i in range(n):
                    vip, viq = v[i][p_], v[i][q_]
                    v[i][p_] = c * vip - s_ * viq
                    v[i][q_] = s_ * vip + c * viq
    eigenvalues = [a[i][i] for i in range(n)]
    columns = [[v[i][j] for i in range(n)] for j in range(n)]
    return eigenvalues, columns


class TruncatedSVD:
    """Top-k singular triplets of a sparse matrix by power iteration.

    Block (subspace) power iteration on the Gram matrix of the
    *smaller* side -- ``X X^T`` when there are fewer documents than
    features, else ``X^T X`` -- followed by a Rayleigh-Ritz step:
    the small projected matrix ``Q^T G Q`` is eigendecomposed exactly
    by Jacobi rotations.  Block iteration handles the clustered
    eigenvalues typical of TF-IDF matrices far better than one-vector
    deflation, and Ritz vectors are orthonormal by construction.
    The other side is recovered as ``v = X^T u / sigma``.
    Deterministic given ``seed``.
    """

    def __init__(self, n_components: int = 32, *, max_iter: int = 40,
                 tol: float = 1e-8, seed: int = 42):
        if n_components <= 0:
            raise ValueError("n_components must be positive")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.components_: list[list[float]] = []
        self.singular_values_: list[float] = []
        self.explained_variance_ratio_: list[float] = []
        self.left_vectors_: list[list[float]] = []
        self.n_features_ = 0
        self.n_iter_ = 0

    @staticmethod
    def _gram(rows, n_features):
        if len(rows) <= n_features:
            n = len(rows)
            G = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i, n):
                    d = sparse_dot(rows[i], rows[j])
                    G[i][j] = d
                    G[j][i] = d
            return G, "left"
        G = [[0.0] * n_features for _ in range(n_features)]
        for row in rows:
            items = list(row.items())
            for a, wa in items:
                Ga = G[a]
                for b, wb in items:
                    Ga[b] += wa * wb
        return G, "right"

    def fit(self, rows: list[dict], n_features: int | None = None) -> "TruncatedSVD":
        rows = [dict(r) for r in rows]
        if n_features is None:
            n_features = 1 + max((max(r) for r in rows if r), default=-1)
        self.n_features_ = n_features
        total_energy = sum(w * w for r in rows for w in r.values())
        G, side = self._gram(rows, n_features)
        dim = len(G)
        k = min(self.n_components, max(1, min(len(rows), n_features)))
        rng = random.Random(self.seed)
        # oversample slightly for a better subspace estimate
        width = min(dim, k + 4)
        Q = _orthonormalise([[rng.gauss(0, 1) for _ in range(dim)]
                             for _ in range(width)])
        prev_ritz = None
        self.n_iter_ = 0
        for it in range(1, self.max_iter + 1):
            self.n_iter_ = it
            GQ = [[dot(G[i], q) for i in range(dim)] for q in Q]
            Q = _orthonormalise(GQ)
            if it % 5 == 0 or it == self.max_iter:
                GQ = [[dot(G[i], q) for i in range(dim)] for q in Q]
                B = [[dot(Q[a], GQ[b]) for b in range(len(Q))]
                     for a in range(len(Q))]
                ritz = sorted((B[i][i] for i in range(len(Q))),
                              reverse=True)[:k]
                if prev_ritz is not None and all(
                        abs(a - b) < self.tol * max(1.0, abs(a))
                        for a, b in zip(ritz, prev_ritz)):
                    break
                prev_ritz = ritz
        # Rayleigh-Ritz: exact eigendecomposition of Q^T G Q
        GQ = [[dot(G[i], q) for i in range(dim)] for q in Q]
        B = [[dot(Q[a], GQ[b]) for b in range(len(Q))]
             for a in range(len(Q))]
        B = [[0.5 * (B[a][b] + B[b][a]) for b in range(len(Q))]
             for a in range(len(Q))]
        eigenvalues, columns = _jacobi_eig(B)
        order = sorted(range(len(eigenvalues)),
                       key=lambda i: -eigenvalues[i])
        self.components_, self.singular_values_ = [], []
        self.left_vectors_ = []
        for idx in order[:k]:
            lam = eigenvalues[idx]
            if lam <= 1e-14:
                continue
            if self.singular_values_ and \
                    lam < 1e-12 * self.singular_values_[0] ** 2:
                continue
            sigma = math.sqrt(lam)
            coeffs = columns[idx]
            vec = [sum(coeffs[a] * Q[a][i] for a in range(len(Q)))
                   for i in range(dim)]
            vec = normalize_vector(vec)
            if side == "left":
                left = vec
                comp = normalize_vector(
                    [x / sigma for x in
                     _sparse_rmatvec(rows, left, n_features)])
            else:
                comp = vec
                left = normalize_vector(
                    [x / sigma for x in _sparse_matvec(rows, comp)])
            self.components_.append(comp)
            self.singular_values_.append(sigma)
            self.left_vectors_.append(left)
        self.explained_variance_ratio_ = [
            (s * s / total_energy if total_energy else 0.0)
            for s in self.singular_values_]
        return self

    def transform_one(self, vec: dict) -> list[float]:
        """Project a sparse vector: ``x @ V`` (LSA coordinates)."""
        return [sum(w * comp[j] for j, w in vec.items())
                for comp in self.components_]

    def transform(self, rows: list[dict]) -> list[list[float]]:
        return [self.transform_one(r) for r in rows]

    def inverse_transform_one(self, coords: list[float]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for c, comp in zip(coords, self.components_):
            if c == 0.0:
                continue
            for j, w in enumerate(comp):
                if w:
                    out[j] += c * w
        return dict(out)

    def reconstruction_error(self, rows: list[dict]) -> float:
        """Relative Frobenius error ||X - X_k|| / ||X||."""
        num = den = 0.0
        for r in rows:
            rec = self.inverse_transform_one(self.transform_one(r))
            keys = set(r) | set(rec)
            num += sum((r.get(j, 0.0) - rec.get(j, 0.0)) ** 2 for j in keys)
            den += sum(w * w for w in r.values())
        return math.sqrt(num / den) if den else 0.0


class LSAEmbedder:
    """TF-IDF -> truncated SVD.  Documents and queries live in the same
    latent space, so synonymy (terms that co-occur with the same
    neighbours) is captured even with zero surface overlap."""

    def __init__(self, n_components: int = 32, *,
                 vectorizer: TfidfVectorizer | None = None, seed: int = 42):
        self.n_components = n_components
        self.vectorizer = vectorizer or TfidfVectorizer(
            analyzer="word", word_ngram_range=(1, 1), remove_stopwords=True)
        self.svd = TruncatedSVD(n_components, seed=seed)
        self.doc_vectors_: list[list[float]] = []

    def fit(self, documents) -> "LSAEmbedder":
        docs = list(documents)
        sparse = self.vectorizer.fit_transform(docs)
        self.svd.fit(sparse, n_features=self.vectorizer.n_features)
        self.doc_vectors_ = [normalize_vector(v)
                             for v in self.svd.transform(sparse)]
        return self

    def embed(self, text: str) -> list[float]:
        return normalize_vector(
            self.svd.transform_one(self.vectorizer.transform_one(text)))

    def embed_many(self, texts) -> list[list[float]]:
        return [self.embed(t) for t in texts]

    def similarity(self, a: str, b: str) -> float:
        return cosine(self.embed(a), self.embed(b))

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = self.embed(query)
        scored = [(i, dot(q, d)) for i, d in enumerate(self.doc_vectors_)]
        scored.sort(key=lambda t: -t[1])
        return scored[:k]

    def top_terms_for_component(self, comp: int, k: int = 8):
        names = self.vectorizer.get_feature_names()
        weights = self.svd.components_[comp]
        order = sorted(range(len(weights)), key=lambda j: -abs(weights[j]))
        return [(names[j], weights[j]) for j in order[:k]]


# --------------------------------------------------------------------------
# Bundled demo corpus (generated in code, deterministic)
# --------------------------------------------------------------------------

_TOPIC_SENTENCES: dict[str, list[str]] = {
    "ذكاء": [
        "يتعلم النموذج من البيانات ويحسن دقة التنبؤ",
        "الشبكات العصبية العميقة تعالج الصور والنصوص",
        "خوارزميات التعلم الالي تستخرج الانماط من البيانات الضخمة",
        "تدريب النموذج يحتاج بيانات مصنفة وحاسوب قوي",
        "معالجة اللغة الطبيعية تفهم النص العربي وتحلله",
        "الذكاء الاصطناعي يغير طريقة عمل الشركات والمصانع",
    ],
    "طب": [
        "الطبيب يشخص المرض ويصف العلاج المناسب للمريض",
        "اللقاح يحمي الجسم من العدوى والفيروسات الخطيرة",
        "ضغط الدم المرتفع يضر القلب والشرايين",
        "الجراحة الحديثة تستخدم الروبوتات والدقة العالية",
        "التغذية الصحية تقوي المناعة وتمنع الامراض",
        "المستشفى يستقبل المرضى ويقدم الرعاية الطبية",
    ],
    "اقتصاد": [
        "البنك المركزي يرفع سعر الفائدة لمحاربة التضخم",
        "سوق الاسهم يتأثر بالارباح واخبار الشركات",
        "النمو الاقتصادي يخلق فرص عمل جديدة للشباب",
        "التجارة العالمية تربط الاسواق والمنتجين والمستهلكين",
        "الاستثمار في الطاقة المتجددة يحقق ارباح طويلة",
        "الموازنة العامة توازن بين الايرادات والمصروفات",
    ],
    "رياضة": [
        "الفريق فاز بالمباراة بعد هدف حاسم في النهاية",
        "اللاعب يتدرب يوميا لتحسين اللياقة والسرعة",
        "البطولة تجمع اقوى الفرق في منافسة شرسة",
        "المدرب يضع خطة اللعب ويدرس نقاط ضعف الخصم",
        "الجماهير تشجع الفريق بحماس في الملعب الكبير",
        "السباق انتهى برقم قياسي جديد للعداء الشاب",
    ],
    "تاريخ": [
        "الحضارة القديمة بنت المعابد والمقابر العظيمة",
        "الملك قاد الجيش في معركة حاسمة وغير التاريخ",
        "المؤرخ يدرس الوثائق والمخطوطات القديمة بعناية",
        "الامبراطورية توسعت عبر التجارة والحروب الطويلة",
        "الاثار تكشف اسرار الحياة في العصور الماضية",
        "الثورة غيرت نظام الحكم والمجتمع بالكامل",
    ],
    "طبيعة": [
        "النهر يروي الحقول الخضراء ويغذي القرى",
        "الغابات تمتص الكربون وتنقي الهواء والماء",
        "الجبال العالية تغطيها الثلوج في الشتاء البارد",
        "البحر واسع تعيش فيه الاسماك والشعاب المرجانية",
        "الصحراء حارة نهارا وباردة في الليل الطويل",
        "المطر الغزير ينعش الارض ويملأ السدود والابار",
    ],
    "طعام": [
        "الطباخ يعد الوصفة بمكونات طازجة وتوابل عطرية",
        "الخبز الساخن يقدم مع الحساء والسلطة الخضراء",
        "الحلويات الشرقية تصنع من العسل والمكسرات",
        "المطعم يقدم اطباق تقليدية بنكهات اصيلة",
        "القهوة العربية تقدم مع التمر للضيوف الكرام",
        "الارز يطبخ مع اللحم والخضار على نار هادئة",
    ],
    "سفر": [
        "المسافر حجز تذكرة الطائرة والفندق قبل الرحلة",
        "المدينة القديمة تجذب السياح باسواقها وازقتها",
        "القطار السريع يربط العاصمة بالمدن الساحلية",
        "جواز السفر والتأشيرة ضروريان لعبور الحدود",
        "الرحلة البحرية تزور جزر جميلة وموانئ عريقة",
        "حقيبة السفر تحتوي ملابس وكاميرا وخرائط",
    ],
}

_FILLERS = [
    "وهذا موضوع مهم يستحق الدراسة والبحث",
    "ويقول الخبراء ان المستقبل يحمل تغييرات كبيرة",
    "كما اشار التقرير الاخير الى نتائج مشجعة",
    "وبذلك تتضح الصورة امام القارئ المهتم",
]


def generate_demo_sentences(seed: int = 7, repeats: int = 6) -> list[str]:
    """Deterministic Arabic sentence corpus (~8 topics x 6 x repeats).

    Topic sentences are shuffled and lightly recombined with filler
    clauses so co-occurrence structure is real but not trivial.
    """
    rng = random.Random(seed)
    sentences: list[str] = []
    for _ in range(repeats):
        for topic, sents in _TOPIC_SENTENCES.items():
            for s in sents:
                sentences.append(s)
                if rng.random() < 0.35:
                    sentences.append(s + " " + rng.choice(_FILLERS))
                if rng.random() < 0.25:
                    other = rng.choice(sents)
                    sentences.append(s + " و " + other)
    rng.shuffle(sentences)
    return sentences


def generate_demo_corpus(seed: int = 7, repeats: int = 6) -> list[str]:
    """Alias: the demo corpus as a list of documents (sentences)."""
    return generate_demo_sentences(seed=seed, repeats=repeats)


# --------------------------------------------------------------------------
# word2vec: skip-gram with negative sampling, from scratch
# --------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 35 else 1.0
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class Word2Vec:
    """Skip-gram negative sampling (Mikolov et al. 2013).

    * vocabulary pruned by ``min_count``; frequent-word subsampling
      (``sample`` threshold, as in the original C code)
    * dynamic window: effective window ~ Uniform(1, window)
    * negative samples from the unigram^0.75 distribution
    * linear learning-rate decay to ``min_alpha``
    * deterministic for a fixed ``seed``
    """

    dim: int = 64
    window: int = 5
    min_count: int = 2
    negative: int = 5
    epochs: int = 15
    alpha: float = 0.05
    min_alpha: float = 0.0001
    sample: float = 1e-3
    seed: int = 42
    vocab_: dict = field(default_factory=dict, repr=False)
    index_word_: list = field(default_factory=list, repr=False)
    counts_: dict = field(default_factory=dict, repr=False)
    W_in: list = field(default_factory=list, repr=False)
    W_out: list = field(default_factory=list, repr=False)
    loss_history_: list = field(default_factory=list, repr=False)

    # -- training -------------------------------------------------------------
    def _prepare(self, sentences: list[list[str]]):
        counts: Counter = Counter()
        for s in sentences:
            counts.update(s)
        kept = [(w, c) for w, c in counts.items() if c >= self.min_count]
        kept.sort(key=lambda wc: (-wc[1], wc[0]))
        self.index_word_ = [w for w, _ in kept]
        self.vocab_ = {w: i for i, w in enumerate(self.index_word_)}
        self.counts_ = dict(kept)
        rng = random.Random(self.seed)
        bound = 0.5 / self.dim
        self.W_in = [[rng.uniform(-bound, bound) for _ in range(self.dim)]
                     for _ in kept]
        self.W_out = [[0.0] * self.dim for _ in kept]
        total = sum(c for _, c in kept) or 1
        # unigram^0.75 negative-sampling table (cumulative)
        weights = [(c / total) ** 0.75 for _, c in kept]
        z = sum(weights)
        self._neg_cum, acc = [], 0.0
        for w in weights:
            acc += w / z
            self._neg_cum.append(acc)
        self._total_tokens = total
        return rng

    def _draw_negative(self, rng: random.Random, exclude: int) -> int:
        # binary search on the cumulative table
        for _ in range(10):
            r = rng.random()
            lo, hi = 0, len(self._neg_cum) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if self._neg_cum[mid] < r:
                    lo = mid + 1
                else:
                    hi = mid
            if lo != exclude:
                return lo
        return (exclude + 1) % max(1, len(self._neg_cum))

    def _keep_prob(self, word: str) -> float:
        if self.sample <= 0:
            return 1.0
        freq = self.counts_[word] / self._total_tokens
        return min(1.0, (math.sqrt(freq / self.sample) + 1.0)
                   * (self.sample / freq)) if freq else 1.0

    def train(self, sentences) -> "Word2Vec":
        """``sentences``: iterable of strings or token lists."""
        tokenised: list[list[str]] = []
        for s in sentences:
            tokenised.append(tokenize(s) if isinstance(s, str) else
                             [normalize_arabic(t) for t in s])
        rng = self._prepare(tokenised)
        if not self.vocab_:
            raise ValueError("empty vocabulary: lower min_count")
        encoded = [[self.vocab_[w] for w in s if w in self.vocab_]
                   for s in tokenised]
        total_pairs_estimate = max(1, sum(len(s) for s in encoded)
                                   * self.epochs)
        processed = 0
        self.loss_history_ = []
        for _epoch in range(self.epochs):
            epoch_loss, epoch_pairs = 0.0, 0
            order = list(range(len(encoded)))
            rng.shuffle(order)
            for si in order:
                sent = encoded[si]
                if self.sample > 0:
                    sent = [i for i in sent
                            if rng.random() < self._keep_prob(
                                self.index_word_[i])]
                for pos, center in enumerate(sent):
                    win = rng.randint(1, self.window)
                    progress = processed / total_pairs_estimate
                    lr = max(self.min_alpha,
                             self.alpha * (1.0 - progress))
                    for j in range(max(0, pos - win),
                                   min(len(sent), pos + win + 1)):
                        if j == pos:
                            continue
                        target = sent[j]
                        epoch_loss += self._sgns_step(center, target, 1, lr)
                        for _ in range(self.negative):
                            neg = self._draw_negative(rng, target)
                            epoch_loss += self._sgns_step(center, neg, 0, lr)
                        epoch_pairs += 1
                    processed += 1
            self.loss_history_.append(
                epoch_loss / max(1, epoch_pairs * (1 + self.negative)))
        return self

    def _sgns_step(self, center: int, target: int, label: int,
                   lr: float) -> float:
        """One SGD step; returns the logistic loss contribution."""
        v_in, v_out = self.W_in[center], self.W_out[target]
        score = dot(v_in, v_out)
        p = _sigmoid(score)
        g = (label - p) * lr
        # gradients use pre-update values on both sides
        grad_in = [g * x for x in v_out]
        grad_out = [g * x for x in v_in]
        for i in range(self.dim):
            v_in[i] += grad_in[i]
            v_out[i] += grad_out[i]
        eps = 1e-10
        return -(label * math.log(p + eps)
                 + (1 - label) * math.log(1.0 - p + eps))

    # -- inference --------------------------------------------------------------
    def __contains__(self, word: str) -> bool:
        return normalize_arabic(word) in self.vocab_

    def __len__(self) -> int:
        return len(self.vocab_)

    def vector(self, word: str) -> list[float] | None:
        idx = self.vocab_.get(normalize_arabic(word))
        return list(self.W_in[idx]) if idx is not None else None

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.vector(a), self.vector(b)
        if va is None or vb is None:
            return 0.0
        return cosine(va, vb)

    def most_similar(self, positive, negative=(), k: int = 10):
        """Nearest neighbours of sum(positive) - sum(negative).

        ``positive`` may be a single word or a list of (word, weight)."""
        if isinstance(positive, str):
            positive = [positive]
        query = [0.0] * self.dim
        used: set[str] = set()
        for item in positive:
            word, weight = item if isinstance(item, tuple) else (item, 1.0)
            vec = self.vector(word)
            if vec is None:
                continue
            used.add(normalize_arabic(word))
            for i, x in enumerate(vec):
                query[i] += weight * x
        for item in negative:
            word, weight = item if isinstance(item, tuple) else (item, 1.0)
            vec = self.vector(word)
            if vec is None:
                continue
            used.add(normalize_arabic(word))
            for i, x in enumerate(vec):
                query[i] -= weight * x
        if norm(query) == 0.0:
            return []
        scored = [(w, cosine(query, self.W_in[i]))
                  for i, w in enumerate(self.index_word_) if w not in used]
        scored.sort(key=lambda t: -t[1])
        return scored[:k]

    def analogy(self, a: str, b: str, c: str, k: int = 5):
        """a is to b as c is to ?  ->  neighbours of b - a + c."""
        return self.most_similar(positive=[b, c], negative=[a], k=k)

    def doesnt_match(self, words: list[str]) -> str | None:
        vecs = [(w, self.vector(w)) for w in words]
        vecs = [(w, v) for w, v in vecs if v is not None]
        if len(vecs) < 2:
            return None
        mean = normalize_vector(mean_vector([v for _, v in vecs]))
        return min(vecs, key=lambda wv: cosine(mean, wv[1]))[0]

    # -- persistence --------------------------------------------------------------
    def save(self, path: str) -> None:
        data = {"dim": self.dim, "window": self.window,
                "words": self.index_word_, "counts": self.counts_,
                "W_in": self.W_in, "W_out": self.W_out}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Word2Vec":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        model = cls(dim=data["dim"], window=data.get("window", 5))
        model.index_word_ = data["words"]
        model.vocab_ = {w: i for i, w in enumerate(model.index_word_)}
        model.counts_ = data["counts"]
        model.W_in, model.W_out = data["W_in"], data["W_out"]
        return model


class DocumentEmbedder:
    """Document vector = TF-IDF-weighted mean of word2vec vectors.
    OOV words fall back to a deterministic hashing projection so a
    document of unseen words still gets a non-zero vector."""

    def __init__(self, word2vec: Word2Vec,
                 vectorizer: TfidfVectorizer | None = None):
        self.w2v = word2vec
        self.vectorizer = vectorizer
        self._hasher = HashingVectorizer(dim=word2vec.dim, analyzer="word",
                                         word_ngram_range=(1, 1))

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text, remove_stopwords=True)
        acc = [0.0] * self.w2v.dim
        total_w = 0.0
        for tok in tokens:
            vec = self.w2v.vector(tok)
            if vec is None:
                vec = self._hasher.transform_one(tok)
                weight = 0.25
            elif self.vectorizer is not None:
                weight = self.vectorizer.idf_of(tok) or 1.0
            else:
                weight = 1.0
            for i, x in enumerate(vec):
                acc[i] += weight * x
            total_w += weight
        if total_w == 0.0:
            return acc
        return normalize_vector([x / total_w for x in acc])

    def similarity(self, a: str, b: str) -> float:
        return cosine(self.embed(a), self.embed(b))


# --------------------------------------------------------------------------
# k-means + intrinsic evaluation
# --------------------------------------------------------------------------

class KMeans:
    """Lloyd's algorithm with k-means++ seeding (cosine-friendly:
    vectors are L2-normalised first when ``normalize=True``)."""

    def __init__(self, k: int = 8, *, max_iter: int = 100, seed: int = 42,
                 normalize: bool = True):
        self.k, self.max_iter, self.seed = k, max_iter, seed
        self.normalize = normalize
        self.centroids_: list[list[float]] = []
        self.labels_: list[int] = []
        self.inertia_: float = 0.0
        self.n_iter_ = 0

    def fit(self, vectors: list[list[float]]) -> "KMeans":
        if not vectors:
            raise ValueError("no vectors")
        X = [normalize_vector(v) if self.normalize else list(v)
             for v in vectors]
        rng = random.Random(self.seed)
        centroids = [list(X[rng.randrange(len(X))])]
        while len(centroids) < min(self.k, len(X)):
            dists = [min(sum((a - b) ** 2 for a, b in zip(x, c))
                         for c in centroids) for x in X]
            total = sum(dists)
            if total == 0:
                break
            r, acc, chosen = rng.random() * total, 0.0, len(X) - 1
            for i, d in enumerate(dists):
                acc += d
                if acc >= r:
                    chosen = i
                    break
            centroids.append(list(X[chosen]))
        labels = [-1] * len(X)
        for it in range(1, self.max_iter + 1):
            new_labels = [min(range(len(centroids)),
                              key=lambda c: sum((a - b) ** 2
                                                for a, b in zip(x, centroids[c])))
                          for x in X]
            if new_labels == labels:
                break
            labels = new_labels
            for c in range(len(centroids)):
                members = [X[i] for i in range(len(X)) if labels[i] == c]
                if members:
                    m = mean_vector(members)
                    centroids[c] = normalize_vector(m) if self.normalize else m
        self.centroids_, self.labels_, self.n_iter_ = centroids, labels, it
        self.inertia_ = sum(sum((a - b) ** 2
                                for a, b in zip(x, centroids[labels[i]]))
                            for i, x in enumerate(X))
        return self

    def predict(self, vector: list[float]) -> int:
        v = normalize_vector(vector) if self.normalize else vector
        return min(range(len(self.centroids_)),
                   key=lambda c: sum((a - b) ** 2
                                     for a, b in zip(v, self.centroids_[c])))

    def cluster_sizes(self) -> list[int]:
        return [self.labels_.count(c) for c in range(len(self.centroids_))]


def analogy_accuracy(model: Word2Vec, quadruples) -> dict:
    """quadruples: iterable of (a, b, c, expected) meaning a:b :: c:expected."""
    total = correct = skipped = 0
    for a, b, c, expected in quadruples:
        if not all(w in model for w in (a, b, c, expected)):
            skipped += 1
            continue
        total += 1
        top = model.analogy(a, b, c, k=1)
        if top and top[0][0] == normalize_arabic(expected):
            correct += 1
    return {"accuracy": correct / total if total else 0.0,
            "correct": correct, "total": total, "skipped": skipped}


def similarity_correlation(model: Word2Vec, pairs) -> dict:
    """pairs: iterable of (word1, word2, human_score). Spearman rho."""
    human, predicted = [], []
    for a, b, score in pairs:
        if a in model and b in model:
            human.append(float(score))
            predicted.append(model.similarity(a, b))
    return {"spearman": spearman(human, predicted), "pairs": len(human)}
