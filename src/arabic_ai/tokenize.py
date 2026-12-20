"""Tokenizers for Arabic text, implemented from scratch (pure stdlib).

Contents
--------
* :func:`word_tokenize` — regex word tokenizer over normalized text, with
  optional character offsets (:func:`tokenize_with_offsets`).
* :func:`split_sentences` — rule-based sentence segmentation handling
  Arabic terminators (؟ ! . …), decimals (٣.٥), single-letter
  abbreviations (د. = doctor) and closing quotes/brackets.
* :func:`char_ngrams` / :func:`word_ngrams` — n-gram extraction for
  classical ML features.
* :class:`Vocabulary` — token<->id mapping with frequency cutoffs and
  special tokens, JSON-serializable.
* :class:`BPETokenizer` — byte-pair encoding trained from scratch on a
  (typically small, student-scale) corpus: pair counting, merge learning,
  encode/decode, JSON save/load.  It is a faithful implementation of the
  classic Sennrich et al. algorithm at word level with an end-of-word
  marker; it makes no claim to match production tokenizers trained on
  billions of tokens.

Arabic-specific notes: clitics (و، ف، ب، ل، ال) are *not* split — that is
morphological segmentation, out of scope here and documented as such.
Normalization (see :mod:`arabic_ai.normalize`) runs before tokenization by
default so that أ/ا, ة/ه, ى/ي variants share tokens.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .normalize import normalize

__all__ = [
    "Token",
    "word_tokenize",
    "tokenize",
    "tokenize_with_offsets",
    "detokenize",
    "split_sentences",
    "sentence_tokenize",
    "split_paragraphs",
    "char_ngrams",
    "word_ngrams",
    "Vocabulary",
    "BPETokenizer",
    "END_OF_WORD",
]

# A "word" is a run of letters (Arabic/Latin/…) possibly containing inner
# digits or an inner apostrophe/hyphen; numbers (incl. decimals) are their
# own token; every other non-space character is a punctuation token.
_WORD_RE = re.compile(
    r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*"  # letters with inner ' or -
    r"|\d+(?:[.,]\d+)*"  # numbers, incl. 3.14 / 1,000
    r"|[^\w\s]",  # single punctuation / symbol character
    re.UNICODE,
)
_WORD_ONLY_RE = re.compile(
    r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*|\d+(?:[.,]\d+)*", re.UNICODE
)


def _require_str(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return text


@dataclass(frozen=True)
class Token:
    """One token with its character span in the (normalized) input."""

    text: str
    start: int
    end: int

    @property
    def is_word(self) -> bool:
        return any(ch.isalnum() for ch in self.text)


# ---------------------------------------------------------------------------
# Word tokenization
# ---------------------------------------------------------------------------


def tokenize_with_offsets(
    text: str,
    *,
    normalize_text: bool = True,
    keep_punctuation: bool = False,
) -> list[Token]:
    """Tokenize and keep ``(start, end)`` offsets into the processed text.

    Offsets refer to the *normalized* string when ``normalize_text`` is on
    (normalization can change length, so offsets into the raw input would
    be meaningless); with it off they refer to the input verbatim.
    """
    text = _require_str(text)
    if normalize_text:
        text = normalize(text)
    pattern = _WORD_RE if keep_punctuation else _WORD_ONLY_RE
    return [
        Token(m.group(), m.start(), m.end()) for m in pattern.finditer(text)
    ]


def word_tokenize(
    text: str,
    *,
    normalize_text: bool = True,
    keep_punctuation: bool = False,
    min_length: int = 1,
) -> list[str]:
    """Split ``text`` into word/number tokens (punctuation dropped).

    >>> word_tokenize("السَّلَامُ عَلَيْكُمْ! كيف الحال؟")
    ['السلام', 'عليكم', 'كيف', 'الحال']
    >>> word_tokenize("عام ٢٠٢٦", normalize_text=True)
    ['عام', '2026']
    """
    if min_length < 1:
        raise ValueError("min_length must be >= 1")
    tokens = tokenize_with_offsets(
        text, normalize_text=normalize_text, keep_punctuation=keep_punctuation
    )
    return [t.text for t in tokens if len(t.text) >= min_length]


def tokenize(text: str, **kwargs: object) -> list[str]:
    """Alias for :func:`word_tokenize` (the name sibling modules expect)."""
    return word_tokenize(text, **kwargs)  # type: ignore[arg-type]


_NO_SPACE_BEFORE = set(".,!?؟،؛:%)]}»…")
_NO_SPACE_AFTER = set("([{«")


def detokenize(tokens: Sequence[str]) -> str:
    """Join tokens back into readable text (Arabic punctuation spacing)."""
    out: list[str] = []
    for tok in tokens:
        if not out:
            out.append(tok)
        elif tok in _NO_SPACE_BEFORE or out[-1] in _NO_SPACE_AFTER:
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


# ---------------------------------------------------------------------------
# Sentence / paragraph segmentation
# ---------------------------------------------------------------------------

_SENTENCE_END = set(".!?؟…")
_CLOSERS = set("\"'»”’)]}`")
# Single Arabic/Latin letters followed by '.' are abbreviations (د. أحمد,
# م. علي, e.g. "Dr.") and must not end a sentence.


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences on . ! ؟ … (rule-based).

    Handles decimals (``٣.٥`` / ``3.14``), ellipses, closing quotes after
    the terminator, and single-letter abbreviations.  A newline also ends
    a sentence when the line has no terminator (headlines, list items).

    >>> split_sentences("ذهب الطالب إلى الجامعة. هل حضر المحاضرة؟ نعم!")
    ['ذهب الطالب إلى الجامعة.', 'هل حضر المحاضرة؟', 'نعم!']
    """
    text = _require_str(text).strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            piece = text[start:i].strip()
            if piece:
                sentences.append(piece)
            i += 1
            start = i
            continue
        if ch in _SENTENCE_END:
            # Decimal point between digits is not a terminator.
            if (
                ch == "."
                and 0 < i < n - 1
                and text[i - 1].isdigit()
                and text[i + 1].isdigit()
            ):
                i += 1
                continue
            # Single-letter abbreviation: "د." / "A." before a name.
            if ch == "." and i >= 1 and text[i - 1].isalpha():
                j = i - 1
                while j >= 0 and text[j].isalpha():
                    j -= 1
                if i - 1 - j == 1:  # exactly one letter before the dot
                    i += 1
                    continue
            # Consume a run of terminators (?! / ...) and closing quotes.
            j = i
            while j < n and text[j] in _SENTENCE_END:
                j += 1
            terminators = text[i:j]
            while j < n and text[j] in _CLOSERS:
                j += 1
            # A pure ellipsis ("..." / "…") marks trailing thought in
            # Arabic prose and usually continues the same sentence
            # («سأعود غدا...» ثم مشى); it only ends a sentence at the
            # very end of the text.
            if (
                set(terminators) <= {".", "…"}
                and (len(terminators) > 1 or terminators == "…")
                and j < n
            ):
                i = j
                continue
            # Boundary only if followed by whitespace or end of text, so
            # "example.com" and "و.ن.ا" style strings stay intact.
            if j >= n or text[j].isspace():
                piece = text[start:j].strip()
                if piece:
                    sentences.append(piece)
                i = j
                while i < n and text[i].isspace():
                    i += 1
                start = i
                continue
            i = j
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def sentence_tokenize(text: str) -> list[str]:
    """Alias for :func:`split_sentences`."""
    return split_sentences(text)


def split_paragraphs(text: str) -> list[str]:
    """Split ``text`` into paragraphs on blank lines."""
    text = _require_str(text)
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


# ---------------------------------------------------------------------------
# N-grams
# ---------------------------------------------------------------------------


def char_ngrams(
    text: str,
    n: int | tuple[int, int] = 3,
    *,
    normalize_text: bool = True,
    pad: bool = False,
) -> list[str]:
    """Character n-grams of ``text`` (spaces kept, whitespace collapsed).

    ``n`` may be a single size or an inclusive ``(min_n, max_n)`` range.
    ``pad=True`` wraps the text in spaces so word-boundary n-grams appear.
    """
    text = _require_str(text)
    if normalize_text:
        text = normalize(text)
    text = re.sub(r"\s+", " ", text).strip()
    if pad and text:
        text = f" {text} "
    if isinstance(n, tuple):
        lo, hi = n
        if lo < 1 or hi < lo:
            raise ValueError(f"invalid n-gram range: {n!r}")
        sizes = range(lo, hi + 1)
    else:
        if n < 1:
            raise ValueError("n must be >= 1")
        sizes = range(n, n + 1)
    grams: list[str] = []
    for size in sizes:
        grams.extend(text[i : i + size] for i in range(len(text) - size + 1))
    return grams


def word_ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
    """Word n-grams (tuples) over an already-tokenized sequence."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


class Vocabulary:
    """Token <-> id mapping built from tokenized text.

    Special tokens (``<pad>``, ``<unk>``, ``<bos>``, ``<eos>`` by default)
    always occupy the first ids.  Remaining tokens are ordered by
    descending frequency, ties broken alphabetically, so builds are
    deterministic for a given corpus.
    """

    DEFAULT_SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")

    def __init__(
        self,
        tokens: Iterable[str] = (),
        *,
        specials: Sequence[str] = DEFAULT_SPECIALS,
        frequencies: Counter[str] | None = None,
    ) -> None:
        self.specials = tuple(specials)
        self._itos: list[str] = list(self.specials)
        for tok in tokens:
            if tok not in self.specials and tok not in self._itos:
                self._itos.append(tok)
        self._stoi = {tok: i for i, tok in enumerate(self._itos)}
        self.frequencies: Counter[str] = frequencies or Counter()

    # -- construction ------------------------------------------------------
    @classmethod
    def build(
        cls,
        texts: Iterable[str | Sequence[str]],
        *,
        min_freq: int = 1,
        max_size: int | None = None,
        specials: Sequence[str] = DEFAULT_SPECIALS,
    ) -> "Vocabulary":
        """Build from raw texts (tokenized here) or pre-tokenized sequences."""
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1")
        if max_size is not None and max_size < len(specials):
            raise ValueError("max_size must cover the special tokens")
        freq: Counter[str] = Counter()
        for item in texts:
            toks = word_tokenize(item) if isinstance(item, str) else list(item)
            freq.update(toks)
        kept = [t for t, c in freq.items() if c >= min_freq]
        kept.sort(key=lambda t: (-freq[t], t))
        if max_size is not None:
            kept = kept[: max_size - len(specials)]
        return cls(kept, specials=specials, frequencies=freq)

    # -- access ------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._itos)

    def __contains__(self, token: str) -> bool:
        return token in self._stoi

    def __iter__(self) -> Iterator[str]:
        return iter(self._itos)

    @property
    def tokens(self) -> list[str]:
        return list(self._itos)

    @property
    def unk_id(self) -> int:
        return self._stoi.get("<unk>", 0)

    def id_of(self, token: str) -> int:
        """Id of ``token``, or the ``<unk>`` id if unseen."""
        return self._stoi.get(token, self.unk_id)

    def token_of(self, index: int) -> str:
        if not 0 <= index < len(self._itos):
            raise IndexError(f"token id out of range: {index}")
        return self._itos[index]

    def encode(
        self,
        text_or_tokens: str | Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        toks = (
            word_tokenize(text_or_tokens)
            if isinstance(text_or_tokens, str)
            else list(text_or_tokens)
        )
        ids = [self.id_of(t) for t in toks]
        if add_bos and "<bos>" in self._stoi:
            ids.insert(0, self._stoi["<bos>"])
        if add_eos and "<eos>" in self._stoi:
            ids.append(self._stoi["<eos>"])
        return ids

    def decode(self, ids: Sequence[int], *, skip_specials: bool = True) -> str:
        toks = []
        for i in ids:
            tok = self.token_of(i)
            if skip_specials and tok in self.specials:
                continue
            toks.append(tok)
        return detokenize(toks)

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "specials": list(self.specials),
            "tokens": self._itos[len(self.specials) :],
            "frequencies": dict(self.frequencies),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Vocabulary":
        return cls(
            data.get("tokens", []),
            specials=tuple(data.get("specials", cls.DEFAULT_SPECIALS)),
            frequencies=Counter(data.get("frequencies", {})),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# BPE tokenizer (trained from scratch)
# ---------------------------------------------------------------------------

END_OF_WORD = "</w>"
UNK = "<unk>"


class BPETokenizer:
    """Word-level byte-pair encoding, trained from scratch.

    Training follows Sennrich et al. (2016): start from characters plus an
    end-of-word marker, repeatedly merge the most frequent adjacent symbol
    pair until ``vocab_size`` is reached or no pair meets ``min_frequency``.
    Ties are broken lexicographically so training is deterministic.

    Encoding applies the learned merges in rank order.  Characters never
    seen in training map to ``<unk>`` (the honest behaviour for a small
    student corpus; a byte-level fallback would be the production answer).
    """

    def __init__(self, *, lowercase: bool = True) -> None:
        self.lowercase = lowercase
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {UNK: 0}
        self._ranks: dict[tuple[str, str], int] = {}
        self._cache: dict[str, tuple[str, ...]] = {}

    # -- training ----------------------------------------------------------
    def train(
        self,
        texts: Iterable[str],
        *,
        vocab_size: int = 1000,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        """Learn merges from ``texts``; returns ``self`` for chaining."""
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")

        word_freq: Counter[str] = Counter()
        for text in texts:
            for tok in word_tokenize(_require_str(text)):
                word_freq[tok.lower() if self.lowercase else tok] += 1
        if not word_freq:
            raise ValueError("cannot train BPE on an empty corpus")

        # Each word starts as its characters + end-of-word marker.
        splits: dict[str, list[str]] = {
            word: list(word) + [END_OF_WORD] for word in word_freq
        }
        vocab: set[str] = {UNK, END_OF_WORD}
        for symbols in splits.values():
            vocab.update(symbols)

        merges: list[tuple[str, str]] = []
        while len(vocab) < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, symbols in splits.items():
                freq = word_freq[word]
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += freq
            if not pair_counts:
                break
            # Most frequent pair; deterministic lexicographic tie-break.
            best, best_count = min(
                pair_counts.items(), key=lambda kv: (-kv[1], kv[0])
            )
            if best_count < min_frequency:
                break
            merges.append(best)
            vocab.add(best[0] + best[1])
            for word, symbols in splits.items():
                splits[word] = self._apply_merge(symbols, best)

        self.merges = merges
        self._ranks = {pair: rank for rank, pair in enumerate(merges)}
        # Deterministic ids: <unk> first, then symbols by (length, alpha)
        # so shorter/base symbols precede merged ones.
        ordered = sorted(vocab - {UNK}, key=lambda s: (len(s), s))
        self.vocab = {UNK: 0, **{sym: i + 1 for i, sym in enumerate(ordered)}}
        self._cache.clear()
        return self

    @staticmethod
    def _apply_merge(symbols: list[str], pair: tuple[str, str]) -> list[str]:
        merged: list[str] = []
        i = 0
        while i < len(symbols):
            if (
                i < len(symbols) - 1
                and symbols[i] == pair[0]
                and symbols[i + 1] == pair[1]
            ):
                merged.append(pair[0] + pair[1])
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        return merged

    # -- encode / decode ---------------------------------------------------
    def _encode_word(self, word: str) -> tuple[str, ...]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        symbols = [
            ch if ch in self.vocab else UNK for ch in word
        ] + [END_OF_WORD]
        # Repeatedly merge the lowest-rank (earliest learned) pair present.
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:]))
            ranked = [p for p in pairs if p in self._ranks]
            if not ranked:
                break
            best = min(ranked, key=lambda p: self._ranks[p])
            symbols = self._apply_merge(symbols, best)
        result = tuple(symbols)
        self._cache[word] = result
        return result

    def encode_tokens(self, text: str) -> list[str]:
        """Encode ``text`` to BPE symbols (words end with ``</w>`` pieces)."""
        if not self.merges and len(self.vocab) <= 1:
            raise RuntimeError("BPETokenizer is not trained yet")
        pieces: list[str] = []
        for tok in word_tokenize(_require_str(text)):
            word = tok.lower() if self.lowercase else tok
            pieces.extend(self._encode_word(word))
        return pieces

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` to vocabulary ids."""
        return [self.vocab.get(p, 0) for p in self.encode_tokens(text)]

    def decode(self, ids_or_pieces: Sequence[int] | Sequence[str]) -> str:
        """Decode ids (or pieces) back to normalized text."""
        pieces: list[str] = []
        id_to_symbol = {i: s for s, i in self.vocab.items()}
        for item in ids_or_pieces:
            if isinstance(item, int):
                if item not in id_to_symbol:
                    raise IndexError(f"token id out of range: {item}")
                pieces.append(id_to_symbol[item])
            else:
                pieces.append(str(item))
        text = "".join(pieces).replace(END_OF_WORD, " ")
        return re.sub(r"\s+", " ", text).strip()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "lowercase": self.lowercase,
            "merges": [list(pair) for pair in self.merges],
            "vocab": self.vocab,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        tok = cls(lowercase=bool(data.get("lowercase", True)))
        tok.merges = [tuple(pair) for pair in data.get("merges", [])]  # type: ignore[misc]
        tok.vocab = {str(k): int(v) for k, v in data.get("vocab", {}).items()}
        tok.vocab.setdefault(UNK, 0)
        tok._ranks = {pair: rank for rank, pair in enumerate(tok.merges)}
        return tok

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
