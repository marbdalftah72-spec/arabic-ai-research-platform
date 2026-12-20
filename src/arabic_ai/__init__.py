"""Arabic AI Research Platform — student research toolkit (pure stdlib).

A credible, honestly-scoped platform for Arabic NLP coursework and small
research projects: normalization, tokenization (word / char n-gram / BPE
trained from scratch), corpus loading/cleaning/statistics/splitting, plus
sibling modules for embeddings, retrieval, dialect, OCR and speech
evaluation built by other parts of the project.

This package ``__init__`` deliberately re-exports only the stable core
(normalize / tokenize / corpus).  Sibling research modules are imported
explicitly (``from arabic_ai import embeddings``) so that an unfinished
experimental module can never break ``import arabic_ai``.

Bundled data is demo data: tiny, hand-written, and labelled as such
wherever it surfaces.  Nothing here claims state-of-the-art results.
"""

from .corpus import (
    DEMO_CORPUS,
    DEMO_LABEL,
    Document,
    QualityConfig,
    assess_quality,
    clean_corpus,
    corpus_stats,
    dedupe_exact,
    dedupe_near,
    demo_corpus,
    export_jsonl,
    filter_quality,
    load_corpus,
    near_duplicate_pairs,
    stratified_split,
    token_frequency,
    train_test_split_stratified,
    type_token_ratio,
    zipf_fit,
)
from .normalize import (
    LIGHT_CONFIG,
    SEARCH_CONFIG,
    NormalizeConfig,
    arabic_ratio,
    canonical_form,
    convert_eastern_numerals,
    fold_alef_forms,
    fold_hamza_forms,
    fold_ta_marbuta,
    fold_ya_forms,
    light_normalize,
    normalize,
    normalize_arabic,
    remove_diacritics,
    search_normalize,
    strip_tatweel,
    to_eastern_numerals,
)
from .tokenize import (
    BPETokenizer,
    Token,
    Vocabulary,
    char_ngrams,
    detokenize,
    split_paragraphs,
    split_sentences,
    tokenize,
    tokenize_with_offsets,
    word_ngrams,
    word_tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # normalize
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
    "fold_alef_forms",
    "fold_ya_forms",
    "fold_ta_marbuta",
    "fold_hamza_forms",
    "convert_eastern_numerals",
    "to_eastern_numerals",
    "arabic_ratio",
    # tokenize
    "Token",
    "word_tokenize",
    "tokenize",
    "tokenize_with_offsets",
    "detokenize",
    "split_sentences",
    "split_paragraphs",
    "char_ngrams",
    "word_ngrams",
    "Vocabulary",
    "BPETokenizer",
    # corpus
    "Document",
    "DEMO_CORPUS",
    "DEMO_LABEL",
    "demo_corpus",
    "load_corpus",
    "export_jsonl",
    "dedupe_exact",
    "dedupe_near",
    "near_duplicate_pairs",
    "QualityConfig",
    "assess_quality",
    "filter_quality",
    "clean_corpus",
    "corpus_stats",
    "token_frequency",
    "type_token_ratio",
    "zipf_fit",
    "stratified_split",
    "train_test_split_stratified",
]
