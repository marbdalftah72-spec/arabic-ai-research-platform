#!/usr/bin/env python3
"""مثال ١ — التطبيع والتقطيع / Example 1: normalization + tokenization.

Run:  PYTHONPATH=src python3 examples/01_normalize_and_tokenize.py
"""
from arabic_ai import normalize_arabic, search_normalize, word_tokenize, char_ngrams

TEXT = "الإسكندريةُ مدينةٌ جميلةٌ على البحرِ المتوسطِ ١٢٣"

def main() -> None:
    print("original      :", TEXT)
    print("normalized    :", normalize_arabic(TEXT))
    print("search form   :", search_normalize(TEXT))
    print("tokens        :", word_tokenize(TEXT))
    print("char 3-grams  :", char_ngrams("العربية", 3)[:6])

if __name__ == "__main__":
    main()
