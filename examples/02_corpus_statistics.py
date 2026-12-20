#!/usr/bin/env python3
"""مثال ٢ — إحصاءات مدونة / Example 2: corpus statistics on the demo corpus.

Run:  PYTHONPATH=src python3 examples/02_corpus_statistics.py
Point it at your own data with arabic_ai.load_corpus("your.jsonl").
"""
import json
from arabic_ai import corpus_stats, demo_corpus

def main() -> None:
    stats = corpus_stats(demo_corpus())
    keep = ["documents", "tokens", "types", "type_token_ratio",
            "avg_tokens_per_document", "arabic_ratio", "labels"]
    print(json.dumps({k: stats[k] for k in keep}, ensure_ascii=False, indent=2))
    print("top terms:", stats["top_terms"][:5])
    print("NOTE: tiny hand-written demo corpus — plumbing check, not a benchmark.")

if __name__ == "__main__":
    main()
