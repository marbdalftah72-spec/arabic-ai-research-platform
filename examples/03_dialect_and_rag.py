#!/usr/bin/env python3
"""مثال ٣ — اللهجة والاسترجاع / Example 3: dialect ID + RAG with citations.

Run:  PYTHONPATH=src python3 examples/03_dialect_and_rag.py
"""
from arabic_ai.dialect import detect_dialect
from arabic_ai.rag import load_bundled_engine

SAMPLES = [
    "أنا عايز أروح دلوقتي علشان الجو حر أوي",      # Egyptian
    "إن اللغة العربية لغة غنية بالمفردات",          # MSA
]

def main() -> None:
    for text in SAMPLES:
        pred = detect_dialect(text)
        print(f"{text!r} -> {pred.dialect} ({pred.confidence:.2f}) top={pred.top_k}")

    engine = load_bundled_engine()
    answer = engine.ask("ما الاسترجاع المعزز بالتوليد؟")
    print("\nQ: ما الاسترجاع المعزز بالتوليد؟")
    print("A:", answer.text)
    print("abstained:", answer.abstained, "| confidence:", round(answer.confidence, 3))
    for c in answer.citations:
        print(f"  [{c.number}] {c.title} (score={c.score:.3f})")

    weak = engine.ask("ما عاصمة كوكب المريخ؟")
    print("\nWeak-evidence question abstained:", weak.abstained)

if __name__ == "__main__":
    main()
