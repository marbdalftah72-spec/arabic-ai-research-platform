#!/usr/bin/env python3
"""مثال ٤ — مقاييس التقييم / Example 4: evaluation metrics from scratch.

Run:  PYTHONPATH=src python3 examples/04_evaluation_metrics.py
"""
from arabic_ai.metrics import token_f1, word_error_rate, character_error_rate, rouge_l

PAIRS = [
    ("ذهب الطالب إلى المدرسة", "ذهب الطالب الى المدرسة"),
    ("ذهب الطالب للمدرسة", "ذهب الطالب إلى المدرسة"),
    ("الذكاء الاصطناعي يعالج اللغة", "الذكاء الاصطناعي يفهم اللغة العربية"),
]

def main() -> None:
    for pred, ref in PAIRS:
        print(f"pred={pred!r}")
        print(f"ref ={ref!r}")
        print(f"  token_f1={token_f1(pred, ref):.3f}  WER={word_error_rate(pred, ref):.3f}"
              f"  CER={character_error_rate(pred, ref):.3f}  ROUGE-L={rouge_l(pred, ref)['f1']:.3f}")

if __name__ == "__main__":
    main()
