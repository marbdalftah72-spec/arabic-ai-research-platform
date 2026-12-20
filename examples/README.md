# Examples — أمثلة

| File | What it shows | ما يعرضه |
|---|---|---|
| `01_normalize_and_tokenize.py` | Normalization profiles, word tokens, char n-grams | التطبيع والتقطيع |
| `02_corpus_statistics.py` | Corpus stats on the demo corpus | إحصاءات المدونة |
| `03_dialect_and_rag.py` | Dialect ID + RAG answer with citations + abstention | اللهجة والاسترجاع مع الاستشهاد والامتناع |
| `04_evaluation_metrics.py` | Token F1, WER, CER, ROUGE-L from scratch | مقاييس التقييم |

```bash
PYTHONPATH=src python3 examples/01_normalize_and_tokenize.py
PYTHONPATH=src python3 examples/03_dialect_and_rag.py
# or, after `pip install -e .`, just run them with plain python3
```

All examples run offline, standard library only, on tiny demo data.
كل الأمثلة تعمل دون اتصال، بالمكتبة القياسية فقط، على بيانات تجريبية صغيرة.
