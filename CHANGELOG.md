# Changelog

## 0.1.0
- Core: Arabic normalization profiles, word/char/BPE tokenization,
  corpus loading/cleaning/statistics/splitting.
- Research modules: dialect ID (Naive Bayes), embeddings (TF-IDF/LSA/
  Word2Vec from scratch), retrieval (BM25/TF-IDF/LSA), RAG with
  citations + abstention, chunking, morphology, sentiment,
  fine-tune data tooling, evaluation harness + metrics
  (BLEU/ROUGE/chrF/WER/CER/calibration), OCR post-correction,
  speech evaluation.
- CLI (`python -m arabic_ai`) with graceful demo fallbacks,
  standalone Arabic-RTL/English web dashboard, benchmark runner.
- Runnable `examples/`, installable `pyproject.toml`, CI workflow.
