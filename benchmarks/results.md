# Arabic AI Research Platform — benchmark results

- Generated: `2026-12-18T16:10:47+00:00` (Python 3.12.3)
- Scope: Research platform on tiny hand-written demo datasets. No foundation model is trained; numbers are smoke-test / regression signals, not published-benchmark results.
- Wall time: 3.515 s

## Corpus (demo)

18 documents, 710 tokens, 511 types, TTR 0.7197, avg 39.44 tokens/doc.

## Retrieval / RAG leaderboard (demo QA set)

| system | Recall@1 | Recall@3 | MRR | keyword F1 | abstention acc |
|---|---|---|---|---|---|
| bm25 | 1.000 | 1.000 | 1.000 | 0.252 | 1.000 |
| tfidf | 1.000 | 1.000 | 1.000 | 0.189 | 1.000 |
| keyword | 0.857 | 1.000 | 0.917 | 0.243 | 1.000 |

_Measured live on the tiny demo QA set; not comparable to published Arabic NLP benchmarks._

## Dialect identification (labelled demo documents)

| engine | accuracy | correct / total |
|---|---|---|
| built-in lexicon heuristic | 0.556 | 10 / 18 |
| sibling `arabic_ai.dialect` | 1.000 | 18 / 18 |

## OCR post-correction (synthetic demo pairs)

| metric | before | after |
|---|---|---|
| exact match | 0.000 | 1.000 |
| mean CER | 0.095 | 0.000 |

## Speech metrics (synthetic demo pairs, no ASR model)

- Pairs: 6  ·  WER: 0.121  ·  CER: 0.115
- Sibling `arabic_ai.speech_eval` corpus WER on the same pairs: 0.121
- _Synthetic reference/hypothesis pairs demonstrating the metric code; no ASR model is bundled or evaluated._

## Timing (demo engines)

| operation | ms/op | ops/s | iterations |
|---|---|---|---|
| corpus_stats | 18.119 | 55.2 | 5 |
| dialect | 0.071 | 14074.9 | 5 |
| ocr_correct | 1.867 | 535.5 | 5 |
| eval_one_system | 381.692 | 2.6 | 1 |
| rag_keyword | 3.559 | 281.0 | 5 |
| rag_tfidf | 18.567 | 53.9 | 5 |
| rag_bm25 | 0.966 | 1035.3 | 5 |

## Sibling modules

| area | module |
|---|---|
| corpus | `arabic_ai.corpus` |
| dialect | `arabic_ai.dialect` |
| rag | `arabic_ai.rag` |
| retrieval | `arabic_ai.retrieval` |
| evaluation | `arabic_ai.eval_harness` |
| ocr | `arabic_ai.ocr_correct` |
| speech | `arabic_ai.speech_eval` |
