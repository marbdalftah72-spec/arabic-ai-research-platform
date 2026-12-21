# Arabic AI Research Platform — منصة أبحاث الذكاء الاصطناعي العربي

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen) ![Tests](https://img.shields.io/badge/tests-unittest-orange)

**English** · [العربية](#-بالعربية) · [Docs EN](docs/en.md) · [التوثيق بالعربية](docs/ar.md) · [Examples](examples/README.md)

A pure-Python (standard library only, zero dependencies, runs offline)
research workbench for Arabic NLP: normalization and tokenization,
corpus statistics, dialect identification, embeddings and retrieval
built from scratch, retrieval-augmented QA (RAG) with citations and
abstention, an evaluation harness with metrics, OCR post-correction,
and speech metrics (WER/CER) — plus a standalone Arabic-RTL/English
web dashboard and a benchmark runner.

Built by **Ammar Studio** — AI engineering student, Egypt.
[LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [GitHub](https://github.com/marbdalftah72-spec)

## Honest scope — read this first

- This is a **research platform / workbench**, not a product and **not a
  foundation model**. Nothing here trains a large language model.
- Every bundled dataset is a **tiny, hand-written demo set**. Numbers
  produced on them are smoke-test and regression signals for the
  plumbing — **not** published-benchmark results and not
  state-of-the-art claims. Every command and chart labels its data.
- The point is the interfaces: swap a demo engine for a real model or
  dataset and keep the same CLI, metrics, dashboard and benchmark
  harness.
- No external assets or dependencies: Python 3.10+ standard library,
  plain HTML/CSS/JS dashboard. It runs fully offline.

## Quick start

```bash
git clone https://github.com/marbdalftah72-spec/arabic-ai-research-platform.git
cd arabic-ai-research-platform

# Option A — no install, run from source:
PYTHONPATH=src python3 -m arabic_ai --help

# Option B — install (still zero dependencies), then use the `arabic-ai` command:
pip install -e .
arabic-ai --help
```

```bash
# Corpus statistics (demo corpus, or --corpus your.jsonl/.json/.txt)
PYTHONPATH=src python3 -m arabic_ai corpus stats
PYTHONPATH=src python3 -m arabic_ai corpus stats --json

# Dialect identification (MSA / Egyptian / Levantine / Gulf / Maghrebi / Iraqi)
PYTHONPATH=src python3 -m arabic_ai dialect "أنا عايز أروح دلوقتي علشان الجو حر أوي"

# Retrieval-augmented QA with citations; abstains on weak evidence
PYTHONPATH=src python3 -m arabic_ai rag ask "ما الاسترجاع المعزز بالتوليد؟"
PYTHONPATH=src python3 -m arabic_ai rag ask "ما اللهجات العربية؟" --system bm25

# Evaluation leaderboard: keyword vs TF-IDF vs BM25 on the demo QA set
PYTHONPATH=src python3 -m arabic_ai eval run

# OCR post-correction with an explanation of every change
PYTHONPATH=src python3 -m arabic_ai ocr correct "الذكاء الاصطناعى يعالج اللغه العربيه"

# Timing benchmarks, sibling-module status, web dashboard
PYTHONPATH=src python3 -m arabic_ai bench --iterations 50
PYTHONPATH=src python3 -m arabic_ai modules
PYTHONPATH=src python3 -m arabic_ai serve --port 8765   # or open web/index.html
```

Every command accepts `--json`. `corpus stats`, `rag ask` and
`eval run` accept `--corpus FILE` (`.jsonl` / `.json` with `text`
records, or `.txt` split by blank lines). `dialect` and `ocr correct`
accept `--file FILE` for longer texts.

## Python API

```python
from arabic_ai import normalize_arabic, word_tokenize, corpus_stats, demo_corpus
from arabic_ai.dialect import detect_dialect
from arabic_ai.rag import load_bundled_engine
from arabic_ai.metrics import token_f1, word_error_rate

normalize_arabic("الإسكندريةُ جميلةٌ ١٢٣")        # 'الاسكندريه جميله 123'
word_tokenize("أنا عايز أروح دلوقتي.")            # ['انا', 'عايز', 'اروح', 'دلوقتي']
corpus_stats(demo_corpus())["documents"]          # 12 (demo corpus)
detect_dialect("أنا عايز أروح دلوقتي").dialect    # 'egyptian'

answer = load_bundled_engine().ask("ما الاسترجاع المعزز بالتوليد؟")
answer.text        # extractive answer with [1] [2] citation markers
answer.citations   # source chunks with scores
answer.abstained   # True when evidence is too weak to answer

token_f1("ذهب الطالب إلى المدرسة", "ذهب الطالب الى المدرسة")   # 1.0
word_error_rate("ذهب الطالب للمدرسة", "ذهب الطالب إلى المدرسة") # 0.5
```

Runnable versions of all of the above live in
[`examples/`](examples/README.md) and are exercised by the test suite.

## What's inside

| Area | Module | What it does |
|---|---|---|
| Normalization | `normalize.py` | Diacritics/tatweel removal, alef/ya/ta-marbuta/hamza folding, Eastern numerals, light vs. search profiles |
| Tokenization | `tokenize.py` | Word tokens with offsets, sentences/paragraphs, char & word n-grams, vocabulary, BPE trained from scratch |
| Corpus | `corpus.py` | Load JSONL/JSON/TXT, cleaning, exact+near dedupe, quality filters, stats, Zipf fit, stratified splits |
| Dialect | `dialect.py` | Naive-Bayes dialect ID (MSA/Egyptian/Levantine/Gulf/Maghrebi/Iraqi) with top-k + evidence |
| Embeddings | `embeddings.py` | TF-IDF, LSA (SVD from scratch), Word2Vec skip-gram from scratch |
| Retrieval | `retrieval.py` | Keyword, TF-IDF, BM25 and LSA rankers behind one interface |
| RAG | `rag.py` | Chunking, TF-IDF index, query rewriting, extractive cited answers, faithfulness check, abstention |
| Chunking | `chunking.py` | Fixed/sentence/paragraph/recursive chunking strategies |
| Morphology | `morphology.py` | Light stemming, affix analysis, root-pattern heuristics |
| Sentiment | `sentiment.py` | Lexicon + Naive-Bayes Arabic sentiment |
| Fine-tune data | `finetune_data.py` | Instruction-data formatting, dedupe, quality checks, train/val splits |
| Evaluation | `eval_harness.py`, `metrics.py` | Task harness; BLEU/ROUGE/chrF, token/char F1, WER/CER, calibration (ECE/MCE/Brier), bootstrap CIs, hallucination checks |
| OCR | `ocr_correct.py` | Lexicon+bigram post-correction with a per-change explanation |
| Speech | `speech_eval.py` | WER/CER with Arabic-aware normalization, number-word folding, latency stats |
| CLI + dashboard | `cli.py`, `web/` | One CLI with graceful fallbacks; standalone RTL/EN dashboard, no build step |

## Benchmarks

```bash
python3 benchmarks/run_benchmarks.py              # writes results.json + results.md
python3 benchmarks/run_benchmarks.py --out /tmp/bench --iterations 10
```

One pass aggregates retrieval/RAG metrics (Recall@1/@3, MRR, keyword F1,
abstention accuracy), dialect accuracy, OCR exact-match/CER before vs.
after correction, speech WER/CER, corpus statistics and timings — with
the demo-data caveat printed in both output files. When sibling modules
are present, the runner also cross-checks dialect and speech numbers
against their independent implementations.

Indicative demo-set results (re-measure; do not quote as benchmarks):
BM25 and TF-IDF reach Recall@1 = 1.000 on the 14 answerable demo
questions, keyword overlap 0.857; all three abstain correctly on the 2
unanswerable questions; the demo OCR corrector fixes all 8 synthetic
pairs (mean CER 0.095 → 0.000).

## Dashboard

`web/index.html` + `web/app.js` + `web/styles.css` — no build step, no
network calls. Arabic RTL by default with an English (LTR) toggle and a
dark theme. Six tabs mirror the platform areas:

| Tab | What it shows |
|---|---|
| Corpus المدونة | Demo-corpus statistics, dialect donut (SVG), top-terms chart (canvas), searchable/filterable documents |
| Dialects اللهجات | Interactive marker-lexicon classifier with evidence + measured accuracy table |
| RAG الاسترجاع والإجابة | Keyword/TF-IDF/BM25 retrieval, extractive cited answer, abstention demo |
| Leaderboard لوحة التقييم | Measured demo-QA leaderboard, sortable, grouped metric chart, glossary |
| OCR التعرف الضوئي | Interactive corrector with change list + before/after benchmark chart |
| Speech الكلام | WER/CER calculator (Levenshtein) + synthetic demo pairs |

Embedded numbers are labelled as measured-on-demo-data wherever they
appear. The dashboard runs standalone even if every Python module is
deleted.

## Layout

```
src/arabic_ai/
  cli.py            CLI + built-in demo engines + graceful sibling adapters
  __main__.py       python -m arabic_ai
  corpus.py         corpus loading/statistics        (sibling module)
  dialect.py        Naive-Bayes dialect classifier   (sibling module)
  rag.py            chunking + TF-IDF RAG engine     (sibling module)
  retrieval.py      BM25 / TF-IDF / LSA retrieval    (sibling module)
  embeddings.py     TF-IDF, LSA, Word2Vec from scratch (sibling module)
  chunking.py       document chunking strategies     (sibling module)
  morphology.py     Arabic morphological analysis    (sibling module)
  normalize.py      text normalization               (sibling module)
  tokenize.py       tokenizers                       (sibling module)
  sentiment.py      sentiment analysis               (sibling module)
  finetune_data.py  instruction-data tooling         (sibling module)
  eval_harness.py   evaluation tasks/harness         (sibling module)
  metrics.py        BLEU/ROUGE/chrF/calibration…    (sibling module)
  ocr_correct.py    lexicon+bigram OCR corrector     (sibling module)
  speech_eval.py    WER/CER, calibration, latency    (sibling module)
web/                standalone dashboard (index.html, app.js, styles.css)
benchmarks/         run_benchmarks.py → results.json + results.md
data/               small bundled demo example files (JSONL)
docs/en.md          English documentation
docs/ar.md          التوثيق بالعربية
examples/           runnable examples (also run by the tests)
tests/              unittest suites (stdlib only)
pyproject.toml      installable package, `arabic-ai` console script
```

## Graceful degradation

The CLI probes for sibling modules (`corpus`, `dialect`, `rag`,
`retrieval`, `eval_harness`/`metrics`, `ocr_correct`, `speech_eval`) and
uses them through small adapters when present — e.g. `dialect` prefers
the Naive-Bayes classifier, `rag ask` the bundled RAG engine, `ocr
correct` the lexicon+bigram corrector. If a module is missing, broken,
or returns an unexpected shape, the command falls back to the built-in
demo engine in `cli.py` and says which engine produced the result
(`engine` field in JSON). `python3 -m arabic_ai modules` reports the
current state. Deleting every sibling module still leaves a working
CLI, dashboard and benchmark runner.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# or just this area:
PYTHONPATH=src python3 -m unittest tests.test_examples_and_api -v
```

## Documentation

- English: [docs/en.md](docs/en.md)
- العربية: [docs/ar.md](docs/ar.md)

---

## 🇪🇬 بالعربية

منصة بحثية لمعالجة اللغة العربية، مكتوبة ببايثون خالص (المكتبة
القياسية فقط، دون أي اعتماديات، وتعمل دون اتصال): تطبيع النصوص
وتقطيعها، إحصاءات المدونات، التعرف على اللهجات، التضمينات
والاسترجاع مبنية من الصفر، إجابة معززة بالاسترجاع (RAG) مع
الاستشهاد بالمصادر والامتناع عند ضعف الدليل، منظومة تقييم
بمقاييس كاملة، تصحيح مخرجات التعرف الضوئي (OCR)، ومقاييس الكلام
(WER/CER) — مع لوحة ويب عربية (RTL) / إنجليزية مستقلة ومشغّل قياس.

### النطاق بصدق — اقرأ هذا أولًا

- هذه **منصة بحثية**، ليست منتجًا و**ليست نموذجًا لغويًا كبيرًا**،
  ولا شيء هنا يدرّب نموذجًا لغويًا.
- كل البيانات المرفقة **صغيرة ومكتوبة يدويًا للتجربة**؛ الأرقام
  الناتجة عنها إشارات اختبار للبنية، **وليست** نتائج معايير منشورة
  ولا ادعاءات تفوق. كل أمر ورسم يوسم بياناته بوضوح.
- الفكرة هي الواجهات: استبدل محركًا تجريبيًا بنموذج أو بيانات
  حقيقية واحتفظ بنفس واجهة الأوامر والمقاييس واللوحة.

### البدء السريع

```bash
git clone https://github.com/marbdalftah72-spec/arabic-ai-research-platform.git
cd arabic-ai-research-platform
PYTHONPATH=src python3 -m arabic_ai --help        # دون تثبيت
pip install -e . && arabic-ai --help              # أو بالتثبيت

PYTHONPATH=src python3 -m arabic_ai corpus stats
PYTHONPATH=src python3 -m arabic_ai dialect "أنا عايز أروح دلوقتي علشان الجو حر أوي"
PYTHONPATH=src python3 -m arabic_ai rag ask "ما الاسترجاع المعزز بالتوليد؟"
PYTHONPATH=src python3 -m arabic_ai eval run
PYTHONPATH=src python3 -m arabic_ai ocr correct "الذكاء الاصطناعى يعالج اللغه العربيه"
PYTHONPATH=src python3 -m arabic_ai serve --port 8765
```

كل أمر يقبل `--json`، وأوامر المدونة والاسترجاع والتقييم تقبل
`--corpus FILE` لتشغيلها على بياناتك (`.jsonl` / `.json` / `.txt`).

### الأمثلة والاختبارات

```bash
PYTHONPATH=src python3 examples/01_normalize_and_tokenize.py
PYTHONPATH=src python3 examples/03_dialect_and_rag.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

التوثيق الكامل بالعربية: [docs/ar.md](docs/ar.md) — وبالإنجليزية:
[docs/en.md](docs/en.md). المساهمة: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).


---

## 🖼️ Project Snapshot

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Arabic%20AI%20Research&fontSize=38&fontColor=ffffff&animation=fadeIn" alt="Arabic AI Research Platform cover" width="100%" />

<a href="https://github.com/marbdalftah72-spec/arabic-ai-research-platform"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=arabic-ai-research-platform&theme=tokyonight&hide_border=true" alt="Arabic AI Research Platform card" /></a>

**[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)**

</div>
