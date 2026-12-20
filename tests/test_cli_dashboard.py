"""Tests for the CLI, demo engines, benchmark runner and web dashboard.

Stdlib unittest only.  Tests are written to pass whether or not the
sibling research modules are present: engine-level tests call the
built-in demo engines explicitly (``use_adapter=False`` / explicit demo
corpus), and CLI subprocess tests assert output *shape* rather than a
specific sibling's numbers.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arabic_ai import cli  # noqa: E402


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    return subprocess.run(
        [sys.executable, "-m", "arabic_ai", *args],
        capture_output=True, text=True, env=env, cwd=ROOT, timeout=120)


class TestTextUtilities(unittest.TestCase):
    def test_normalize_removes_diacritics_and_tatweel(self):
        self.assertEqual(cli.normalize_arabic("العَرَبِيَّة"), "العربية")
        self.assertEqual(cli.normalize_arabic("العربيـــة"), "العربية")

    def test_normalize_unifies_alef_forms(self):
        self.assertEqual(cli.normalize_arabic("إلى أين آتي"), "الى اين اتي")

    def test_normalize_keeps_teh_and_yeh_by_default(self):
        self.assertEqual(cli.normalize_arabic("المدرسة الكبرى"), "المدرسة الكبرى")

    def test_normalize_optional_folding(self):
        self.assertEqual(
            cli.normalize_arabic("المدرسة الكبرى", fold_teh=True, fold_yeh=True),
            "المدرسه الكبري")

    def test_normalize_rejects_non_string(self):
        with self.assertRaises(TypeError):
            cli.normalize_arabic(42)  # type: ignore[arg-type]

    def test_tokenize_arabic_and_latin(self):
        self.assertEqual(cli.tokenize("الذكاء AI عام 2026"),
                         ["الذكاء", "ai", "عام", "2026"])

    def test_arabic_ratio(self):
        self.assertEqual(cli.arabic_ratio("العربية"), 1.0)
        self.assertEqual(cli.arabic_ratio("english"), 0.0)
        self.assertAlmostEqual(cli.arabic_ratio("عربي english"), 4 / 11)

    def test_split_sentences(self):
        parts = cli.split_sentences("جملة أولى. جملة ثانية؟ ثالثة!")
        self.assertEqual(len(parts), 3)


class TestCorpus(unittest.TestCase):
    def test_demo_corpus_shape(self):
        self.assertEqual(len(cli.DEMO_CORPUS), 18)
        ids = [d["id"] for d in cli.DEMO_CORPUS]
        self.assertEqual(len(ids), len(set(ids)))
        for doc in cli.DEMO_CORPUS:
            self.assertTrue(doc["text"].strip())
            self.assertIn(doc["dialect"], cli.DIALECT_LABELS)

    def test_corpus_stats_demo(self):
        stats = cli.corpus_stats(cli.DEMO_CORPUS)
        self.assertEqual(stats["documents"], 18)
        self.assertGreater(stats["tokens"], stats["types"])
        self.assertTrue(0 < stats["type_token_ratio"] <= 1)
        self.assertEqual(sum(stats["dialects"].values()), 18)
        self.assertEqual(stats["dialects"]["msa"], 13)
        self.assertIn("demo", stats["dataset"])

    def test_load_corpus_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.jsonl"
            path.write_text(
                '{"id": "a", "text": "نص عربي أول", "dialect": "msa"}\n'
                '{"id": "b", "text": "نص عربي ثانٍ أطول قليلًا"}\n',
                encoding="utf-8")
            docs = cli.load_corpus(str(path))
        self.assertEqual([d["id"] for d in docs], ["a", "b"])
        self.assertEqual(docs[0]["dialect"], "msa")

    def test_load_corpus_txt_paragraphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_text("فقرة أولى هنا\n\nفقرة ثانية هنا\n",
                            encoding="utf-8")
            docs = cli.load_corpus(str(path))
        self.assertEqual(len(docs), 2)

    def test_load_corpus_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            cli.load_corpus("/nonexistent/corpus.jsonl")

    def test_load_corpus_rejects_record_without_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"id": "x"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                cli.load_corpus(str(path))


class TestDialect(unittest.TestCase):
    def classify(self, text: str) -> dict:
        return cli.detect_dialect(text, use_adapter=False)

    def test_egyptian(self):
        result = self.classify("أنا عايز أروح دلوقتي علشان الجو حر أوي وكده")
        self.assertEqual(result["dialect"], "egyptian")
        self.assertGreater(result["confidence"], 0.5)
        self.assertIn("عايز", result["evidence"]["egyptian"])

    def test_levantine(self):
        result = self.classify("شو أخبارك بدي روح هلق الجو كتير منيح هيك")
        self.assertEqual(result["dialect"], "levantine")

    def test_gulf(self):
        result = self.classify("شلونك عساك طيب أبي أروح الحين عندي أغراض وايد")
        self.assertEqual(result["dialect"], "gulf")

    def test_maghrebi(self):
        result = self.classify("كيفاش راك بغيت نمشي دابا خاصني بزاف ديال الحوايج")
        self.assertEqual(result["dialect"], "maghrebi")

    def test_iraqi(self):
        result = self.classify("هسه شكو ماكو عندي هواية شغل ونشرب چاي")
        self.assertEqual(result["dialect"], "iraqi")

    def test_unknown_when_no_markers(self):
        result = self.classify("كتاب قلم دفتر")
        self.assertEqual(result["dialect"], "unknown")
        self.assertEqual(result["confidence"], 0.0)

    def test_demo_dialect_documents_classified(self):
        for doc in cli.DEMO_CORPUS:
            if doc["dialect"] == "msa":
                continue
            with self.subTest(doc=doc["id"]):
                self.assertEqual(self.classify(doc["text"])["dialect"],
                                 doc["dialect"])


class TestRetrievalAndRag(unittest.TestCase):
    def test_retrieve_tfidf_finds_rag_doc(self):
        hits = cli.retrieve("الاسترجاع المعزز بالتوليد والهلوسة",
                            cli.DEMO_CORPUS, system="tfidf")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], "doc-02")
        self.assertGreater(hits[0]["score"], 0)

    def test_retrieve_all_systems_rank(self):
        for system in cli.SYSTEMS:
            with self.subTest(system=system):
                hits = cli.retrieve("معدل خطأ الكلمات في التعرف على الكلام",
                                    cli.DEMO_CORPUS, system=system)
                self.assertEqual(hits[0]["id"], "doc-04")
                scores = [h["score"] for h in hits]
                self.assertEqual(scores, sorted(scores, reverse=True))

    def test_retrieve_rejects_unknown_system(self):
        with self.assertRaises(ValueError):
            cli.retrieve("سؤال", cli.DEMO_CORPUS, system="magic")

    def test_retrieve_empty_query(self):
        self.assertEqual(cli.retrieve("؟؟؟", cli.DEMO_CORPUS), [])

    def test_rag_answer_has_citations(self):
        result = cli.rag_ask("ما الاسترجاع المعزز بالتوليد؟",
                             cli.DEMO_CORPUS, system="bm25")
        self.assertFalse(result["abstained"])
        self.assertIn("[doc-02]", result["answer"])
        self.assertTrue(result["citations"])
        self.assertEqual(result["citations"][0]["id"], "doc-02")

    def test_rag_abstains_on_unanswerable(self):
        result = cli.rag_ask("ما سعر تذكرة الطيران إلى القاهرة غدًا؟",
                             cli.DEMO_CORPUS, system="tfidf")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])

    def test_rag_english_question_retrieves(self):
        result = cli.rag_ask("What is retrieval augmented generation?",
                             cli.DEMO_CORPUS, system="keyword")
        self.assertFalse(result["abstained"])


class TestEvaluation(unittest.TestCase):
    def test_evaluate_system_metrics_in_range(self):
        result = cli.evaluate_system("tfidf")
        for key in ("recall_at_1", "recall_at_3", "mrr", "keyword_f1",
                    "abstention_accuracy"):
            self.assertGreaterEqual(result[key], 0.0, key)
            self.assertLessEqual(result[key], 1.0, key)
        self.assertEqual(result["questions"], len(cli.DEMO_QA))
        self.assertGreaterEqual(result["recall_at_3"],
                                result["recall_at_1"])

    def test_evaluate_all_leaderboard_sorted(self):
        result = cli.evaluate_all()
        board = result["leaderboard"]
        self.assertEqual({row["system"] for row in board}, set(cli.SYSTEMS))
        mrrs = [row["mrr"] for row in board]
        self.assertEqual(mrrs, sorted(mrrs, reverse=True))
        self.assertIn("demo", result["dataset"])

    def test_abstention_is_perfect_on_demo_set(self):
        for system in cli.SYSTEMS:
            with self.subTest(system=system):
                self.assertEqual(
                    cli.evaluate_system(system)["abstention_accuracy"], 1.0)


class TestOcr(unittest.TestCase):
    def correct(self, text: str) -> dict:
        return cli.ocr_correct(text, use_adapter=False)

    def test_corrects_teh_and_yeh_confusions(self):
        result = self.correct("الذكاء الاصطناعى يعالج اللغه العربيه")
        self.assertEqual(result["corrected"],
                         "الذكاء الاصطناعي يعالج اللغة العربية")
        self.assertTrue(result["changed"])
        self.assertEqual(len(result["corrections"]), 3)

    def test_all_demo_pairs_corrected_exactly(self):
        for corrupted, expected in cli.DEMO_OCR_PAIRS:
            with self.subTest(corrupted=corrupted):
                self.assertEqual(self.correct(corrupted)["corrected"], expected)

    def test_clean_text_unchanged(self):
        result = self.correct("النص الصحيح يبقى كما هو")
        self.assertFalse(result["changed"])
        self.assertEqual(result["corrections"], [])

    def test_does_not_overcorrect_short_words(self):
        # من must not become أن via a generic edit-distance guess.
        result = self.correct("الصفحة الأولى من الكتاب")
        self.assertIn("من", result["corrected"].split())


class TestSpeechMetrics(unittest.TestCase):
    def test_wer_identical_is_zero(self):
        result = cli.word_error_rate("ذهب الطالب إلى الجامعة",
                                     "ذهب الطالب إلى الجامعة")
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["errors"], 0)

    def test_wer_deletion(self):
        result = cli.word_error_rate("الطقس اليوم مشمس والجو لطيف",
                                     "الطقس اليوم مشمس والجو")
        self.assertEqual(result["deletions"], 1)
        self.assertAlmostEqual(result["wer"], 0.2)

    def test_wer_substitution_and_insertion(self):
        sub = cli.word_error_rate("بعد عشر دقائق", "بعد عشرين دقائق")
        self.assertEqual(sub["substitutions"], 1)
        ins = cli.word_error_rate("افتح الباب", "افتح الباب الآن")
        self.assertEqual(ins["insertions"], 1)

    def test_cer_sees_teh_heh_difference(self):
        # ة/ه must count as an error by default (OCR/ASR evaluation).
        self.assertGreater(cli.char_error_rate("المدرسة", "المدرسه")["cer"], 0)
        self.assertEqual(
            cli.char_error_rate("المدرسة", "المدرسه", fold=True)["cer"], 0.0)

    def test_speech_demo_metrics(self):
        metrics = cli.speech_demo_metrics()
        self.assertEqual(metrics["pairs"], len(cli.DEMO_SPEECH_PAIRS))
        self.assertTrue(0 < metrics["wer"] < 1)
        self.assertIn("no ASR model", metrics["note"])


class TestBenchmarksAndModules(unittest.TestCase):
    def test_run_benchmarks_shape(self):
        results = cli.run_benchmarks(iterations=3)
        for key in ("corpus_stats", "dialect", "ocr_correct",
                    "rag_keyword", "rag_tfidf", "rag_bm25"):
            self.assertIn(key, results)
            self.assertGreaterEqual(results[key]["ms_per_op"], 0)
            self.assertEqual(results[key]["iterations"], 3)

    def test_run_benchmarks_rejects_zero_iterations(self):
        with self.assertRaises(ValueError):
            cli.run_benchmarks(iterations=0)

    def test_module_status_never_raises(self):
        status = cli.module_status()
        self.assertEqual(set(status["areas"]),
                         {"corpus", "dialect", "rag", "retrieval",
                          "evaluation", "ocr", "speech"})
        for info in status["areas"].values():
            self.assertIn("available", info)
            self.assertIn("engine", info)

    def test_benchmark_runner_writes_outputs(self):
        spec = importlib.util.spec_from_file_location(
            "run_benchmarks", ROOT / "benchmarks" / "run_benchmarks.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            code = module.main(["--out", tmp, "--iterations", "2", "--quiet"])
            self.assertEqual(code, 0)
            results = json.loads(
                (Path(tmp) / "results.json").read_text(encoding="utf-8"))
            markdown = (Path(tmp) / "results.md").read_text(encoding="utf-8")
        for section in ("corpus", "retrieval_rag", "dialect", "ocr",
                        "speech", "timing", "modules"):
            self.assertIn(section, results)
        self.assertIn("No foundation model", results["scope"])
        self.assertIn("| bm25 |", markdown)
        self.assertIn("leaderboard", markdown.lower())


class TestCliSubprocess(unittest.TestCase):
    def test_corpus_stats_json(self):
        proc = run_cli("corpus", "stats", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertGreater(payload["documents"], 0)
        self.assertIn("dataset", payload)

    def test_dialect_json(self):
        proc = run_cli("dialect", "أنا عايز أروح دلوقتي علشان الجو حر أوي",
                       "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["dialect"], "egyptian")
        self.assertIn("confidence", payload)

    def test_rag_ask_bm25_json(self):
        proc = run_cli("rag", "ask", "ما الاسترجاع المعزز بالتوليد؟",
                       "--system", "bm25", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("answer", payload)
        self.assertIn("abstained", payload)

    def test_eval_run_leaderboard(self):
        proc = run_cli("eval", "run")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for system in cli.SYSTEMS:
            self.assertIn(system, proc.stdout)

    def test_ocr_correct_json(self):
        proc = run_cli("ocr", "correct", "اللغه العربيه", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertIn("corrected", payload)
        self.assertIn("corrections", payload)

    def test_bench_and_modules(self):
        proc = run_cli("bench", "--iterations", "2", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("rag_tfidf", json.loads(proc.stdout))
        proc = run_cli("modules", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("areas", json.loads(proc.stdout))

    def test_missing_corpus_file_is_clean_error(self):
        proc = run_cli("corpus", "stats", "--corpus", "/nonexistent/x.jsonl")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error", proc.stderr)

    def test_help_lists_commands(self):
        proc = run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        for command in ("corpus", "dialect", "rag", "eval", "ocr", "bench"):
            self.assertIn(command, proc.stdout)


class TestDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        cls.js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        cls.css = (ROOT / "web" / "styles.css").read_text(encoding="utf-8")

    def test_rtl_arabic_default(self):
        self.assertIn('<html lang="ar" dir="rtl">', self.html)

    def test_all_six_tabs_present(self):
        for tab in ("corpus", "dialect", "rag", "eval", "ocr", "speech"):
            self.assertIn(f'data-tab="{tab}"', self.html)
            self.assertIn(f'id="panel-{tab}"', self.html)

    def test_no_external_assets(self):
        for name, content in (("html", self.html), ("js", self.js),
                              ("css", self.css)):
            with self.subTest(file=name):
                self.assertNotIn("http://", content)
                self.assertNotIn("https://", content)
                self.assertNotIn("@import", content)
        self.assertIn('href="styles.css"', self.html)
        self.assertIn('src="app.js"', self.html)

    def test_charts_canvas_and_svg(self):
        self.assertIn("<canvas", self.html)
        self.assertIn("<svg", self.html)
        self.assertIn("barChart", self.js)
        self.assertIn("donutChart", self.js)
        self.assertIn("groupedBarChart", self.js)

    def test_demo_data_labelled_honestly(self):
        self.assertIn("بيانات تجريبية", self.html)
        self.assertIn("لا تُدرَّب هنا أي نماذج أساس", self.html)
        self.assertIn("demo", self.js.lower())
        self.assertIn("No foundation model", self.js)

    def test_bilingual_i18n_and_theme(self):
        self.assertIn("langToggle", self.html)
        self.assertIn("themeToggle", self.html)
        self.assertIn('dir = lang === "ar" ? "rtl" : "ltr"', self.js)
        self.assertIn('[data-theme="dark"]', self.css)

    def test_embedded_demo_corpus_and_leaderboard(self):
        self.assertIn("DEMO_DOCS", self.js)
        self.assertIn("LEADERBOARD", self.js)
        for system in ("bm25", "tfidf", "keyword"):
            self.assertIn(system, self.js)


class TestDocs(unittest.TestCase):
    def test_readme_and_docs_exist_and_are_honest(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        english = (ROOT / "docs" / "en.md").read_text(encoding="utf-8")
        arabic = (ROOT / "docs" / "ar.md").read_text(encoding="utf-8")
        self.assertIn("foundation model", readme)
        self.assertIn("demo", readme.lower())
        self.assertIn("what it is not", english)
        self.assertIn("نموذجًا أساسًا", arabic)
        for command in ("corpus stats", "dialect", "rag ask", "eval run",
                        "ocr correct", "bench"):
            self.assertIn(command, readme)


if __name__ == "__main__":
    unittest.main()
