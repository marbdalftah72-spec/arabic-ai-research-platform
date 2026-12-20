"""Smoke tests: every example runs, and the public API stays stable."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("[0-9]*.py"))


class TestExamples(unittest.TestCase):
    def test_examples_exist(self):
        self.assertGreaterEqual(len(EXAMPLES), 4)

    def test_each_example_runs_offline(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        for ex in EXAMPLES:
            with self.subTest(example=ex.name):
                proc = subprocess.run(
                    [sys.executable, str(ex)], capture_output=True,
                    text=True, timeout=60, env=env, cwd=ROOT)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue(proc.stdout.strip())


class TestPublicApi(unittest.TestCase):
    def test_core_exports(self):
        import arabic_ai
        for name in ("normalize_arabic", "word_tokenize", "corpus_stats",
                     "demo_corpus", "load_corpus", "__version__"):
            self.assertTrue(hasattr(arabic_ai, name), name)

    def test_normalize_roundtrip_is_idempotent(self):
        from arabic_ai import normalize_arabic
        once = normalize_arabic("الإسكندريةُ جميلةٌ ١٢٣")
        self.assertEqual(once, normalize_arabic(once))
        self.assertIn("123", once)

    def test_dialect_egyptian_sample(self):
        from arabic_ai.dialect import detect_dialect
        pred = detect_dialect("أنا عايز أروح دلوقتي علشان الجو حر أوي")
        self.assertEqual(pred.dialect, "egyptian")
        self.assertGreater(pred.confidence, 0.5)

    def test_rag_answers_with_citation_and_abstains_on_weak(self):
        from arabic_ai.rag import load_bundled_engine
        engine = load_bundled_engine()
        ans = engine.ask("ما الاسترجاع المعزز بالتوليد؟")
        self.assertFalse(ans.abstained)
        self.assertTrue(ans.citations)
        self.assertTrue(engine.ask("ما عاصمة كوكب المريخ؟").abstained)


if __name__ == "__main__":
    unittest.main()
