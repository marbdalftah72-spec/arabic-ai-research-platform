"""Tests for arabic_ai.eval_harness (stdlib unittest, mock models only)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai import eval_harness as eh  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "eval_tasks.jsonl"
FAST = eh.EvalConfig(bootstrap_resamples=200)


def mcq_item(gold="B"):
    return eh.EvalItem(
        id="t-mcq", task="mcq", prompt="ما عاصمة مصر؟", gold=gold,
        choices=["الإسكندرية", "القاهرة", "الجيزة", "المنصورة"],
        meta={"dialect": "msa", "difficulty": "easy", "domain": "geography"},
    )


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = eh.load_items(DATA)

    def test_at_least_120_items(self):
        self.assertGreaterEqual(len(self.items), 120)

    def test_all_task_families_present(self):
        stats = eh.dataset_stats(self.items)
        for task in ("mcq", "qa", "summarization", "translation", "dialect"):
            self.assertGreaterEqual(stats["by_task"][task], 20, task)

    def test_dialects_covered(self):
        stats = eh.dataset_stats(self.items)
        for dialect in ("egyptian", "levantine", "gulf", "maghrebi", "msa"):
            self.assertIn(dialect, stats["by_dialect"])

    def test_gold_letters_reasonably_balanced(self):
        letters = eh.dataset_stats(self.items)["gold_letters"]
        self.assertEqual(set(letters), {"A", "B", "C", "D"})
        self.assertGreater(min(letters.values()) / max(letters.values()), 0.4)

    def test_unique_ids_and_valid(self):
        eh.validate_items(self.items)  # must not raise
        self.assertEqual(len({i.id for i in self.items}), len(self.items))

    def test_translation_both_directions(self):
        dirs = {i.meta.get("direction") for i in self.items
                if i.task is eh.TaskType.TRANSLATION}
        self.assertEqual(dirs, {"ar-en", "en-ar"})

    def test_dialect_subtypes(self):
        subs = {i.subtype for i in self.items if i.task is eh.TaskType.DIALECT}
        self.assertEqual(subs, {"classify", "convert"})

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = eh.save_items(self.items[:10], Path(tmp) / "x.jsonl")
            loaded = eh.load_items(path)
            self.assertEqual([i.id for i in loaded],
                             [i.id for i in self.items[:10]])

    def test_filter_and_sample(self):
        mcqs = eh.filter_items(self.items, tasks=["mcq"])
        self.assertTrue(all(i.task is eh.TaskType.MCQ for i in mcqs))
        egy = eh.filter_items(self.items, dialects=["egyptian"])
        self.assertTrue(egy and all(i.dialect == "egyptian" for i in egy))
        sample = eh.sample_items(self.items, 25, seed=3)
        self.assertEqual(len(sample), 25)
        self.assertEqual({i.task for i in sample},
                         {i.task for i in self.items})  # stratified
        self.assertEqual(len(eh.sample_items(self.items, 10_000)),
                         len(self.items))


class TestItemValidation(unittest.TestCase):
    def test_bad_gold_letter_rejected(self):
        with self.assertRaises(ValueError):
            mcq_item(gold="Z")

    def test_choice_item_needs_choices(self):
        with self.assertRaises(ValueError):
            eh.EvalItem(id="x", task="mcq", prompt="س؟", gold="A", choices=["واحد"])

    def test_summarization_needs_context(self):
        with self.assertRaises(ValueError):
            eh.EvalItem(id="x", task="summarization", prompt="لخص", gold="ملخص")

    def test_unknown_task_rejected(self):
        with self.assertRaises(ValueError):
            eh.TaskType.coerce("essay")

    def test_arabic_gold_letter_normalised(self):
        self.assertEqual(mcq_item(gold="ب").gold, "B")

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            eh.validate_items([mcq_item(), mcq_item()])


class TestPromptAndExtraction(unittest.TestCase):
    def test_prompt_contains_choices_and_context(self):
        prompt = eh.build_prompt(mcq_item())
        self.assertIn("أ) الإسكندرية", prompt)
        self.assertIn("د) المنصورة", prompt)
        qa = eh.EvalItem(id="q", task="qa", prompt="متى؟", gold="2002",
                         context="افتتح عام 2002.")
        self.assertIn("افتتح عام 2002", eh.build_prompt(qa))

    def test_prompt_ask_confidence(self):
        self.assertIn("الثقة", eh.build_prompt(mcq_item(), ask_confidence=True))

    def test_extract_choice_latin_and_arabic(self):
        item = mcq_item()
        self.assertEqual(eh.extract_choice("B", item), "B")
        self.assertEqual(eh.extract_choice("الإجابة: ب", item), "B")
        self.assertEqual(eh.extract_choice("ب) القاهرة", item), "B")
        self.assertEqual(eh.extract_choice("Answer: C", item), "C")

    def test_extract_choice_by_text(self):
        self.assertEqual(eh.extract_choice("القاهرة", mcq_item()), "B")
        self.assertEqual(
            eh.extract_choice("العاصمة هي القاهرة بالتأكيد", mcq_item()), "B")

    def test_extract_choice_none(self):
        self.assertIsNone(eh.extract_choice("لا أعرف", mcq_item()))
        self.assertIsNone(eh.extract_choice("", mcq_item()))

    def test_extract_confidence(self):
        self.assertAlmostEqual(eh.extract_confidence("ب\nالثقة: 0.8"), 0.8)
        self.assertAlmostEqual(eh.extract_confidence("confidence: 75%"), 0.75)
        self.assertIsNone(eh.extract_confidence("ب فقط"))
        self.assertEqual(eh.strip_confidence_line("ب\nالثقة: 0.8"), "ب")


class TestAdapters(unittest.TestCase):
    def test_callable_adapter_variants(self):
        a = eh.CallableAdapter(lambda prompt: "ب", name="fn1")
        self.assertEqual(a.generate("س", mcq_item()).text, "ب")
        b = eh.CallableAdapter(lambda prompt, item: {"text": "ج",
                                                     "confidence": 0.7})
        resp = b.generate("س", mcq_item())
        self.assertEqual((resp.text, resp.confidence), ("ج", 0.7))

    def test_mock_oracle_and_first(self):
        item = mcq_item()
        self.assertEqual(
            eh.extract_choice(eh.MockAdapter("oracle").generate("", item).text,
                              item), "B")
        self.assertEqual(
            eh.extract_choice(eh.MockAdapter("first").generate("", item).text,
                              item), "A")

    def test_mock_random_deterministic_per_item(self):
        item = mcq_item()
        r1 = eh.MockAdapter("random", seed=5).generate("", item).text
        r2 = eh.MockAdapter("random", seed=5).generate("", item).text
        self.assertEqual(r1, r2)

    def test_mock_noisy_oracle_noise_extremes(self):
        item = mcq_item()
        perfect = eh.MockAdapter("noisy_oracle", noise=0.0)
        self.assertEqual(eh.extract_choice(perfect.generate("", item).text,
                                           item), "B")
        always_wrong = eh.MockAdapter("noisy_oracle", noise=1.0)
        self.assertNotEqual(
            eh.extract_choice(always_wrong.generate("", item).text, item), "B")

    def test_mock_keyword_and_echo(self):
        item = mcq_item()
        resp = eh.MockAdapter("keyword").generate("", item)
        self.assertIn(eh.extract_choice(resp.text, item), "ABCD")
        echo = eh.MockAdapter("echo").generate("سطر أول\nسطر أخير", item)
        self.assertEqual(echo.text, "سطر أخير")

    def test_mock_bad_strategy(self):
        with self.assertRaises(ValueError):
            eh.MockAdapter("psychic")

    def test_make_mock_spec(self):
        adapter = eh.make_mock("noisy_oracle:0.2")
        self.assertEqual(adapter.strategy, "noisy_oracle")
        self.assertAlmostEqual(adapter.noise, 0.2)

    def test_http_stub_offline(self):
        adapter = eh.HTTPAdapter(stub=True, stub_reply="ب) القاهرة")
        resp = adapter.generate("سؤال", mcq_item())
        self.assertEqual(resp.text, "ب) القاهرة")
        self.assertTrue(resp.raw["stub"])

    def test_http_missing_key_raises(self):
        adapter = eh.HTTPAdapter(api_key_env="ARABIC_AI_TEST_MISSING_KEY")
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                adapter.generate("سؤال")

    def test_http_transport_injection(self):
        seen = {}

        def transport(url, payload, headers):
            seen.update(url=url, payload=payload, headers=headers)
            return {"choices": [{"message": {"content": "ب) القاهرة"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3}}

        adapter = eh.HTTPAdapter(model="test-model", transport=transport)
        with mock.patch.dict(os.environ, {"ARABIC_AI_API_KEY": "sk-test"}):
            resp = adapter.generate("ما عاصمة مصر؟", mcq_item())
        self.assertEqual(resp.text, "ب) القاهرة")
        self.assertEqual(resp.prompt_tokens, 10)
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["payload"]["model"], "test-model")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer sk-test")

    def test_http_parse_bad_response(self):
        with self.assertRaises(RuntimeError):
            eh.HTTPAdapter.parse_response({"nope": True})


class TestScoring(unittest.TestCase):
    def test_score_mcq(self):
        scores, primary = eh.score_item(mcq_item(), "ب) القاهرة")
        self.assertEqual((scores["accuracy"], primary), (1.0, 1.0))
        scores, primary = eh.score_item(mcq_item(), "أ) الإسكندرية")
        self.assertEqual(primary, 0.0)

    def test_score_qa(self):
        item = eh.EvalItem(id="q", task="qa", prompt="ما العاصمة؟",
                           gold="القاهرة")
        scores, primary = eh.score_item(item, "القاهرة")
        self.assertEqual(scores["exact_match"], 1.0)
        self.assertEqual(primary, 1.0)

    def test_score_summarization_faithfulness(self):
        item = eh.EvalItem(
            id="s", task="summarization", prompt="لخص",
            gold="افتتحت الجامعة مختبرًا للذكاء الاصطناعي",
            context="افتتحت الجامعة مختبرًا للذكاء الاصطناعي عام 2020.")
        scores, primary = eh.score_item(
            item, "افتتحت الجامعة مختبرًا للذكاء الاصطناعي عام 2020")
        self.assertGreater(primary, 0.7)
        self.assertIn("faithfulness", scores)
        bad, _ = eh.score_item(item, "سافر الفريق إلى المريخ عام 1999")
        self.assertLess(bad["faithfulness"], 1.0)

    def test_score_translation(self):
        item = eh.EvalItem(id="t", task="translation", prompt="المعرفة قوة",
                           gold="Knowledge is power",
                           meta={"direction": "ar-en"})
        scores, primary = eh.score_item(item, "Knowledge is power")
        self.assertAlmostEqual(primary, 1.0, places=6)
        self.assertIn("bleu", scores)

    def test_score_dialect_convert(self):
        item = eh.EvalItem(id="d", task="dialect", prompt="عايز أروح دلوقتي",
                           gold="أريد الذهاب الآن",
                           meta={"subtype": "convert", "dialect": "egyptian"})
        _, primary = eh.score_item(item, "أريد الذهاب الآن")
        self.assertEqual(primary, 1.0)


class TestRunnerAndLeaderboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = eh.load_items(DATA)
        cls.oracle = eh.run_eval(eh.MockAdapter("oracle"), cls.items, FAST)
        cls.noisy = eh.run_eval(
            eh.MockAdapter("noisy_oracle", noise=0.3), cls.items, FAST)
        cls.random = eh.run_eval(eh.MockAdapter("random"), cls.items, FAST)

    def test_oracle_is_ceiling(self):
        self.assertEqual(self.oracle.overall, 1.0)
        self.assertEqual(self.oracle.accuracy, 1.0)
        self.assertEqual(len(self.oracle.errors), 0)

    def test_ordering_oracle_noisy_random(self):
        self.assertGreater(self.oracle.overall, self.noisy.overall)
        self.assertGreater(self.noisy.overall, self.random.overall)

    def test_summary_shape(self):
        summary = self.noisy.summary(bootstrap_resamples=200)
        for key in ("overall_primary", "overall_ci95", "by_task", "by_dialect",
                    "calibration", "latency_ms", "total_cost_usd"):
            self.assertIn(key, summary)
        self.assertLessEqual(summary["overall_ci95"][0],
                             summary["overall_primary"])
        self.assertIsNotNone(summary["calibration"]["ece"])
        self.assertGreater(summary["latency_ms"]["p95"], 0)

    def test_by_task_and_meta(self):
        by_task = self.oracle.by_task()
        self.assertEqual(set(by_task),
                         {"mcq", "qa", "summarization", "translation", "dialect"})
        self.assertIn("egyptian", self.oracle.by_meta("dialect"))

    def test_leaderboard_ranking_and_rendering(self):
        entries = eh.build_leaderboard(
            [self.random, self.oracle, self.noisy], bootstrap_resamples=200)
        self.assertEqual([e.model for e in entries],
                         ["mock-oracle", "mock-noisy_oracle", "mock-random"])
        self.assertEqual([e.rank for e in entries], [1, 2, 3])
        md = eh.leaderboard_markdown(entries)
        self.assertIn("| 1 | mock-oracle | 1.000 |", md)
        parsed = json.loads(eh.leaderboard_json(entries))
        self.assertEqual(parsed["leaderboard"][0]["model"], "mock-oracle")

    def test_compare_runs(self):
        comp = eh.compare_runs(self.oracle, self.noisy,
                               bootstrap_resamples=200)
        self.assertEqual(comp.n_shared, len(self.items))
        self.assertGreater(comp.mean_diff, 0)
        self.assertTrue(comp.significant)
        self.assertEqual(comp.wins_b, 0)
        self.assertIn("mock-oracle vs mock-noisy_oracle", comp.markdown())
        with self.assertRaises(ValueError):
            eh.compare_runs(self.oracle, eh.RunResult(model="empty"))

    def test_adapter_errors_captured_not_raised(self):
        def boom(prompt, item=None):
            raise RuntimeError("model down")

        run = eh.run_eval(eh.CallableAdapter(boom, name="boom"),
                          self.items[:5], FAST)
        self.assertEqual(len(run.errors), 5)
        self.assertEqual(run.overall, 0.0)

    def test_retries_recover(self):
        calls = {"n": 0}

        def flaky(prompt, item=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient")
            return "ب"

        run = eh.run_eval(eh.CallableAdapter(flaky, name="flaky"),
                          [mcq_item()], eh.EvalConfig(retries=2))
        self.assertEqual(len(run.errors), 0)
        self.assertEqual(run.overall, 1.0)

    def test_parallel_matches_sequential(self):
        items = self.items[:30]
        seq = eh.run_eval(eh.MockAdapter("noisy_oracle"), items, FAST)
        par = eh.run_eval(eh.MockAdapter("noisy_oracle"), items,
                          eh.EvalConfig(max_workers=4, bootstrap_resamples=200))
        self.assertEqual(seq.primary_scores, par.primary_scores)

    def test_cost_accounting(self):
        adapter = eh.MockAdapter("oracle", price_per_1k_prompt=0.01,
                                 price_per_1k_completion=0.03)
        run = eh.run_eval(adapter, self.items[:10], FAST)
        self.assertGreater(run.summary(bootstrap_resamples=100)
                           ["total_cost_usd"], 0)

    def test_confidence_from_reply_text(self):
        adapter = eh.CallableAdapter(lambda p, i=None: "ب\nالثقة: 0.9",
                                     name="confident")
        run = eh.run_eval(adapter, [mcq_item()], FAST)
        self.assertAlmostEqual(run.results[0].confidence, 0.9)
        self.assertEqual(run.calibration()["n"], 1)

    def test_save_run_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.noisy.save_json(Path(tmp) / "run.json")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["model"], "mock-noisy_oracle")
            self.assertEqual(len(data["items"]), len(self.items))


class TestCLI(unittest.TestCase):
    def test_cli_stats_and_mock_run(self):
        self.assertEqual(eh.main(["--data", str(DATA), "--stats-only"]), 0)
        self.assertEqual(
            eh.main(["--data", str(DATA), "--models", "mock:oracle",
                     "mock:random", "--limit", "20"]), 0)

    def test_cli_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = eh.main(["--data", str(DATA), "--models", "mock:oracle",
                          "--limit", "10", "--out-dir", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "leaderboard.md").exists())
            self.assertTrue((Path(tmp) / "leaderboard.json").exists())

    def test_adapter_spec_errors(self):
        with self.assertRaises(ValueError):
            eh._adapter_from_spec("carrier-pigeon:fast")
        self.assertIsInstance(eh._adapter_from_spec("http-stub:m"),
                              eh.HTTPAdapter)


if __name__ == "__main__":
    unittest.main()
