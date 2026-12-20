"""Tests for arabic_ai.metrics (stdlib unittest, no network)."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai import metrics as m  # noqa: E402


class TestNormalize(unittest.TestCase):
    def test_strips_diacritics(self):
        self.assertEqual(m.normalize_arabic("السَّلَامُ عَلَيْكُم"), "السلام عليكم")

    def test_unifies_alef_forms(self):
        self.assertEqual(m.normalize_arabic("أإآا"), "اااا")

    def test_unifies_ya_and_teh_marbuta(self):
        self.assertEqual(m.normalize_arabic("مدرسة كبرى"), "مدرسه كبري")

    def test_unifies_arabic_indic_digits(self):
        self.assertEqual(m.normalize_arabic("عام ٢٠٢٤"), "عام 2024")

    def test_strips_tatweel(self):
        self.assertEqual(m.normalize_arabic("الســـلام"), "السلام")

    def test_none_and_empty(self):
        self.assertEqual(m.normalize_arabic(None), "")
        self.assertEqual(m.normalize_arabic("   "), "")

    def test_strip_punctuation_option(self):
        self.assertEqual(
            m.normalize_arabic("مرحبا، بالعالم!", strip_punctuation=True),
            "مرحبا بالعالم",
        )

    def test_tokenize_drops_punctuation(self):
        self.assertEqual(m.tokenize("ذهب الولد، إلى المدرسة."),
                         ["ذهب", "الولد", "الي", "المدرسه"])

    def test_split_sentences_arabic(self):
        parts = m.split_sentences("ذهب الولد إلى المدرسة. هل رجع؟ نعم رجع!")
        self.assertEqual(len(parts), 3)

    def test_extract_numbers(self):
        self.assertEqual(m.extract_numbers("في عام ٢٠٢٠ وبلغ 3.5 مليون"),
                         ["2020", "3.5"])

    def test_estimate_tokens_positive(self):
        self.assertGreater(m.estimate_tokens("هذا نص عربي طويل نسبيا"), 3)
        self.assertEqual(m.estimate_tokens(""), 0)


class TestBasicMetrics(unittest.TestCase):
    def test_exact_match_normalised(self):
        self.assertEqual(m.exact_match("القاهرة", "القاهره"), 1.0)
        self.assertEqual(m.exact_match("القاهرة", "الجيزة"), 0.0)

    def test_accuracy(self):
        self.assertAlmostEqual(m.accuracy(["A", "B", "C"], ["A", "X", "C"]), 2 / 3)
        self.assertEqual(m.accuracy([], []), 0.0)
        with self.assertRaises(ValueError):
            m.accuracy([1], [1, 2])

    def test_token_f1_identical_and_disjoint(self):
        self.assertEqual(m.token_f1("ذهب الولد", "ذهب الولد"), 1.0)
        self.assertEqual(m.token_f1("ذهب الولد", "جاء الرجل"), 0.0)

    def test_token_f1_partial(self):
        p, r, f1 = m.token_precision_recall_f1("ذهب الولد إلى المدرسة",
                                               "ذهب الولد إلى البيت")
        self.assertAlmostEqual(p, 0.75)
        self.assertAlmostEqual(r, 0.75)
        self.assertAlmostEqual(f1, 0.75)

    def test_char_f1_morphology_partial_credit(self):
        score = m.char_f1("المدرسة", "المدرسه")  # normalised identical
        self.assertEqual(score, 1.0)
        self.assertGreater(m.char_f1("يكتبون", "يكتب"), 0.5)

    def test_edit_distance_and_similarity(self):
        self.assertEqual(m.edit_distance("kitten", "sitting"), 3)
        self.assertEqual(m.edit_similarity("القاهرة", "القاهرة"), 1.0)
        self.assertLess(m.edit_similarity("القاهرة", "الرياض"), 0.8)

    def test_wer_cer(self):
        self.assertEqual(m.word_error_rate("ذهب الولد", "ذهب الولد"), 0.0)
        self.assertAlmostEqual(m.word_error_rate("ذهب الرجل", "ذهب الولد"), 0.5)
        self.assertEqual(m.character_error_rate("", "abc"), 1.0)

    def test_perplexity(self):
        self.assertAlmostEqual(m.perplexity([math.log(0.5)] * 4), 2.0)
        with self.assertRaises(ValueError):
            m.perplexity([])


class TestGenerationMetrics(unittest.TestCase):
    REF = "ذهب الطلاب إلى المكتبة لاستعارة الكتب الجديدة"

    def test_bleu_identical_is_one(self):
        self.assertAlmostEqual(m.sentence_bleu(self.REF, self.REF), 1.0, places=6)

    def test_bleu_disjoint_near_zero(self):
        self.assertLess(m.sentence_bleu("السماء صافية اليوم جدا", self.REF), 0.35)

    def test_bleu_no_smoothing_short(self):
        self.assertEqual(m.sentence_bleu("ذهب", self.REF, smoothing=0), 0.0)

    def test_corpus_bleu(self):
        preds = [self.REF, "القطة نائمة تحت الشجرة الكبيرة"]
        refs = [self.REF, "القطة نائمة تحت الشجرة الكبيرة"]
        self.assertAlmostEqual(m.corpus_bleu(preds, refs), 1.0, places=6)
        self.assertEqual(m.corpus_bleu([""], ["نص"]), 0.0)

    def test_rouge_n(self):
        self.assertEqual(m.rouge_n(self.REF, self.REF, 1)["f1"], 1.0)
        self.assertEqual(m.rouge_n(self.REF, self.REF, 2)["f1"], 1.0)
        self.assertLess(m.rouge_n("ذهب الطلاب", self.REF, 1)["recall"], 0.5)

    def test_rouge_l(self):
        self.assertEqual(m.rouge_l(self.REF, self.REF)["f1"], 1.0)
        # subsequence preserved despite an inserted word
        score = m.rouge_l("ذهب كل الطلاب إلى المكتبة", "ذهب الطلاب إلى المكتبة")
        self.assertGreater(score["f1"], 0.85)
        self.assertEqual(m.rouge_l("", "")["f1"], 1.0)

    def test_chrf(self):
        self.assertAlmostEqual(m.chr_f(self.REF, self.REF), 1.0, places=6)
        self.assertGreater(m.chr_f("المكتبة", "المكتبات"), 0.5)
        self.assertEqual(m.chr_f("", "نص"), 0.0)
        self.assertEqual(m.chr_f("", ""), 1.0)


class TestCalibration(unittest.TestCase):
    def test_perfect_calibration_low_ece(self):
        confs = [0.9] * 10
        correct = [True] * 9 + [False]
        self.assertAlmostEqual(
            m.expected_calibration_error(confs, correct), 0.0, places=6)

    def test_overconfidence_high_ece(self):
        confs = [0.99] * 10
        correct = [True] * 5 + [False] * 5
        self.assertGreater(m.expected_calibration_error(confs, correct), 0.4)
        self.assertGreater(m.maximum_calibration_error(confs, correct), 0.4)

    def test_brier(self):
        self.assertAlmostEqual(m.brier_score([1.0, 0.0], [True, False]), 0.0)
        self.assertAlmostEqual(m.brier_score([0.5, 0.5], [True, False]), 0.25)

    def test_reliability_bins(self):
        bins = m.reliability_bins([0.05, 0.95, 0.99], [False, True, True])
        self.assertEqual(len(bins), 10)
        self.assertEqual(bins[9].count, 2)
        self.assertEqual(bins[9].accuracy, 1.0)

    def test_confidence_validation(self):
        with self.assertRaises(ValueError):
            m.expected_calibration_error([1.5], [True])
        self.assertEqual(m.expected_calibration_error([], []), 0.0)


class TestLatencyCostStats(unittest.TestCase):
    def test_percentile(self):
        vals = list(range(1, 101))
        self.assertAlmostEqual(m.percentile(vals, 50), 50.5)
        self.assertAlmostEqual(m.percentile(vals, 95), 95.05)
        self.assertEqual(m.percentile([], 50), 0.0)
        with self.assertRaises(ValueError):
            m.percentile(vals, 101)

    def test_latency_stats(self):
        stats = m.latency_stats([10, 20, 30, 40, 1000])
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["max"], 1000)
        self.assertGreater(stats["p95"], stats["p50"])
        self.assertEqual(m.latency_stats([])["mean"], 0.0)

    def test_cost(self):
        self.assertAlmostEqual(
            m.cost_usd(1000, 500, price_per_1k_prompt=0.01,
                       price_per_1k_completion=0.03), 0.025)
        self.assertEqual(m.cost_usd(100, 100), 0.0)

    def test_confusion_and_kappa(self):
        matrix = m.confusion_matrix(["A", "B", "B"], ["A", "A", "B"])
        self.assertEqual(matrix["A"]["B"], 1)
        self.assertEqual(m.cohens_kappa(["A", "B"], ["A", "B"]), 1.0)
        self.assertLess(m.cohens_kappa(["A", "A", "B", "B"],
                                       ["A", "B", "A", "B"]), 0.1)

    def test_mcnemar(self):
        result = m.mcnemar_test([True] * 20, [False] * 20)
        self.assertEqual(result["b"], 20)
        self.assertLess(result["p_value"], 0.001)
        same = m.mcnemar_test([True, False], [True, False])
        self.assertEqual(same["p_value"], 1.0)

    def test_bootstrap_ci_contains_mean_and_reproducible(self):
        vals = [0.2, 0.4, 0.6, 0.8, 1.0] * 4
        ci1 = m.bootstrap_ci(vals, n_resamples=500, seed=7)
        ci2 = m.bootstrap_ci(vals, n_resamples=500, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1.lower, ci1.mean)
        self.assertGreaterEqual(ci1.upper, ci1.mean)
        self.assertEqual(m.bootstrap_ci([]).mean, 0.0)

    def test_paired_bootstrap_diff(self):
        diff = m.paired_bootstrap_diff([1.0] * 30, [0.5] * 30,
                                       n_resamples=500)
        self.assertAlmostEqual(diff["mean_diff"], 0.5)
        self.assertTrue(diff["significant"])
        null = m.paired_bootstrap_diff([0.5, 0.6] * 10, [0.5, 0.6] * 10,
                                       n_resamples=200)
        self.assertFalse(null["significant"])


class TestHallucination(unittest.TestCase):
    SOURCE = ("افتتحت الجامعة مختبرًا للذكاء الاصطناعي عام 2020 في القاهرة. "
              "يعمل في المختبر خمسون باحثًا على معالجة اللغة العربية.")

    def test_faithful_summary_supported(self):
        report = m.hallucination_report(
            "افتتحت الجامعة مختبرًا للذكاء الاصطناعي في القاهرة.", self.SOURCE)
        self.assertEqual(report.unsupported_rate, 0.0)
        self.assertEqual(report.faithfulness, 1.0)

    def test_invented_number_flagged(self):
        report = m.hallucination_report(
            "افتتح المختبر عام 1999 ويعمل فيه ألف باحث.", self.SOURCE)
        self.assertGreater(report.n_unsupported, 0)
        self.assertTrue(any(c.unsupported_numbers for c in report.claims))

    def test_invented_content_flagged(self):
        report = m.hallucination_report(
            "سافر الفريق إلى المريخ على متن صاروخ ضخم.", self.SOURCE)
        self.assertEqual(report.unsupported_rate, 1.0)

    def test_negation_flip_flagged(self):
        report = m.hallucination_report(
            "لم تفتتح الجامعة مختبرًا للذكاء الاصطناعي في القاهرة.", self.SOURCE)
        self.assertTrue(any(c.negation_mismatch for c in report.claims))

    def test_clitic_support_matching(self):
        # والمدينة / بالمدينة should count as supported by المدينة
        claims = m.unsupported_claims(
            "زار الوفد بالمدينة القديمة.", "تقع المدينة القديمة على النهر.")
        self.assertGreater(claims[0].support_ratio, 0.3)

    def test_empty_generation(self):
        report = m.hallucination_report("", self.SOURCE)
        self.assertEqual(report.n_claims, 0)
        self.assertEqual(report.faithfulness, 1.0)

    def test_report_to_dict(self):
        d = m.hallucination_report("نص ما.", self.SOURCE).to_dict()
        self.assertIn("unsupported_rate", d)
        self.assertIn("heuristic", d["method"])


class TestAggregation(unittest.TestCase):
    def test_mean_and_weighted(self):
        self.assertEqual(m.mean([]), 0.0)
        self.assertAlmostEqual(m.weighted_mean([(1.0, 3), (0.0, 1)]), 0.75)

    def test_aggregate_metric_dicts(self):
        agg = m.aggregate_metric_dicts([{"a": 1.0, "b": 0.0}, {"a": 0.0}])
        self.assertEqual(agg["a"], 0.5)
        self.assertEqual(agg["b"], 0.0)


if __name__ == "__main__":
    unittest.main()
