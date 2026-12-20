"""Tests for arabic_ai.speech_eval (stdlib unittest; pytest-compatible)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.speech_eval import (  # noqa: E402
    SyntheticHypothesisGenerator,
    align_sequences,
    bootstrap_wer_ci,
    brier_score,
    calibration_bins,
    calibration_report,
    cer,
    corpus_cer,
    corpus_wer,
    expected_calibration_error,
    format_dialect_report,
    latency_stats,
    log_loss,
    maximum_calibration_error,
    nbest_report,
    normalize_arabic,
    number_words_to_digits,
    oracle_wer,
    per_dialect_report,
    real_time_factor,
    score_pair,
    substitution_confusions,
    tokenize_chars,
    tokenize_words,
    wer,
)


class TestNormalization(unittest.TestCase):
    def test_diacritics_removed(self):
        self.assertEqual(normalize_arabic("السَّلَامُ عَلَيْكُمْ"), "السلام عليكم")

    def test_tatweel_removed(self):
        self.assertEqual(normalize_arabic("الســلام"), "السلام")

    def test_alef_hamza_ya_ta_folding(self):
        self.assertEqual(normalize_arabic("إلى المدرسة"), "الي المدرسه")
        self.assertEqual(normalize_arabic("أحمد آمن"), "احمد امن")

    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_arabic("عندي ٥ كتب و٣ اقلام"), "عندي 5 كتب و3 اقلام")

    def test_punctuation_removed(self):
        self.assertEqual(normalize_arabic("مرحبا، كيف حالك؟"), "مرحبا كيف حالك")

    def test_number_words_simple(self):
        self.assertEqual(number_words_to_digits("عندي خمسة كتب"), "عندي 5 كتب")
        self.assertEqual(number_words_to_digits("ثلاثة طلاب"), "3 طلاب")

    def test_number_words_compound_tens(self):
        self.assertEqual(number_words_to_digits("خمسة وعشرون جنيها"), "25 جنيها")
        self.assertEqual(number_words_to_digits("واحد وعشرون طالبا"), "21 طالبا")

    def test_number_words_teens(self):
        self.assertEqual(number_words_to_digits("خمسة عشر يوما"), "15 يوما")
        self.assertEqual(number_words_to_digits("حداشر جنيه"), "11 جنيه")

    def test_number_words_hundreds_thousands_year(self):
        self.assertEqual(number_words_to_digits("ثلاثة آلاف جنيه"), "3000 جنيه")
        self.assertEqual(number_words_to_digits("مئة وخمسون مترا"), "150 مترا")
        self.assertEqual(number_words_to_digits("سنة الفين وثلاثة وعشرين"), "سنة 2023")

    def test_number_words_dialectal(self):
        self.assertEqual(number_words_to_digits("اتنين كيلو"), "2 كيلو")
        self.assertEqual(number_words_to_digits("تلاتة جنيه"), "3 جنيه")

    def test_non_number_wa_words_untouched(self):
        self.assertEqual(number_words_to_digits("ذهب وعاد بسرعة"), "ذهب وعاد بسرعة")

    def test_normalization_can_be_disabled(self):
        self.assertEqual(normalize_arabic("المدرسة", fold_ta_marbuta=False), "المدرسة")
        self.assertEqual(normalize_arabic("خمسة", numbers_to_digits=False), "خمسه")

    def test_tokenizers(self):
        self.assertEqual(tokenize_words("ذهب الطالب إلى المدرسة"),
                         ["ذهب", "الطالب", "الي", "المدرسه"])
        self.assertEqual(tokenize_chars("اب ج"), ["ا", "ب", "ج"])
        self.assertEqual(tokenize_words(""), [])


class TestAlignmentAndWer(unittest.TestCase):
    def test_perfect_match_zero_wer(self):
        self.assertEqual(wer("السلام عليكم", "السلام عليكم"), 0.0)

    def test_normalization_makes_variants_match(self):
        # diacritics + ة/ه + number word vs digit: no errors after norm
        self.assertEqual(wer("عندي خَمْسَة كتب في المدرسة", "عندي 5 كتب في المدرسه"), 0.0)
        self.assertGreater(
            wer("عندي خمسة كتب", "عندي 5 كتب", normalize=False), 0.0)

    def test_substitution_breakdown(self):
        s = score_pair("ذهب الطالب إلى المدرسة", "ذهب الطالب إلى المكتبة")
        self.assertEqual((s.substitutions, s.insertions, s.deletions), (1, 0, 0))
        self.assertAlmostEqual(s.wer, 0.25)
        self.assertEqual(s.hits, 3)

    def test_deletion_and_insertion(self):
        s = score_pair("انا ذاهب الى البيت الان", "انا ذاهب البيت")
        self.assertEqual(s.deletions, 2)
        s2 = score_pair("انا ذاهب", "انا ذاهب الى البيت")
        self.assertEqual(s2.insertions, 2)
        self.assertAlmostEqual(s2.wer, 1.0)

    def test_empty_cases(self):
        self.assertEqual(wer("", ""), 0.0)
        self.assertEqual(wer("", "مرحبا بالعالم"), 2.0)  # insertions penalised
        self.assertEqual(wer("مرحبا بالعالم", ""), 1.0)

    def test_cer(self):
        self.assertEqual(cer("كتاب", "كتاب"), 0.0)
        self.assertAlmostEqual(cer("كتاب", "كتب"), 0.25)
        self.assertLess(cer("ذهب الطالب", "ذهب الطال"), 0.2)

    def test_alignment_ops_and_render(self):
        al = align_sequences(["a", "b", "c"], ["a", "x", "c", "d"])
        self.assertEqual([op for op, _, _ in al.ops],
                         ["hit", "sub", "hit", "ins"])
        self.assertIn("REF:", al.render())
        self.assertEqual(al.errors, 2)

    def test_corpus_micro_vs_macro(self):
        pairs = [("واحد اثنان ثلاثة اربعة", "واحد اثنان ثلاثة اربعة"),
                 ("مرحبا", "اهلا")]
        result = corpus_wer(pairs, numbers_to_digits=False)
        self.assertAlmostEqual(result["micro"], 1 / 5)
        self.assertAlmostEqual(result["macro"], 0.5)
        self.assertEqual(result["utterances"], 2)

    def test_corpus_cer(self):
        result = corpus_cer([("كتاب", "كتب"), ("قلم", "قلم")])
        self.assertAlmostEqual(result["micro"], 1 / 7)

    def test_bootstrap_ci_contains_point(self):
        pairs = [("ذهب الطالب الى المدرسة", "ذهب الطالب الى المكتبه")] * 10 \
            + [("السلام عليكم ورحمة الله", "السلام عليكم ورحمة الله")] * 10
        point, lo, hi = bootstrap_wer_ci(pairs, n_resamples=300, seed=1)
        self.assertLessEqual(lo, point)
        self.assertLessEqual(point, hi)
        self.assertGreater(hi, lo)

    def test_substitution_confusions(self):
        pairs = [("ذهب الى البيت", "ذهب الى البيض")] * 3 \
            + [("قال كلام جميل", "قال كتاب جميل")]
        conf = substitution_confusions(pairs)
        self.assertEqual(conf[0], (("البيت", "البيض"), 3))


class TestDialectReport(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"reference": "السلام عليكم ورحمة الله",
             "hypothesis": "السلام عليكم ورحمة الله",
             "dialect": "msa", "confidence": 0.99},
            {"reference": "انا رايح البيت دلوقتي",
             "hypothesis": "انا رايح البيض دلوقتي",
             "dialect": "egyptian", "confidence": 0.8},
            {"reference": "شلونك اليوم يا صديقي",
             "hypothesis": "شلونك اليوم",
             "dialect": "gulf", "confidence": 0.7},
        ]

    def test_per_dialect_stats(self):
        report = per_dialect_report(self.records)
        self.assertEqual(report["msa"].wer, 0.0)
        self.assertAlmostEqual(report["egyptian"].wer, 0.25)
        self.assertEqual(report["gulf"].deletions, 2)
        self.assertEqual(report["msa"].exact_match_rate, 1.0)
        self.assertAlmostEqual(report["egyptian"].mean_confidence, 0.8)

    def test_report_sorted_worst_first_and_formats(self):
        report = per_dialect_report(self.records)
        self.assertEqual(next(iter(report)), "gulf")
        table = format_dialect_report(report)
        self.assertIn("egyptian", table)
        self.assertIn("WER%", table)


class TestCalibration(unittest.TestCase):
    def test_perfectly_calibrated(self):
        items = [(0.9, True)] * 9 + [(0.9, False)]
        self.assertAlmostEqual(expected_calibration_error(items), 0.0, places=6)

    def test_overconfident_ece(self):
        items = [(0.95, True)] * 5 + [(0.95, False)] * 5
        self.assertAlmostEqual(expected_calibration_error(items), 0.45, places=6)
        self.assertAlmostEqual(maximum_calibration_error(items), 0.45, places=6)

    def test_bins_cover_all(self):
        items = [(i / 20, i % 2 == 0) for i in range(21)]
        bins = calibration_bins(items, n_bins=10)
        self.assertEqual(sum(b.count for b in bins), 21)
        self.assertEqual(len(bins), 10)

    def test_brier_and_log_loss(self):
        self.assertAlmostEqual(brier_score([(1.0, True), (0.0, False)]), 0.0)
        self.assertAlmostEqual(brier_score([(0.5, True)]), 0.25)
        self.assertLess(log_loss([(0.99, True)]), log_loss([(0.5, True)]))

    def test_calibration_from_records(self):
        records = [
            {"reference": "السلام عليكم", "hypothesis": "السلام عليكم",
             "confidence": 0.95},
            {"reference": "ذهب الطالب الى المدرسة",
             "hypothesis": "ذهب الطالب الى المكتبه", "confidence": 0.9},
        ]
        report = calibration_report(records)
        self.assertEqual(report["count"], 2)
        self.assertGreater(report["bias"], 0)  # over-confident
        self.assertGreater(report["ece"], 0)


class TestNBestAndLatency(unittest.TestCase):
    def test_oracle_wer_picks_best(self):
        ref = "ذهب الطالب الى المدرسة"
        hyps = ["ذهب الطالب الى المكتبه", "ذهب الطالب الى المدرسة", "ذهب"]
        value, idx = oracle_wer(ref, hyps)
        self.assertEqual((value, idx), (0.0, 1))

    def test_oracle_empty_list(self):
        value, idx = oracle_wer("مرحبا", [])
        self.assertEqual(idx, -1)
        self.assertEqual(value, 1.0)

    def test_nbest_report_gain_and_coverage(self):
        records = [
            {"reference": "السلام عليكم",
             "hypotheses": ["السلام عليكم", "الكلام عليكم"]},
            {"reference": "ذهب الى البيت",
             "hypotheses": ["ذهب الى البيض", "ذهب الى البيت"]},
        ]
        report = nbest_report(records)
        self.assertEqual(report["oracle_wer"], 0.0)
        self.assertGreater(report["first_best_wer"], 0.0)
        self.assertGreater(report["oracle_gain"], 0.0)
        self.assertEqual(report["coverage"], 1.0)

    def test_rtf(self):
        self.assertAlmostEqual(real_time_factor(2.0, 10.0), 0.2)
        with self.assertRaises(ValueError):
            real_time_factor(1.0, 0.0)

    def test_latency_stats_percentiles(self):
        records = [{"latency": float(i), "audio_seconds": 10.0}
                   for i in range(1, 101)]
        stats = latency_stats(records)
        self.assertEqual(stats.count, 100)
        self.assertAlmostEqual(stats.median_latency, 50.5)
        self.assertAlmostEqual(stats.p95_latency, 95.05, places=2)
        self.assertAlmostEqual(stats.mean_rtf, 5.05)
        self.assertFalse(stats.faster_than_realtime)

    def test_latency_stats_plain_numbers_and_empty(self):
        stats = latency_stats([0.1, 0.2, 0.3])
        self.assertIsNone(stats.mean_rtf)
        self.assertEqual(latency_stats([]).count, 0)


class TestSyntheticGenerator(unittest.TestCase):
    REFS = ["السلام عليكم ورحمة الله وبركاته",
            "ذهب الطالب إلى المدرسة في الصباح الباكر",
            "عندي خمسة كتب جديدة في المكتبة الكبيرة",
            "الجو جميل اليوم والشمس مشرقة في السماء"] * 5

    def test_deterministic_with_seed(self):
        a = SyntheticHypothesisGenerator(seed=5).generate_corpus(self.REFS)
        b = SyntheticHypothesisGenerator(seed=5).generate_corpus(self.REFS)
        self.assertEqual([r["hypothesis"] for r in a],
                         [r["hypothesis"] for r in b])

    def test_zero_rates_identity(self):
        gen = SyntheticHypothesisGenerator(
            seed=1, substitution_rate=0, deletion_rate=0, insertion_rate=0)
        self.assertEqual(gen.generate(self.REFS[0]), self.REFS[0])

    def test_high_rates_produce_errors(self):
        gen = SyntheticHypothesisGenerator(
            seed=2, substitution_rate=0.5, deletion_rate=0.2,
            insertion_rate=0.1)
        records = gen.generate_corpus(self.REFS)
        pairs = [(r["reference"], r["hypothesis"]) for r in records]
        self.assertGreater(corpus_wer(pairs)["micro"], 0.15)

    def test_maghrebi_harder_than_msa(self):
        gen = SyntheticHypothesisGenerator(seed=9, substitution_rate=0.2,
                                           deletion_rate=0.1,
                                           insertion_rate=0.05)
        msa = [(r, gen.generate(r, dialect="msa")) for r in self.REFS * 10]
        gen2 = SyntheticHypothesisGenerator(seed=9, substitution_rate=0.2,
                                            deletion_rate=0.1,
                                            insertion_rate=0.05)
        mag = [(r, gen2.generate(r, dialect="maghrebi")) for r in self.REFS * 10]
        self.assertGreaterEqual(corpus_wer(mag)["micro"],
                                corpus_wer(msa)["micro"])

    def test_generated_records_feed_reports(self):
        gen = SyntheticHypothesisGenerator(seed=3)
        dialects = ["msa", "egyptian", "gulf", "maghrebi"] * 5
        records = gen.generate_corpus(self.REFS, dialects=dialects)
        self.assertEqual(len(per_dialect_report(records)), 4)
        stats = latency_stats(records)
        self.assertIsNotNone(stats.mean_rtf)
        self.assertTrue(all(0 < r["confidence"] <= 1 for r in records))

    def test_nbest_generation(self):
        gen = SyntheticHypothesisGenerator(seed=4, substitution_rate=0.3)
        hyps = gen.generate_nbest(self.REFS[1], n=5)
        self.assertEqual(len(hyps), 5)
        self.assertEqual(len(set(hyps)), 5)

    def test_invalid_rates_rejected(self):
        with self.assertRaises(ValueError):
            SyntheticHypothesisGenerator(substitution_rate=1.5)


if __name__ == "__main__":
    unittest.main()
