import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.ocr_correct import (  # noqa: E402
    BUNDLED_SENTENCES, BigramLM, Lexicon, add_ocr_noise, aggregate_cer,
    benchmark, candidates_for, cer, confusable, confusion_cost, correct_text,
    correct_token, correct_with_report, default_lexicon, edit_distance,
    normalize_dates, normalize_digits, normalize_numbers, normalize_ocr_text,
    parse_arabic_number_word, weighted_edit_distance, wer,
)


class TestConfusionModel(unittest.TestCase):
    def test_dotted_letters_confusable(self):
        for a, b in [("ب", "ت"), ("ت", "ث"), ("ب", "ن"), ("ج", "ح"),
                     ("ح", "خ"), ("د", "ذ"), ("ر", "ز"), ("س", "ش"),
                     ("ص", "ض"), ("ط", "ظ"), ("ع", "غ"), ("ف", "ق")]:
            self.assertTrue(confusable(a, b), (a, b))

    def test_teh_heh_and_yeh_alef_maqsura(self):
        self.assertTrue(confusable("ة", "ه"))
        self.assertTrue(confusable("ي", "ى"))

    def test_hamza_variants(self):
        for ch in "أإآ":
            self.assertTrue(confusable("ا", ch))
        self.assertTrue(confusable("و", "ؤ"))

    def test_unrelated_not_confusable(self):
        self.assertFalse(confusable("ب", "ع"))
        self.assertFalse(confusable("م", "م"))

    def test_confusion_cost_ordering(self):
        self.assertEqual(confusion_cost("ب", "ب"), 0.0)
        self.assertLess(confusion_cost("ب", "ت"), confusion_cost("ب", "ع"))


class TestEditDistance(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(edit_distance("كتاب", "كتاب"), 0)
        self.assertEqual(edit_distance("كتاب", "كتب"), 1)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance(["a", "b"], ["a", "c"]), 1)

    def test_weighted_confusable_cheaper(self):
        self.assertLess(weighted_edit_distance("باب", "تاب"),
                        weighted_edit_distance("باب", "عاب"))

    def test_weighted_identity_and_empty(self):
        self.assertEqual(weighted_edit_distance("مدرسة", "مدرسة"), 0.0)
        self.assertGreater(weighted_edit_distance("", "كتاب"), 0)

    def test_weighted_transposition(self):
        self.assertLess(weighted_edit_distance("كتاب", "كبات"), 1.0)


class TestCerWer(unittest.TestCase):
    def test_cer_perfect_and_empty(self):
        self.assertEqual(cer("مرحبا", "مرحبا"), 0.0)
        self.assertEqual(cer("", ""), 0.0)
        self.assertEqual(cer("", "x"), 1.0)

    def test_cer_value(self):
        self.assertAlmostEqual(cer("كتاب", "كتب"), 0.25)

    def test_wer_value(self):
        self.assertAlmostEqual(wer("ذهب الطالب إلى المدرسة",
                                   "ذهب الطالب إلى البيت"), 0.25)
        self.assertEqual(wer("", ""), 0.0)

    def test_aggregate(self):
        pairs = [("abcd", "abxd"), ("ab", "ab")]
        self.assertAlmostEqual(aggregate_cer(pairs), 1 / 6)


class TestNormalization(unittest.TestCase):
    def test_digits_western(self):
        self.assertEqual(normalize_digits("عام ٢٠٢٤"), "عام 2024")
        self.assertEqual(normalize_digits("۱۲۳"), "123")  # eastern forms

    def test_digits_arabic_indic(self):
        self.assertEqual(normalize_digits("عام 2024", style="arabic_indic"),
                         "عام ٢٠٢٤")

    def test_digits_bad_style(self):
        with self.assertRaises(ValueError):
            normalize_digits("1", style="roman")

    def test_numbers_percent_decimal_thousands(self):
        self.assertEqual(normalize_numbers("النسبة ٥٠٪"), "النسبة 50%")
        self.assertEqual(normalize_numbers("٣٫١٤"), "3.14")
        self.assertEqual(normalize_numbers("١٬٠٠٠"), "1000")
        self.assertEqual(normalize_numbers("1,000"), "1000")

    def test_dates_iso_and_day_first(self):
        self.assertEqual(normalize_dates("2024/12/05"), "2024-12-05")
        self.assertEqual(normalize_dates("05/12/2024"), "2024-12-05")
        self.assertEqual(normalize_dates("٢٠٢٤-١-٣"), "2024-01-03")

    def test_dates_month_names(self):
        self.assertEqual(normalize_dates("٥ ديسمبر ٢٠٢٤"), "2024-12-05")
        self.assertEqual(normalize_dates("ديسمبر 5، 2024"), "2024-12-05")
        self.assertEqual(normalize_dates("١٥ رمضان ١٤٤٥"), "1445-09-15")

    def test_invalid_date_left_alone(self):
        self.assertEqual(normalize_dates("99/99/2024"), "99/99/2024")

    def test_number_words(self):
        self.assertEqual(parse_arabic_number_word("خمسة"), 5)
        self.assertEqual(parse_arabic_number_word("مائة"), 100)
        self.assertIsNone(parse_arabic_number_word("كتاب"))

    def test_normalize_ocr_text(self):
        out = normalize_ocr_text("مرحبــا  بالعالم ، كيف الحال ؟")
        self.assertNotIn("ـ", out)
        self.assertIn("بالعالم،", out)
        self.assertNotIn("  ", out)

    def test_normalize_presentation_forms(self):
        # ﷲ (U+FDF2) decomposes under NFKC
        self.assertEqual(normalize_ocr_text("ﷲ", dates=False), "الله")


class TestLexiconAndLM(unittest.TestCase):
    def test_default_lexicon_covers_bundled(self):
        lex = default_lexicon()
        for sentence in BUNDLED_SENTENCES:
            for word in sentence.split():
                self.assertIn(word, lex)

    def test_lexicon_candidates_rank_confusable_first(self):
        cands = candidates_for("المدرسه")
        self.assertEqual(cands[0][0], "المدرسة")
        self.assertLess(cands[0][1], 1.0)

    def test_custom_lexicon(self):
        lex = Lexicon(["تفاح", "موز", "برتقال"])
        self.assertEqual(len(lex), 3)
        self.assertIn("موز", lex)
        lex.add("عنب")
        self.assertIn("عنب", lex)
        self.assertEqual(lex.candidates("تفاخ")[0][0], "تفاح")

    def test_bigram_lm_prefers_seen_context(self):
        lm = BigramLM().train(BUNDLED_SENTENCES)
        self.assertGreater(lm.logprob("ذهب", "الطالب"),
                           lm.logprob("ذهب", "البرتقال"))


class TestCorrection(unittest.TestCase):
    def test_correct_teh_heh(self):
        self.assertEqual(correct_token("المدرسه").corrected, "المدرسة")

    def test_correct_dotted_letter(self):
        self.assertEqual(correct_text("ذهت الطالب إلى المدرسة"),
                         "ذهب الطالب إلى المدرسة")

    def test_correct_full_sentence(self):
        noisy = "ذهت الطالتب إلى المدرسه في الصتاح الباكر"
        self.assertEqual(correct_text(noisy),
                         "ذهب الطالب إلى المدرسة في الصباح الباكر")

    def test_clean_text_unchanged(self):
        for sentence in BUNDLED_SENTENCES[:10]:
            self.assertEqual(correct_text(sentence), sentence)

    def test_unknown_word_kept_when_no_candidate(self):
        out = correct_text("زرت مدينة زقزقة الغريبة")
        self.assertIn("زقزقة", out)

    def test_numbers_and_punctuation_preserved(self):
        out = correct_text("حضر ٢٥ طالبا، ونجحوا جميعا.")
        self.assertIn("25", out)
        self.assertTrue(out.endswith("."))

    def test_correct_with_report(self):
        corrected, report = correct_with_report("ذهت إلى المدرسه")
        self.assertEqual(corrected, "ذهب إلى المدرسة")
        self.assertTrue(any(c.changed for c in report))
        self.assertEqual(report[0].original, "ذهت")

    def test_empty_text(self):
        self.assertEqual(correct_text(""), "")

    def test_custom_lexicon_correction(self):
        lex = Lexicon(["تفاح", "أحمر", "لذيذ"])
        lm = BigramLM().train(["تفاح أحمر لذيذ"])
        self.assertEqual(correct_text("تفاخ أحمر لذيذ", lexicon=lex, lm=lm),
                         "تفاح أحمر لذيذ")


class TestNoiseAndBenchmark(unittest.TestCase):
    def test_noise_deterministic(self):
        text = BUNDLED_SENTENCES[0]
        self.assertEqual(add_ocr_noise(text, rate=0.2, seed=3),
                         add_ocr_noise(text, rate=0.2, seed=3))

    def test_noise_zero_rate_identity(self):
        text = BUNDLED_SENTENCES[1]
        self.assertEqual(add_ocr_noise(text, rate=0.0), text)

    def test_noise_preserves_spaces(self):
        text = BUNDLED_SENTENCES[2]
        noisy = add_ocr_noise(text, rate=0.5, seed=1)
        self.assertEqual(noisy.count(" "), text.count(" "))

    def test_noise_invalid_rate(self):
        with self.assertRaises(ValueError):
            add_ocr_noise("نص", rate=1.5)

    def test_benchmark_improves_cer_and_wer(self):
        result = benchmark(noise_rate=0.08, seed=42)
        self.assertEqual(result.sentences, len(BUNDLED_SENTENCES))
        self.assertGreater(result.cer_before, 0.03)
        self.assertLess(result.cer_after, result.cer_before * 0.25)
        self.assertLess(result.wer_after, result.wer_before)
        self.assertGreater(result.exact_after, result.exact_before)
        self.assertGreater(result.cer_reduction, 0.75)

    def test_benchmark_examples_and_summary(self):
        result = benchmark(noise_rate=0.05, seed=42, keep_examples=3)
        self.assertEqual(len(result.examples), 3)
        self.assertIn("CER", result.summary())

    def test_benchmark_custom_sentences(self):
        result = benchmark(BUNDLED_SENTENCES[:5], noise_rate=0.1, seed=9)
        self.assertEqual(result.sentences, 5)
        self.assertLessEqual(result.cer_after, result.cer_before)


if __name__ == "__main__":
    unittest.main()
