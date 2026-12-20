"""Tests for arabic_ai.normalize."""

import unittest

from arabic_ai.normalize import (
    LIGHT_CONFIG,
    SEARCH_CONFIG,
    NormalizeConfig,
    arabic_ratio,
    canonical_form,
    contains_arabic,
    convert_eastern_numerals,
    count_diacritics,
    fold_alef_forms,
    fold_hamza_forms,
    fold_persian_letters,
    fold_ta_marbuta,
    fold_ya_forms,
    has_diacritics,
    is_arabic_char,
    light_normalize,
    normalize,
    normalize_arabic,
    normalize_punctuation,
    normalize_whitespace,
    remove_diacritics,
    remove_punctuation,
    script_counts,
    search_normalize,
    strip_bidi_controls,
    strip_tatweel,
    to_eastern_numerals,
)


class TestDiacriticsAndTatweel(unittest.TestCase):
    def test_remove_diacritics_basic(self):
        self.assertEqual(remove_diacritics("السَّلَامُ عَلَيْكُمْ"), "السلام عليكم")

    def test_remove_diacritics_tanwin_shadda(self):
        self.assertEqual(remove_diacritics("كِتَابٌ جَدِيدٌ"), "كتاب جديد")

    def test_remove_diacritics_noop_on_plain(self):
        self.assertEqual(remove_diacritics("كتاب جديد"), "كتاب جديد")

    def test_count_and_has_diacritics(self):
        self.assertGreater(count_diacritics("بِسْمِ"), 0)
        self.assertTrue(has_diacritics("بِسْمِ"))
        self.assertFalse(has_diacritics("بسم"))
        self.assertEqual(count_diacritics("بسم"), 0)

    def test_strip_tatweel(self):
        self.assertEqual(strip_tatweel("كتـــاب"), "كتاب")
        self.assertEqual(strip_tatweel("الســـلام"), "السلام")

    def test_strip_bidi_controls(self):
        self.assertEqual(strip_bidi_controls("كتا\u200fب\ufeff"), "كتاب")


class TestFolding(unittest.TestCase):
    def test_fold_alef_forms(self):
        self.assertEqual(fold_alef_forms("أإآٱ"), "اااا")
        self.assertEqual(fold_alef_forms("أحمد وإبراهيم"), "احمد وابراهيم")

    def test_fold_ya_forms(self):
        self.assertEqual(fold_ya_forms("موسى وعيسى"), "موسي وعيسي")

    def test_fold_ta_marbuta(self):
        self.assertEqual(fold_ta_marbuta("مدرسة كبيرة"), "مدرسه كبيره")

    def test_fold_hamza_keep(self):
        self.assertEqual(fold_hamza_forms("سؤال رئيس شيء", "keep"), "سؤال رئيس شيء")

    def test_fold_hamza_fold_carriers_keeps_standalone(self):
        self.assertEqual(fold_hamza_forms("سؤال رئيس شيء", "fold"), "سوال رييس شيء")

    def test_fold_hamza_remove(self):
        self.assertEqual(fold_hamza_forms("شيء سماء", "remove"), "شي سما")

    def test_fold_hamza_bad_mode(self):
        with self.assertRaises(ValueError):
            fold_hamza_forms("شيء", "bogus")  # type: ignore[arg-type]

    def test_fold_persian_letters(self):
        self.assertEqual(fold_persian_letters("یاد کلام"), "ياد كلام")


class TestNumerals(unittest.TestCase):
    def test_eastern_to_western(self):
        self.assertEqual(convert_eastern_numerals("عام ٢٠٢٦"), "عام 2026")

    def test_persian_digits_to_western(self):
        self.assertEqual(convert_eastern_numerals("۱۲۳"), "123")

    def test_western_to_eastern(self):
        self.assertEqual(to_eastern_numerals("2026"), "٢٠٢٦")
        self.assertEqual(convert_eastern_numerals("45", to="eastern"), "٤٥")

    def test_numeral_roundtrip(self):
        self.assertEqual(
            convert_eastern_numerals(to_eastern_numerals("0123456789")),
            "0123456789",
        )

    def test_numerals_bad_direction(self):
        with self.assertRaises(ValueError):
            convert_eastern_numerals("١٢٣", to="sideways")


class TestPipeline(unittest.TestCase):
    def test_default_search_normalize(self):
        self.assertEqual(
            normalize("السَّلَامُ عَلَيْكُمْ يا مُوسَى!"),
            "السلام عليكم يا موسي!",
        )

    def test_search_folds_ta_and_ya(self):
        self.assertEqual(search_normalize("المدرسة على النهر"), "المدرسه علي النهر")

    def test_light_keeps_ta_ya_hamza(self):
        self.assertEqual(light_normalize("المدرسةُ كبيرةٌ"), "المدرسة كبيرة")
        self.assertEqual(light_normalize("موسى سؤال"), "موسى سؤال")

    def test_light_still_folds_alef_and_digits(self):
        self.assertEqual(light_normalize("أحمد ٢٠٢٦"), "احمد 2026")

    def test_overrides(self):
        self.assertEqual(
            normalize("المدرسة", fold_ta_marbuta=False), "المدرسة"
        )
        self.assertEqual(
            normalize("كيف الحال؟", normalize_punctuation=True), "كيف الحال?"
        )

    def test_normalize_arabic_compat_kwargs(self):
        self.assertEqual(
            normalize_arabic("المدرسة موسى", fold_teh=False, fold_yeh=False),
            "المدرسة موسى",
        )
        self.assertEqual(normalize_arabic("المدرسة موسى"), "المدرسه موسي")

    def test_whitespace_and_latin_case(self):
        self.assertEqual(normalize("  Hello   WORLD \n كتاب "), "hello world كتاب")

    def test_empty_and_blank(self):
        self.assertEqual(normalize(""), "")
        self.assertEqual(normalize("   \n\t "), "")

    def test_type_error(self):
        for bad in (None, 42, ["كتاب"]):
            with self.assertRaises(TypeError):
                normalize(bad)  # type: ignore[arg-type]

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            NormalizeConfig(unicode_form="XYZ")
        with self.assertRaises(ValueError):
            NormalizeConfig(hamza_mode="bogus")  # type: ignore[arg-type]
        with self.assertRaises(Exception):
            SEARCH_CONFIG.with_overrides(no_such_field=True)

    def test_config_is_frozen(self):
        with self.assertRaises(Exception):
            LIGHT_CONFIG.fold_ta_marbuta = True  # type: ignore[misc]

    def test_canonical_form_equates_variants(self):
        a = canonical_form("السَّلَامُ عَلَيْكُمْ، يا أحمد!")
        b = canonical_form("السلام عليكم يا احمد")
        self.assertEqual(a, b)

    def test_canonical_form_distinguishes_content(self):
        self.assertNotEqual(
            canonical_form("ذهب الطالب إلى الجامعة"),
            canonical_form("ذهب الطالب إلى السوق"),
        )


class TestPunctuationAndWhitespace(unittest.TestCase):
    def test_normalize_punctuation(self):
        self.assertEqual(normalize_punctuation("كيف؟ نعم، حسنا؛"), "كيف? نعم, حسنا;")

    def test_remove_punctuation_uses_space(self):
        self.assertEqual(
            normalize_whitespace(remove_punctuation("كتاب،قلم.")), "كتاب قلم"
        )

    def test_normalize_whitespace_nbsp(self):
        self.assertEqual(normalize_whitespace("كتاب\u00a0جديد"), "كتاب جديد")


class TestScriptDiagnostics(unittest.TestCase):
    def test_is_arabic_char(self):
        self.assertTrue(is_arabic_char("ع"))
        self.assertFalse(is_arabic_char("a"))
        with self.assertRaises(ValueError):
            is_arabic_char("ab")

    def test_contains_arabic(self):
        self.assertTrue(contains_arabic("hello كتاب"))
        self.assertFalse(contains_arabic("hello 123"))

    def test_arabic_ratio(self):
        self.assertEqual(arabic_ratio("كتاب"), 1.0)
        self.assertEqual(arabic_ratio("book"), 0.0)
        self.assertEqual(arabic_ratio("123 !?"), 0.0)
        self.assertAlmostEqual(arabic_ratio("كتاب book"), 0.5)

    def test_script_counts(self):
        counts = script_counts("كتاب book 12")
        self.assertEqual(counts["arabic"], 4)
        self.assertEqual(counts["latin"], 4)
        self.assertEqual(counts["digit"], 2)
        self.assertEqual(counts["space"], 2)


if __name__ == "__main__":
    unittest.main()
