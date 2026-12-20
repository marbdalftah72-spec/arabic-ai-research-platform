"""Tests for arabic_ai.dialect (stdlib unittest; also pytest-compatible)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.dialect import (  # noqa: E402
    DIALECTS,
    DialectClassifier,
    char_ngrams,
    cross_validate,
    detect_code_switching,
    dialect_profile,
    evaluation_report,
    identify_dialect,
    load_examples,
    normalize_text,
    normalize_to_msa,
    normalize_to_msa_detailed,
    tokenize,
    train_default,
    word_features,
)

SAMPLES = {
    "msa": "لقد أعلن المسؤول أن الخطة سوف تنفذ خلال الفترة المقبلة وفقا للمعايير",
    "egyptian": "إزيك عامل إيه دلوقتي أنا عايز أروح السوق علشان أجيب حاجات كده",
    "levantine": "بدي روح هلق عالسوق شو رأيك هيك منيح كتير عنجد",
    "gulf": "أبغى أروح الحين وش رايك عساك بخير وايد زين يا الغالي",
    "maghrebi": "بغيت نمشي دابا للسوق بزاف ديال الخدمة واخا صافي خويا",
    "iraqi": "هسه أريد أروح للسوگ أكو هوايه شغل كلش خوش عيني",
}


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = load_examples()

    def test_at_least_300_examples(self):
        self.assertGreaterEqual(len(self.examples), 300)

    def test_all_six_dialects_present_balanced(self):
        counts = Counter(e["dialect"] for e in self.examples)
        self.assertEqual(set(counts), set(DIALECTS))
        self.assertTrue(all(c >= 50 for c in counts.values()))

    def test_examples_have_text_and_honest_source(self):
        for e in self.examples:
            self.assertTrue(e["text"].strip())
            self.assertIn("demo", e.get("source", ""))

    def test_no_duplicate_texts(self):
        texts = [e["text"] for e in self.examples]
        self.assertEqual(len(texts), len(set(texts)))


class TestPreprocessing(unittest.TestCase):
    def test_normalize_strips_diacritics_and_unifies_alef(self):
        self.assertEqual(normalize_text("إِنَّ الْكِتَابَ"), "ان الكتاب")

    def test_normalize_keeps_iraqi_letters(self):
        self.assertIn("چ", normalize_text("هيچي"))
        self.assertIn("گ", normalize_text("السوگ"))

    def test_tokenize(self):
        self.assertEqual(tokenize("أنا عايز أروح!"), ["انا", "عايز", "اروح"])

    def test_char_ngrams_padded(self):
        grams = char_ngrams("كتاب")
        self.assertIn("#كت", grams)
        self.assertTrue(all(3 <= len(g) <= 5 for g in grams))

    def test_word_features_include_bigrams(self):
        feats = word_features("انا عايز اروح")
        self.assertIn("انا_عايز", feats)
        self.assertIn("عايز", feats)


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = train_default()

    def test_identifies_each_dialect_sample(self):
        for dialect, text in SAMPLES.items():
            with self.subTest(dialect=dialect):
                self.assertEqual(self.clf.predict(text).dialect, dialect)

    def test_confidence_in_unit_interval(self):
        for text in SAMPLES.values():
            pred = self.clf.predict(text)
            self.assertGreater(pred.confidence, 0.0)
            self.assertLessEqual(pred.confidence, 1.0)

    def test_topk_sorted_and_sums_below_one(self):
        topk = self.clf.predict_topk(SAMPLES["egyptian"], k=3)
        self.assertEqual(len(topk), 3)
        probs = [p for _, p in topk]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_proba_sums_to_one(self):
        probs = self.clf.predict_proba(SAMPLES["gulf"])
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(set(probs), set(DIALECTS))

    def test_topk_capped_at_num_classes(self):
        self.assertEqual(len(self.clf.predict_topk("هسه عيني", k=99)), 6)

    def test_identify_dialect_convenience(self):
        pred = identify_dialect(SAMPLES["maghrebi"])
        self.assertEqual(pred.dialect, "maghrebi")
        self.assertEqual(pred.dialect_ar, "المغاربية")

    def test_identify_empty_raises(self):
        with self.assertRaises(ValueError):
            identify_dialect("   ")

    def test_unfitted_predict_raises(self):
        with self.assertRaises(RuntimeError):
            DialectClassifier().predict("هسه")

    def test_fit_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            DialectClassifier().fit(["نص"], ["tunisian"])

    def test_fit_rejects_length_mismatch(self):
        with self.assertRaises(ValueError):
            DialectClassifier().fit(["أ", "ب"], ["msa"])

    def test_fit_on_small_custom_set(self):
        clf = DialectClassifier().fit(
            ["عايز اروح دلوقتي", "بدي روح هلق", "عايز اكل دلوقتي كده",
             "بدي اكل هلق هيك"],
            ["egyptian", "levantine", "egyptian", "levantine"],
        )
        self.assertEqual(clf.predict("عايز اروح دلوقتي كده").dialect, "egyptian")
        self.assertEqual(clf.predict("بدي روح هلق هيك").dialect, "levantine")

    def test_explain_reports_markers(self):
        info = self.clf.explain(SAMPLES["egyptian"])
        self.assertEqual(info["prediction"]["dialect"], "egyptian")
        self.assertIn("egyptian", info["marker_hits"])
        self.assertTrue(info["top_word_contributions"])


class TestNormalizationToMSA(unittest.TestCase):
    def test_egyptian_words(self):
        out = normalize_to_msa("أنا عايز أروح دلوقتي علشان تعبان أوي")
        self.assertIn("أريد", out)
        self.assertIn("الآن", out)
        self.assertIn("جدا", out)

    def test_levantine_words(self):
        out = normalize_to_msa("بدي روح هلق هيك")
        self.assertIn("أريد", out)
        self.assertIn("الآن", out)
        self.assertIn("هكذا", out)

    def test_gulf_words(self):
        out = normalize_to_msa("أبغى أروح الحين وايد")
        self.assertIn("أريد", out)
        self.assertIn("الآن", out)

    def test_maghrebi_words(self):
        out = normalize_to_msa("بغيت نمشي دابا بزاف")
        self.assertIn("الآن", out)
        self.assertIn("كثيرا", out)

    def test_iraqi_words(self):
        out = normalize_to_msa("هسه أكو هوايه شغل")
        self.assertIn("الآن", out)
        self.assertIn("يوجد", out)

    def test_detailed_log_and_coverage(self):
        detail = normalize_to_msa_detailed("عايز دلوقتي")
        self.assertEqual(len(detail["replacements"]), 2)
        self.assertEqual(detail["coverage"], 1.0)
        self.assertIn("lexical", detail["note"])

    def test_unknown_words_pass_through(self):
        self.assertEqual(normalize_to_msa("الكتاب جديد"), "الكتاب جديد")

    def test_punctuation_preserved(self):
        self.assertTrue(normalize_to_msa("عايز، دلوقتي.").endswith("."))

    def test_empty_input(self):
        self.assertEqual(normalize_to_msa(""), "")


class TestCodeSwitching(unittest.TestCase):
    def test_pure_arabic(self):
        res = detect_code_switching("أنا عايز أروح السوق دلوقتي")
        self.assertFalse(res.is_code_switched)
        self.assertEqual(res.arabic_ratio, 1.0)
        self.assertEqual(res.dominant, "arabic")

    def test_pure_english(self):
        res = detect_code_switching("I want to go to the market now")
        self.assertFalse(res.is_code_switched)
        self.assertEqual(res.english_ratio, 1.0)
        self.assertEqual(res.dominant, "english")

    def test_mixed_detected_with_switch_points(self):
        res = detect_code_switching("أنا عايز أعمل meeting بكرة عشان الproject")
        self.assertTrue(res.is_code_switched)
        self.assertGreaterEqual(len(res.switch_points), 2)
        self.assertGreater(res.arabic_ratio, 0.0)
        self.assertGreater(res.english_ratio, 0.0)
        self.assertAlmostEqual(res.arabic_ratio + res.english_ratio, 1.0)

    def test_spans_cover_text(self):
        text = "مرحبا hello بالعالم world"
        res = detect_code_switching(text)
        self.assertEqual("".join(s.text for s in res.spans), text)
        for s in res.spans:
            self.assertEqual(text[s.start:s.end], s.text)

    def test_empty_text(self):
        res = detect_code_switching("")
        self.assertEqual(res.spans, [])
        self.assertFalse(res.is_code_switched)
        self.assertEqual(res.dominant, "other")

    def test_digits_and_punct_are_other(self):
        res = detect_code_switching("السعر 100 جنيه!")
        self.assertGreater(res.other_ratio, 0.0)
        self.assertEqual(res.arabic_ratio, 1.0)


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = cross_validate(k=5, seed=42)

    def test_cv_accuracy_high_on_demo_set(self):
        # Demo frames repeat across folds; this asserts separability of the
        # bundled demo set only (see data_note), not real-world accuracy.
        self.assertGreaterEqual(self.result["accuracy"], 0.90)

    def test_cv_structure(self):
        self.assertEqual(self.result["n_examples"], len(load_examples()))
        self.assertEqual(len(self.result["fold_accuracies"]), 5)
        for d in DIALECTS:
            m = self.result["per_dialect"][d]
            self.assertGreater(m["support"], 0)
            for key in ("precision", "recall", "f1"):
                self.assertTrue(0.0 <= m[key] <= 1.0)

    def test_confusion_rows_sum_to_support(self):
        for d in DIALECTS:
            self.assertEqual(
                sum(self.result["confusion"][d].values()),
                self.result["per_dialect"][d]["support"],
            )

    def test_cv_deterministic_with_seed(self):
        again = cross_validate(k=5, seed=42)
        self.assertEqual(again["accuracy"], self.result["accuracy"])
        self.assertEqual(again["confusion"], self.result["confusion"])

    def test_cv_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            cross_validate(k=1)

    def test_report_mentions_accuracy_and_honesty_note(self):
        report = evaluation_report(k=5, seed=42)
        self.assertIn("Accuracy", report)
        self.assertIn("demo", report.lower())
        for d in DIALECTS:
            self.assertIn(d, report)

    def test_dialect_profile_combines_outputs(self):
        profile = dialect_profile("أنا عايز أعمل meeting دلوقتي")
        self.assertEqual(profile["dialect"]["dialect"], "egyptian")
        self.assertTrue(profile["code_switching"]["is_code_switched"])
        self.assertIn("الآن", profile["msa_normalization"]["normalized"])


if __name__ == "__main__":
    unittest.main()
