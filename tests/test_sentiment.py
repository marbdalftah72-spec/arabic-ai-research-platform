"""Tests for arabic_ai.sentiment (stdlib unittest; pytest-compatible)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.sentiment import (  # noqa: E402
    BUNDLED_LABELED_SENTENCES,
    DEMO_CORPUS,
    LDA,
    LexiconSentimentAnalyzer,
    NaiveBayesClassifier,
    SentimentClassifier,
    aspect_summary,
    classification_metrics,
    cross_validate,
    extract_aspects,
    extract_keywords,
    normalize_text,
    stem_lite,
    tfidf_keywords,
    tokenize,
    yake_keywords,
)


class TestTextProcessing(unittest.TestCase):
    def test_normalize_folds(self):
        self.assertEqual(normalize_text("رائعةٌ جداً"), "رايعه جدا")
        self.assertEqual(normalize_text("إلى المدرسة"), "الي المدرسه")

    def test_tokenize(self):
        self.assertEqual(tokenize("مرحبا، بالعالم!"), ["مرحبا", "بالعالم"])

    def test_stem_lite_groups_variants(self):
        self.assertEqual(stem_lite("الخدمه"), stem_lite("خدمه"))
        self.assertEqual(stem_lite("بالخدمه"), stem_lite("خدمه"))
        self.assertEqual(stem_lite("والطعام"), "طعام")

    def test_stem_lite_does_not_overstrip(self):
        self.assertEqual(stem_lite("فريق"), "فريق")
        self.assertEqual(stem_lite("لذيذ"), "لذيذ")
        self.assertEqual(stem_lite("وسيء"), "سيء")


class TestLexicon(unittest.TestCase):
    def setUp(self):
        self.lex = LexiconSentimentAnalyzer()

    def test_positive(self):
        result = self.lex.analyze("الخدمة ممتازة والطعام لذيذ")
        self.assertEqual(result.label, "positive")
        self.assertGreater(result.score, 0)
        self.assertTrue(result.positive_hits)

    def test_negative(self):
        result = self.lex.analyze("الخدمة سيئة والطعام بارد ومقرف")
        self.assertEqual(result.label, "negative")
        self.assertLess(result.score, 0)

    def test_neutral_no_hits(self):
        result = self.lex.analyze("يفتح المتجر في الساعة التاسعة")
        self.assertEqual(result.label, "neutral")
        self.assertEqual(result.score, 0.0)

    def test_negation_flips_praise(self):
        plain = self.lex.analyze("الطعام لذيذ")
        negated = self.lex.analyze("الطعام مش لذيذ")
        self.assertGreater(plain.score, 0)
        self.assertLess(negated.score, 0)
        self.assertIn("لذيذ", negated.negated)

    def test_negation_flips_criticism(self):
        result = self.lex.analyze("المنتج مش سيء")
        self.assertGreater(result.score, 0)

    def test_intensifier_amplifies(self):
        plain = self.lex.analyze("الطعام لذيذ")
        strong = self.lex.analyze("الطعام لذيذ جدا")
        self.assertGreater(strong.score, plain.score)

    def test_dialect_words(self):
        self.assertEqual(self.lex.analyze("الاكل تحفة والخدمة هايلة").label,
                         "positive")
        self.assertEqual(self.lex.analyze("التعامل زفت وانا قرفان").label,
                         "negative")

    def test_probabilities_sum_to_one(self):
        probs = self.lex.probabilities("خدمة رائعة جدا")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(max(probs, key=probs.get), "positive")


class TestBundledDataAndNB(unittest.TestCase):
    def test_bundled_size_and_balance(self):
        self.assertGreaterEqual(len(BUNDLED_LABELED_SENTENCES), 240)
        counts = Counter(label for _, label in BUNDLED_LABELED_SENTENCES)
        self.assertEqual(set(counts), {"positive", "negative", "neutral"})
        for label, count in counts.items():
            self.assertGreaterEqual(count, 70, label)
        sentences = [s for s, _ in BUNDLED_LABELED_SENTENCES]
        self.assertEqual(len(sentences), len(set(sentences)))  # no dupes

    def test_nb_learns_simple_classes(self):
        nb = NaiveBayesClassifier().fit(
            ["طعام لذيذ رائع", "خدمة ممتازة جميلة", "طعام سيء مقرف",
             "خدمة بطيئة سيئة", "يفتح المتجر صباحا", "يغلق الباب مساء"],
            ["positive", "positive", "negative", "negative",
             "neutral", "neutral"])
        self.assertEqual(nb.predict("طعام لذيذ"), "positive")
        self.assertEqual(nb.predict("خدمة سيئة"), "negative")
        self.assertGreater(nb.vocabulary_size, 10)

    def test_nb_probabilities(self):
        texts = [s for s, _ in BUNDLED_LABELED_SENTENCES]
        labels = [label for _, label in BUNDLED_LABELED_SENTENCES]
        nb = NaiveBayesClassifier().fit(texts, labels)
        probs = nb.predict_proba("الفيلم ممتع والقصة جميلة جدا")
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertEqual(max(probs, key=probs.get), "positive")

    def test_nb_unfitted_and_bad_input(self):
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict("مرحبا")
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit(["ا"], ["x", "y"])

    def test_nb_top_features(self):
        texts = [s for s, _ in BUNDLED_LABELED_SENTENCES]
        labels = [label for _, label in BUNDLED_LABELED_SENTENCES]
        nb = NaiveBayesClassifier().fit(texts, labels)
        top = [f for f, _ in nb.top_features("positive", 20)]
        self.assertTrue(any("ممتاز" in f or "رائع" in f or "رايع" in f
                            or "جميل" in f for f in top))


class TestEnsembleAndCV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = SentimentClassifier().fit()

    def test_predict_three_classes(self):
        self.assertEqual(self.clf.predict("الخدمة ممتازة والطعام لذيذ جدا"),
                         "positive")
        self.assertEqual(self.clf.predict("التوصيل بطيء والطعام بارد وسيء"),
                         "negative")
        self.assertEqual(self.clf.predict("يفتح المتجر في الساعة التاسعة صباحا"),
                         "neutral")

    def test_analyze_shape(self):
        result = self.clf.analyze("السعر غالي لكن الطعم رائع")
        self.assertIn(result["label"], ("positive", "negative", "neutral"))
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0,
                               places=3)
        self.assertTrue(result["positive_hits"])
        self.assertTrue(result["negative_hits"])

    def test_training_accuracy_high(self):
        correct = sum(self.clf.predict(s) == label
                      for s, label in BUNDLED_LABELED_SENTENCES)
        self.assertGreater(correct / len(BUNDLED_LABELED_SENTENCES), 0.9)

    def test_cross_validation_accuracy(self):
        cv = cross_validate(k=5, seed=13)
        self.assertEqual(len(cv["fold_accuracies"]), 5)
        self.assertGreater(cv["mean_accuracy"], 0.8)
        self.assertGreater(cv["pooled"]["macro_f1"], 0.8)
        self.assertEqual(cv["n"], len(BUNDLED_LABELED_SENTENCES))

    def test_classification_metrics(self):
        metrics = classification_metrics(
            ["positive", "negative", "neutral", "positive"],
            ["positive", "positive", "neutral", "positive"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(metrics["confusion"]["negative"]["positive"], 1)
        self.assertEqual(metrics["per_class"]["positive"]["support"], 2)


class TestAspects(unittest.TestCase):
    def test_mixed_aspects(self):
        aspects = {a.aspect: a for a in
                   extract_aspects("السعر غالي لكن الطعم رائع والخدمة ممتازة")}
        self.assertEqual(aspects["السعر"].label, "negative")
        self.assertEqual(aspects["الطعم"].label, "positive")
        self.assertEqual(aspects["الخدمة"].label, "positive")

    def test_delivery_and_taste_negative(self):
        aspects = {a.aspect: a for a in
                   extract_aspects("التوصيل بطيء والطعام بارد وسيء")}
        self.assertEqual(aspects["التوصيل"].label, "negative")
        self.assertEqual(aspects["الطعم"].label, "negative")

    def test_opinion_before_aspect(self):
        aspects = extract_aspects("رائع الطعم لكن السعر غالي")
        by_aspect = {a.aspect: a.label for a in aspects}
        self.assertEqual(by_aspect["الطعم"], "positive")
        self.assertEqual(by_aspect["السعر"], "negative")

    def test_no_aspect(self):
        self.assertEqual(extract_aspects("ذهب الولد الى المدرسة صباحا"), [])

    def test_aspect_summary(self):
        summary = aspect_summary([
            "السعر غالي والطعم رائع",
            "السعر مناسب والطعم لذيذ",
            "الخدمة ممتازة والسعر غالي جدا",
        ])
        self.assertEqual(summary["السعر"]["mentions"], 3)
        self.assertEqual(summary["الطعم"]["label"], "positive")


class TestLDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lda = LDA(num_topics=5, alpha=0.05, iterations=250,
                      seed=7).fit(DEMO_CORPUS)

    def test_topics_shape(self):
        topics = self.lda.topics(6)
        self.assertEqual(len(topics), 5)
        self.assertTrue(all(len(t) == 6 for t in topics))
        self.assertGreater(len(self.lda.vocabulary_), 100)

    def test_doc_topic_distributions_sum_to_one(self):
        for dist in self.lda.doc_topic_:
            self.assertAlmostEqual(sum(dist), 1.0, places=6)

    def test_sport_topic_is_coherent(self):
        # some topic should surface football vocabulary
        all_top = [set(t) for t in self.lda.topics(8)]
        sport_stems = ("فريق", "مبارا", "قدم", "هدف", "لاعب", "دوري")
        self.assertTrue(any(
            sum(any(stem in word for stem in sport_stems) for word in t) >= 2
            for t in all_top),
                        f"no coherent sport topic in {all_top}")

    def test_transform_new_document(self):
        dist = self.lda.transform("فاز الفريق بالمباراة وسجل اللاعب هدفا")
        self.assertEqual(len(dist), 5)
        self.assertAlmostEqual(sum(dist), 1.0, places=6)
        sport_doc_topic = self.lda.dominant_topic(0)
        self.assertEqual(max(range(5), key=lambda k: dist[k]),
                         sport_doc_topic)

    def test_perplexity_finite_and_deterministic(self):
        ppl = self.lda.perplexity()
        self.assertGreater(ppl, 1.0)
        again = LDA(num_topics=5, alpha=0.05, iterations=250,
                    seed=7).fit(DEMO_CORPUS)
        self.assertEqual(again.topics(6), self.lda.topics(6))

    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            LDA().topics()


class TestKeywords(unittest.TestCase):
    CORPUS = [
        "الذكاء الاصطناعي يغير صناعة البرمجيات وتطوير التطبيقات الحديثة",
        "كرة القدم رياضة شعبية والفريق فاز بالمباراة وسجل هدفا",
        "اسعار الذهب ارتفعت في البورصة مع تراجع الدولار",
        "الذكاء الاصطناعي يساعد الاطباء في تشخيص الامراض بدقة",
    ]

    def test_tfidf_keywords(self):
        keywords = tfidf_keywords(self.CORPUS, 1, top_n=5)
        terms = [t for t, _ in keywords]
        self.assertTrue(any("قدم" in t or "فريق" in t or "مباراه" in t
                            for t in terms))
        scores = [s for _, s in keywords]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_tfidf_bad_index(self):
        with self.assertRaises(IndexError):
            tfidf_keywords(self.CORPUS, 99)

    def test_yake_keywords(self):
        text = ("الذكاء الاصطناعي يغير العالم. تطبيقات الذكاء الاصطناعي "
                "في الطب والتعليم تنمو بسرعة كبيرة. مستقبل الذكاء "
                "الاصطناعي واعد في مجالات كثيرة.")
        keywords = yake_keywords(text, top_n=5)
        self.assertTrue(keywords)
        self.assertIn("الذكاء", keywords[0][0])

    def test_yake_empty(self):
        self.assertEqual(yake_keywords(""), [])

    def test_extract_keywords_dispatch(self):
        with_corpus = extract_keywords(self.CORPUS[2], corpus=self.CORPUS,
                                       top_n=3)
        self.assertTrue(with_corpus)
        single = extract_keywords("القهوة العربية لذيذة والقهوة تقدم في المجالس",
                                  top_n=3)
        self.assertTrue(any("قهوه" in t for t, _ in single))


if __name__ == "__main__":
    unittest.main()
