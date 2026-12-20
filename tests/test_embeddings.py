"""Tests for arabic_ai.embeddings (TF-IDF, hashing, SVD/LSA, word2vec)."""
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arabic_ai.embeddings import (  # noqa: E402
    DocumentEmbedder, HashingVectorizer, KMeans, LSAEmbedder,
    TfidfVectorizer, TruncatedSVD, Word2Vec, analogy_accuracy,
    char_ngrams, cosine, generate_demo_corpus, generate_demo_sentences,
    light_stem, normalize_arabic, similarity_correlation, sparse_cosine,
    spearman, tokenize, word_ngrams,
)

DOCS = [
    "الشبكات العصبية تتعلم من البيانات الضخمة",
    "تعلم الالة يستخدم البيانات لتدريب النماذج",
    "الطبيب يعالج المريض ويصف الدواء المناسب",
    "المستشفى يقدم الرعاية الطبية للمرضى",
    "الفريق فاز بالمباراة وسجل هدفا حاسما",
    "اللاعب يتدرب على اللياقة والسرعة",
]


class TestNormalisation(unittest.TestCase):
    def test_alef_variants_folded(self):
        self.assertEqual(normalize_arabic("أإآ"), "ااا")

    def test_diacritics_and_tatweel_stripped(self):
        self.assertEqual(normalize_arabic("كِتَــاب"), "كتاب")

    def test_teh_marbuta_and_alef_maqsura(self):
        self.assertEqual(normalize_arabic("مدرسة كبرى"), "مدرسه كبري")

    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_arabic("عام ٢٠٢٦"), "عام 2026")

    def test_tokenize_splits_punctuation(self):
        self.assertEqual(tokenize("مرحبا، بالعالم! كيف؟"),
                         ["مرحبا", "بالعالم", "كيف"])

    def test_tokenize_stopwords(self):
        toks = tokenize("الكتاب في المكتبة", remove_stopwords=True)
        self.assertNotIn("في", toks)
        self.assertIn("الكتاب", toks)

    def test_light_stem_strips_article(self):
        self.assertEqual(light_stem("الكتاب"), "كتاب")

    def test_light_stem_keeps_short_words(self):
        self.assertGreaterEqual(len(light_stem("يد")), 2)

    def test_word_ngrams(self):
        self.assertEqual(word_ngrams(["a", "b", "c"], 1, 2),
                         ["a", "b", "c", "a b", "b c"])

    def test_char_ngrams_boundaries(self):
        grams = char_ngrams("كتاب", 3, 3)
        self.assertIn(" كت", grams)
        self.assertTrue(all(len(g) == 3 for g in grams))


class TestVectorMath(unittest.TestCase):
    def test_cosine_identical_and_orthogonal(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)

    def test_cosine_zero_vector(self):
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)

    def test_sparse_cosine(self):
        self.assertAlmostEqual(sparse_cosine({0: 1.0}, {0: 2.0}), 1.0)
        self.assertEqual(sparse_cosine({0: 1.0}, {1: 1.0}), 0.0)

    def test_spearman_perfect_and_reversed(self):
        self.assertAlmostEqual(spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [30, 20, 10]), -1.0)


class TestTfidf(unittest.TestCase):
    def setUp(self):
        self.vec = TfidfVectorizer(analyzer="word")
        self.matrix = self.vec.fit_transform(DOCS)

    def test_vocabulary_built(self):
        self.assertGreater(self.vec.n_features, 20)
        self.assertEqual(len(self.vec.get_feature_names()),
                         self.vec.n_features)

    def test_vectors_l2_normalised(self):
        for v in self.matrix:
            self.assertAlmostEqual(
                math.sqrt(sum(x * x for x in v.values())), 1.0, places=6)

    def test_similar_docs_score_higher(self):
        sim_close = sparse_cosine(self.matrix[0], self.matrix[1])
        sim_far = sparse_cosine(self.matrix[0], self.matrix[4])
        self.assertGreater(sim_close, sim_far)

    def test_idf_rare_term_higher(self):
        # "البيانات" appears in 2 docs, "العصبية" in 1
        self.assertGreater(self.vec.idf_of("العصبية"),
                           self.vec.idf_of("البيانات"))

    def test_min_df_prunes(self):
        v = TfidfVectorizer(min_df=2).fit(DOCS)
        self.assertLess(v.n_features, self.vec.n_features)

    def test_max_features_caps(self):
        v = TfidfVectorizer(max_features=5).fit(DOCS)
        self.assertEqual(v.n_features, 5)

    def test_word_bigrams(self):
        v = TfidfVectorizer(word_ngram_range=(1, 2)).fit(DOCS)
        self.assertTrue(any(" " in name
                            for name in v.get_feature_names()))

    def test_char_analyzer(self):
        v = TfidfVectorizer(analyzer="char", char_ngram_range=(3, 4))
        v.fit(DOCS)
        self.assertTrue(all(n.startswith("c:")
                            for n in v.get_feature_names()))
        self.assertGreater(v.similarity("الشبكات", "الشبكة"), 0.3)

    def test_word_plus_char(self):
        v = TfidfVectorizer(analyzer="word+char").fit(DOCS)
        names = v.get_feature_names()
        self.assertTrue(any(n.startswith("w:") for n in names))
        self.assertTrue(any(n.startswith("c:") for n in names))

    def test_unfitted_transform_raises(self):
        with self.assertRaises(ValueError):
            TfidfVectorizer().transform_one("نص")

    def test_oov_query_empty_vector(self):
        self.assertEqual(self.vec.transform_one("زقزقة غريبة جدا"), {})

    def test_top_terms(self):
        top = self.vec.top_terms(self.matrix[0], k=3)
        self.assertEqual(len(top), 3)
        self.assertGreaterEqual(top[0][1], top[-1][1])

    def test_binary_and_sublinear(self):
        v = TfidfVectorizer(binary=True).fit(["كتاب كتاب كتاب قلم"])
        vec = v.transform_one("كتاب كتاب كتاب قلم")
        # binary tf -> weights are pure idf, equal here (df equal)
        self.assertAlmostEqual(max(vec.values()), min(vec.values()))


class TestHashing(unittest.TestCase):
    def test_fixed_dim_and_normalised(self):
        h = HashingVectorizer(dim=128)
        v = h.transform_one("الذكاء الاصطناعي والتعلم العميق")
        self.assertEqual(len(v), 128)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in v)), 1.0,
                               places=6)

    def test_deterministic(self):
        h = HashingVectorizer(dim=64)
        self.assertEqual(h.transform_one("نص عربي"),
                         h.transform_one("نص عربي"))

    def test_similarity_ordering(self):
        h = HashingVectorizer(dim=512)
        self.assertGreater(h.similarity("الشبكات العصبية العميقة",
                                        "الشبكات العصبية"),
                           h.similarity("الشبكات العصبية العميقة",
                                        "وصفة طبخ الارز"))

    def test_no_oov(self):
        h = HashingVectorizer(dim=32)
        self.assertTrue(any(h.transform_one("كلمة لم تر من قبل")))

    def test_collisions_report(self):
        h = HashingVectorizer(dim=16)
        stats = h.collisions(DOCS)
        self.assertEqual(stats["dim"], 16)
        self.assertGreater(stats["features"], stats["buckets_used"])


class TestSVDAndLSA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate_demo_corpus(repeats=2)
        cls.lsa = LSAEmbedder(n_components=8).fit(cls.docs)

    def test_singular_values_descending_positive(self):
        sv = self.lsa.svd.singular_values_
        self.assertEqual(len(sv), 8)
        self.assertTrue(all(s > 0 for s in sv))
        self.assertTrue(all(a >= b - 1e-6 for a, b in zip(sv, sv[1:])))

    def test_components_orthonormal(self):
        comps = self.lsa.svd.components_
        for i, a in enumerate(comps):
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in a)), 1.0,
                                   places=4)
            for b in comps[i + 1:]:
                self.assertAlmostEqual(sum(x * y for x, y in zip(a, b)),
                                       0.0, places=3)

    def test_explained_variance_ratio(self):
        ratios = self.lsa.svd.explained_variance_ratio_
        self.assertTrue(all(0 < r <= 1 for r in ratios))
        self.assertLessEqual(sum(ratios), 1.0 + 1e-6)

    def test_reconstruction_error_decreases_with_k(self):
        vec = TfidfVectorizer(remove_stopwords=True)
        rows = vec.fit_transform(DOCS * 4)
        err2 = TruncatedSVD(2).fit(rows, vec.n_features) \
            .reconstruction_error(rows)
        err8 = TruncatedSVD(8).fit(rows, vec.n_features) \
            .reconstruction_error(rows)
        self.assertLess(err8, err2)
        self.assertGreaterEqual(err8, 0.0)

    def test_lsa_embed_dim_and_search(self):
        emb = self.lsa.embed("الشبكات العصبية والبيانات")
        self.assertEqual(len(emb), 8)
        hits = self.lsa.search("الشبكات العصبية والبيانات", k=3)
        self.assertEqual(len(hits), 3)
        self.assertGreater(hits[0][1], 0.5)

    def test_lsa_similarity_topic(self):
        same = self.lsa.similarity("الشبكات العصبية تعالج الصور والنصوص",
                                   "تدريب النموذج والبيانات المصنفة")
        diff = self.lsa.similarity("الشبكات العصبية تعالج الصور والنصوص",
                                   "الفريق فاز بالمباراة والهدف")
        self.assertGreater(same, diff)

    def test_top_terms_for_component(self):
        terms = self.lsa.top_terms_for_component(0, k=5)
        self.assertEqual(len(terms), 5)


class TestWord2Vec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sentences = generate_demo_sentences(repeats=3)
        cls.model = Word2Vec(dim=32, window=4, min_count=2, negative=4,
                             epochs=6, seed=1).train(cls.sentences)

    def test_vocabulary_and_dim(self):
        self.assertGreater(len(self.model), 100)
        self.assertEqual(len(self.model.vector("البيانات")), 32)

    def test_loss_decreases(self):
        hist = self.model.loss_history_
        self.assertEqual(len(hist), 6)
        self.assertLess(hist[-1], hist[0])

    def test_contains_and_oov(self):
        self.assertIn("البيانات", self.model)
        self.assertIsNone(self.model.vector("كلمةغيرموجودةابدا"))
        self.assertEqual(self.model.similarity("البيانات", "غيرموجود"), 0.0)

    def test_most_similar_excludes_self(self):
        neighbours = self.model.most_similar("البيانات", k=5)
        self.assertEqual(len(neighbours), 5)
        self.assertNotIn("البيانات", [w for w, _ in neighbours])
        sims = [s for _, s in neighbours]
        self.assertEqual(sims, sorted(sims, reverse=True))

    def test_topic_words_closer_than_cross_topic(self):
        # co-occurring topic words should beat an unrelated topic word
        self.assertGreater(
            self.model.similarity("الطبيب", "المرض"),
            self.model.similarity("الطبيب", "الفريق"))

    def test_analogy_returns_neighbours(self):
        out = self.model.analogy("الطبيب", "المريض", "المدرب", k=3)
        self.assertEqual(len(out), 3)
        self.assertNotIn("المدرب", [w for w, _ in out])

    def test_doesnt_match(self):
        odd = self.model.doesnt_match(
            ["الطبيب", "المريض", "المستشفى", "المباراة"])
        self.assertIn(odd, ["الطبيب", "المريض", "المستشفى", "المباراة"])

    def test_deterministic_seed(self):
        m1 = Word2Vec(dim=16, epochs=2, min_count=2, seed=9) \
            .train(self.sentences[:80])
        m2 = Word2Vec(dim=16, epochs=2, min_count=2, seed=9) \
            .train(self.sentences[:80])
        self.assertEqual(m1.vector("البيانات"), m2.vector("البيانات"))

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w2v.json")
            self.model.save(path)
            loaded = Word2Vec.load(path)
        self.assertEqual(len(loaded), len(self.model))
        self.assertEqual(loaded.vector("البيانات"),
                         self.model.vector("البيانات"))

    def test_document_embedder(self):
        emb = DocumentEmbedder(self.model)
        v = emb.embed("الشبكات العصبية تتعلم من البيانات")
        self.assertEqual(len(v), 32)
        self.assertGreater(
            emb.similarity("الطبيب يعالج المريض في المستشفى",
                           "الرعاية الطبية للمرضى"),
            emb.similarity("الطبيب يعالج المريض في المستشفى",
                           "الفريق سجل هدفا في المباراة"))

    def test_intrinsic_evaluation_helpers(self):
        acc = analogy_accuracy(self.model, [
            ("الطبيب", "المرض", "المدرب", "الخصم"),
            ("غيرموجود", "المرض", "المدرب", "الخصم"),
        ])
        self.assertEqual(acc["skipped"], 1)
        self.assertEqual(acc["total"], 1)
        corr = similarity_correlation(self.model, [
            ("الطبيب", "المرض", 0.9), ("الطبيب", "الفريق", 0.1)])
        self.assertEqual(corr["pairs"], 2)


class TestCorpusAndClustering(unittest.TestCase):
    def test_demo_corpus_deterministic_and_sized(self):
        a = generate_demo_corpus(seed=3, repeats=2)
        b = generate_demo_corpus(seed=3, repeats=2)
        self.assertEqual(a, b)
        self.assertGreater(len(a), 100)
        self.assertTrue(all(isinstance(s, str) and s for s in a))

    def test_kmeans_clusters(self):
        vectors = ([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5
                   + [[0.9, 0.1]] * 3 + [[0.1, 0.9]] * 3)
        km = KMeans(k=2, seed=0).fit(vectors)
        self.assertEqual(sorted(km.cluster_sizes()), [8, 8])
        self.assertEqual(km.predict([1.0, 0.0]), km.labels_[0])
        self.assertGreaterEqual(km.inertia_, 0.0)


if __name__ == "__main__":
    unittest.main()
