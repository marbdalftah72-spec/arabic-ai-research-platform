"""Tests for arabic_ai.retrieval (BM25, vector store, LSH, hybrid,
reranker, metrics, benchmark)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arabic_ai.embeddings import HashingVectorizer, Word2Vec, \
    generate_demo_sentences  # noqa: E402
from arabic_ai.retrieval import (  # noqa: E402
    BM25Index, Document, HybridRetriever, LinearReranker, LSHIndex,
    LSARetriever, RerankerFeatures, TfidfRetriever, VectorStore,
    average_precision, build_benchmark_dataset,
    evaluate_rankings, expand_query_with_embeddings,
    format_benchmark_table, hit_at_k, make_snippet, ndcg_at_k,
    precision_at_k, recall_at_k, reciprocal_rank,
    reciprocal_rank_fusion, rocchio_expand, run_benchmark,
    weighted_score_fusion,
)

DOCS = [
    Document("d1", "الشبكات العصبية", "الشبكات العصبية العميقة تتعلم من البيانات الضخمة للتعرف على الصور"),
    Document("d2", "تعلم الالة", "تعلم الالة يدرب النماذج على بيانات مصنفة للتنبؤ والتصنيف"),
    Document("d3", "صحة القلب", "ضغط الدم المرتفع يضر القلب والشرايين وينصح الطبيب بالرياضة"),
    Document("d4", "اللقاحات", "اللقاح يحمي من الفيروسات والعدوى ويقوي المناعة"),
    Document("d5", "كرة القدم", "الفريق فاز بالمباراة بعد هدف حاسم في الدقائق الاخيرة"),
    Document("d6", "البطولات الرياضية", "البطولة تجمع اقوى الفرق واللاعبين في منافسة شرسة"),
]


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index().add_many(DOCS)

    def test_search_ranks_relevant_first(self):
        hits = self.index.search("الشبكات العصبية والبيانات", k=3)
        self.assertEqual(hits[0].doc_id, "d1")
        self.assertEqual(hits[0].rank, 1)
        self.assertGreater(hits[0].score, 0)

    def test_search_no_match_empty(self):
        self.assertEqual(self.index.search("زقزقة عصافير غريبة"), [])

    def test_idf_rare_higher_than_common(self):
        idx = BM25Index().add_many([
            Document("a", "", "كتاب قلم"), Document("b", "", "كتاب دفتر"),
            Document("c", "", "كتاب حقيبة")])
        self.assertGreater(idx.idf("قلم"), idx.idf("كتاب"))

    def test_explain_sums_to_score(self):
        parts = self.index.explain("الشبكات العصبية", "d1")
        self.assertAlmostEqual(sum(parts.values()),
                               self.index.score("الشبكات العصبية", "d1"))

    def test_title_boost(self):
        idx = BM25Index(title_boost=3).add_many([
            Document("t", "الفيزياء", "نص عام عن العلم والبحث"),
            Document("b", "العلم", "الفيزياء نص عام عن البحث والدراسة")])
        self.assertEqual(idx.search("الفيزياء")[0].doc_id, "t")

    def test_remove_document(self):
        self.assertTrue(self.index.remove("d1"))
        self.assertFalse(self.index.remove("d1"))
        ids = [r.doc_id for r in self.index.search("الشبكات العصبية")]
        self.assertNotIn("d1", ids)
        self.assertEqual(len(self.index), 5)

    def test_readd_replaces(self):
        self.index.add(Document("d1", "موضوع جديد", "الطبخ وصفات لذيذة"))
        self.assertEqual(len(self.index), 6)
        self.assertEqual(self.index.search("وصفات")[0].doc_id, "d1")

    def test_length_normalisation(self):
        # same tf, shorter doc should win under BM25 b>0
        idx = BM25Index().add_many([
            Document("short", "", "الفيزياء علم"),
            Document("long", "", "الفيزياء " + "كلمات كثيرة مكررة هنا " * 10)])
        self.assertEqual(idx.search("الفيزياء")[0].doc_id, "short")


class TestDenseRetrievers(unittest.TestCase):
    def test_tfidf_retriever(self):
        hits = TfidfRetriever().index(DOCS).search("ضغط الدم والقلب", k=2)
        self.assertEqual(hits[0].doc_id, "d3")
        self.assertTrue(hits[0].snippet)

    def test_lsa_retriever(self):
        hits = LSARetriever(n_components=4).index(DOCS) \
            .search("البيانات والنماذج", k=3)
        self.assertEqual(len(hits), 3)
        self.assertIn(hits[0].doc_id, ("d1", "d2"))


class TestVectorStore(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        self.store.add_many([("a", [1.0, 0.0], {"topic": "x"}),
                             ("b", [0.9, 0.1], {"topic": "x"}),
                             ("c", [0.0, 1.0], {"topic": "y"})])

    def test_exact_search_order(self):
        hits = self.store.search([1.0, 0.0], k=3)
        self.assertEqual([h.doc_id for h in hits], ["a", "b", "c"])
        self.assertAlmostEqual(hits[0].score, 1.0)

    def test_metadata_filter(self):
        hits = self.store.search(
            [1.0, 0.0], k=3,
            filter_fn=lambda _id, meta: meta.get("topic") == "y")
        self.assertEqual([h.doc_id for h in hits], ["c"])

    def test_remove_and_contains(self):
        self.assertIn("a", self.store)
        self.assertTrue(self.store.remove("a"))
        self.assertNotIn("a", self.store)
        self.assertIsNone(self.store.get("a"))

    def test_dim_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.store.add("z", [1.0, 0.0, 0.0])

    def test_most_similar_to_doc_excludes_self(self):
        hits = self.store.most_similar_to_doc("a", k=2)
        self.assertEqual(hits[0].doc_id, "b")
        self.assertNotIn("a", [h.doc_id for h in hits])


class TestLSH(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(0)
        cls.vectors = {}
        # 4 tight clusters in 32-d
        for c in range(4):
            centre = [rng.gauss(0, 1) for _ in range(32)]
            for i in range(25):
                cls.vectors[f"c{c}-{i}"] = [x + rng.gauss(0, 0.15)
                                            for x in centre]
        cls.lsh = LSHIndex(32, n_tables=10, n_bits=8, seed=3)
        cls.lsh.add_many(list(cls.vectors.items()))

    def test_search_finds_cluster_mates(self):
        query = self.vectors["c1-0"]
        hits = self.lsh.search(query, k=5)
        self.assertTrue(hits)
        self.assertTrue(all(h.doc_id.startswith("c1-") for h in hits))

    def test_recall_vs_exact_reasonable(self):
        queries = [self.vectors[f"c{c}-0"] for c in range(4)]
        self.assertGreaterEqual(self.lsh.recall_vs_exact(queries, k=5), 0.6)

    def test_candidates_subset_of_docs(self):
        cand = self.lsh.candidates(self.vectors["c0-0"])
        self.assertTrue(cand <= set(self.vectors))
        self.assertIn("c0-0", cand)

    def test_remove(self):
        lsh = LSHIndex(4, n_tables=4, n_bits=4)
        lsh.add("x", [1.0, 0, 0, 0])
        self.assertTrue(lsh.remove("x"))
        self.assertEqual(len(lsh), 0)
        self.assertEqual(lsh.search([1.0, 0, 0, 0]), [])

    def test_stats(self):
        stats = self.lsh.stats()
        self.assertEqual(stats["docs"], 100)
        self.assertGreater(stats["buckets"], 0)


class TestFusionAndHybrid(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
        self.assertIn(fused[0][0], ("a", "b"))
        self.assertEqual(fused[-1][0], "d")  # only in one list, last there

    def test_rrf_weights(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]],
                                       weights=[10.0, 1.0])
        self.assertEqual(fused[0][0], "a")

    def test_weighted_score_fusion(self):
        bm25 = BM25Index().add_many(DOCS)
        ranking = bm25.search("البيانات", k=4)
        fused = weighted_score_fusion([ranking, ranking])
        self.assertEqual(fused[0][0], ranking[0].doc_id)

    def test_hybrid_search(self):
        hybrid = HybridRetriever(n_components=4).index(DOCS)
        hits = hybrid.search("الشبكات العصبية والبيانات", k=3)
        self.assertEqual(hits[0].doc_id, "d1")
        self.assertEqual(hits[0].source, "hybrid")

    def test_hybrid_components(self):
        hybrid = HybridRetriever(n_components=4).index(DOCS)
        parts = hybrid.search_components("اللقاح والفيروسات", k=2)
        self.assertEqual(set(parts), {"bm25", "dense", "hybrid"})
        self.assertEqual(parts["bm25"][0].doc_id, "d4")

    def test_rocchio_expand(self):
        q = {0: 1.0}
        expanded = rocchio_expand(q, [{0: 0.5, 1: 0.8}, {1: 0.6, 2: 0.4}],
                                  top_terms=2)
        self.assertIn(0, expanded)
        self.assertLessEqual(len(expanded), 2)
        self.assertGreater(expanded[0], 1.0)  # alpha*q + feedback

    def test_query_expansion_with_embeddings(self):
        model = Word2Vec(dim=24, epochs=4, min_count=2, seed=2) \
            .train(generate_demo_sentences(repeats=2))
        expanded = expand_query_with_embeddings("البيانات", model,
                                                per_term=2,
                                                min_similarity=0.0)
        self.assertTrue(expanded.startswith("البيانات"))
        self.assertGreater(len(expanded.split()), 1)


class TestReranker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bm25 = BM25Index().add_many(DOCS)
        cls.extractor = RerankerFeatures(bm25=cls.bm25)

    def test_feature_vector_shape_and_ranges(self):
        feats = self.extractor.extract("الشبكات العصبية", DOCS[0])
        self.assertEqual(len(feats), len(RerankerFeatures.FEATURE_NAMES))
        self.assertGreater(feats[0], 0)          # bm25
        self.assertEqual(feats[3], 1.0)          # term coverage
        self.assertEqual(feats[4], 1.0)          # exact phrase in title/body

    def test_features_irrelevant_doc(self):
        feats = self.extractor.extract("الشبكات العصبية", DOCS[4])
        self.assertEqual(feats[3], 0.0)          # no coverage

    def test_train_and_rerank(self):
        triples = []
        for query, good in [("الشبكات العصبية والبيانات", "d1"),
                            ("ضغط الدم والقلب", "d3"),
                            ("اللقاح والفيروسات", "d4"),
                            ("المباراة والهدف", "d5")]:
            for doc in DOCS:
                triples.append((query, doc, 1 if doc.doc_id == good else 0))
        reranker = LinearReranker(epochs=200).fit(triples, self.extractor)
        self.assertLess(reranker.loss_history_[-1],
                        reranker.loss_history_[0])
        candidates = self.bm25.search("الشبكات العصبية والبيانات", k=6)
        reranked = reranker.rerank("الشبكات العصبية والبيانات", candidates,
                                   {d.doc_id: d for d in DOCS})
        self.assertEqual(reranked[0].doc_id, "d1")
        self.assertTrue(all(0.0 <= r.score <= 1.0 for r in reranked))

    def test_feature_importance(self):
        reranker = LinearReranker(epochs=10)
        reranker.fit_features([[1.0] * 10, [0.0] * 10], [1, 0])
        importance = reranker.feature_importance()
        self.assertEqual(len(importance), 10)


class TestMetrics(unittest.TestCase):
    REL = {"a": 2, "b": 1, "c": 1}

    def test_recall_precision_hit(self):
        ranked = ["a", "x", "b", "y"]
        self.assertAlmostEqual(recall_at_k(ranked, self.REL, 3), 2 / 3)
        self.assertAlmostEqual(precision_at_k(ranked, self.REL, 4), 0.5)
        self.assertEqual(hit_at_k(ranked, self.REL, 1), 1.0)
        self.assertEqual(hit_at_k(["x", "y"], self.REL, 2), 0.0)

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(reciprocal_rank(["x", "a"], self.REL), 0.5)
        self.assertEqual(reciprocal_rank(["x"], self.REL), 0.0)

    def test_average_precision(self):
        # hits at ranks 1 and 3: (1/1 + 2/3) / 3 relevant
        self.assertAlmostEqual(
            average_precision(["a", "x", "b"], self.REL), (1 + 2 / 3) / 3)

    def test_ndcg_perfect_and_imperfect(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b", "c"], self.REL, 3), 1.0)
        self.assertLess(ndcg_at_k(["c", "b", "a"], self.REL, 3), 1.0)
        self.assertEqual(ndcg_at_k(["x"], self.REL, 3), 0.0)

    def test_evaluate_rankings(self):
        metrics = evaluate_rankings(
            {"q1": ["a", "b"], "q2": ["x", "c"]},
            {"q1": {"a": 1, "b": 1}, "q2": {"c": 1}})
        self.assertEqual(metrics["queries"], 2)
        self.assertAlmostEqual(metrics["recall@10"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], 0.75)


class TestBenchmarkDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.queries, cls.qrels = build_benchmark_dataset()

    def test_dataset_size(self):
        self.assertGreaterEqual(len(self.docs), 60)
        self.assertGreaterEqual(len(self.queries), 40)

    def test_qrels_reference_real_docs(self):
        doc_ids = {d.doc_id for d in self.docs}
        for qid, rel in self.qrels.items():
            self.assertTrue(rel)
            self.assertTrue(set(rel) <= doc_ids)
            self.assertTrue(all(g in (1, 2) for g in rel.values()))

    def test_unique_doc_ids_and_queries(self):
        self.assertEqual(len({d.doc_id for d in self.docs}),
                         len(self.docs))
        self.assertEqual(len({q["qid"] for q in self.queries}),
                         len(self.queries))

    def test_bm25_beats_chance_on_benchmark(self):
        index = BM25Index().add_many(self.docs)
        rankings = {q["qid"]: [r.doc_id for r in
                                index.search(q["text"], k=10)]
                    for q in self.queries}
        metrics = evaluate_rankings(rankings, self.qrels)
        self.assertGreater(metrics["recall@10"], 0.7)
        self.assertGreater(metrics["mrr"], 0.7)

    def test_run_benchmark_structure(self):
        bench = run_benchmark(repeats=1, lsa_components=8)
        self.assertEqual(bench["documents"], len(self.docs))
        self.assertEqual(bench["queries"], len(self.queries))
        self.assertEqual(len(bench["systems"]), 4)
        for data in bench["systems"].values():
            self.assertIn("ndcg@10", data["metrics"])
            self.assertGreater(data["latency_ms_mean"], 0)
            self.assertGreater(data["index_ms"], 0)
        table = format_benchmark_table(bench)
        self.assertIn("BM25", table)
        self.assertIn("Hybrid", table)

    def test_snippet_contains_query_term(self):
        snippet = make_snippet(DOCS[0].text, "البيانات")
        self.assertIn("البيانات", snippet)

    def test_hashing_vectors_in_store(self):
        hasher = HashingVectorizer(dim=64)
        store = VectorStore()
        for doc in DOCS:
            store.add(doc.doc_id, hasher.transform_one(doc.full_text))
        hits = store.search(hasher.transform_one("الشبكات العصبية"), k=2)
        self.assertEqual(hits[0].doc_id, "d1")


if __name__ == "__main__":
    unittest.main()
