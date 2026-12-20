"""Tests for arabic_ai.rag (ingestion, rewriting, TF-IDF, answering, eval)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.chunking import Chunk  # noqa: E402
from arabic_ai.rag import (  # noqa: E402
    ABSTENTION_TEXT,
    EVAL_QUESTIONS,
    ConversationMemory,
    Document,
    QueryRewriter,
    RAGEngine,
    TFIDFIndex,
    Turn,
    evaluate_engine,
    faithfulness_check,
    ingest_directory,
    ingest_file,
    load_bundled_documents,
    load_bundled_engine,
    parse_jsonl,
    parse_markdown,
)


class BundledEngineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = load_bundled_engine()


class TestIngestion(unittest.TestCase):
    def test_bundled_corpus_shape(self):
        docs = load_bundled_documents()
        self.assertEqual(len(docs), 16)
        topics = {d.topic for d in docs}
        self.assertEqual(topics, {"university", "clinic", "ai", "history"})
        self.assertTrue(all(d.title and d.text for d in docs))

    def test_parse_jsonl_and_errors(self):
        docs = parse_jsonl('{"id":"a","text":"نص أول"}\n\n{"id":"b","text":"نص ثان"}')
        self.assertEqual([d.id for d in docs], ["a", "b"])
        with self.assertRaises(ValueError):
            parse_jsonl("{not json}")
        with self.assertRaises(ValueError):
            parse_jsonl('["قائمة"]')

    def test_document_from_mapping_aliases(self):
        doc = Document.from_mapping(
            {"doc_id": "x", "content": "محتوى", "extra": 1}
        )
        self.assertEqual(doc.id, "x")
        self.assertEqual(doc.metadata["extra"], 1)
        with self.assertRaises(ValueError):
            Document(id="", text="نص")
        with self.assertRaises(ValueError):
            Document(id="x", text="  ")

    def test_parse_markdown_strips_markup(self):
        title, plain = parse_markdown(
            "# عنوان رئيسي\n\nنص **مهم** مع [رابط](http://x.y).\n\n- بند أول"
        )
        self.assertEqual(title, "عنوان رئيسي")
        self.assertIn("نص مهم مع رابط", plain)
        self.assertNotIn("http", plain)
        self.assertNotIn("**", plain)

    def test_ingest_files_and_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("نص عربي عن الجامعة والطلاب.", encoding="utf-8")
            (root / "b.md").write_text("# عنوان\n\nنص عن العيادة والطبيب.", encoding="utf-8")
            (root / "c.jsonl").write_text(
                json.dumps({"id": "c1", "text": "نص عن التاريخ والحضارة."},
                           ensure_ascii=False),
                encoding="utf-8",
            )
            (root / "ignore.csv").write_text("x,y", encoding="utf-8")
            docs = ingest_directory(root)
            self.assertEqual(len(docs), 3)
            self.assertEqual(ingest_file(root / "b.md")[0].title, "عنوان")
            with self.assertRaises(ValueError):
                ingest_file(root / "ignore.csv")
            with self.assertRaises(NotADirectoryError):
                ingest_directory(root / "a.txt")


class TestQueryRewriting(unittest.TestCase):
    def setUp(self):
        self.rewriter = QueryRewriter()

    def test_dialect_to_msa(self):
        rw = self.rewriter.rewrite("ازاي احجز ميعاد عند الدكتور؟")
        self.assertIn("كيف", rw.rewritten)
        self.assertIn("موعد", rw.rewritten)
        self.assertIn("الطبيب", rw.rewritten)
        self.assertGreaterEqual(len(rw.dialect_replacements), 3)

    def test_levantine_and_gulf(self):
        rw = self.rewriter.rewrite("بدي اعرف وين العيادة هلق")
        self.assertIn("اين", rw.rewritten)
        self.assertIn("الان", rw.rewritten)

    def test_synonym_expansion_reduced_weight(self):
        rw = self.rewriter.rewrite("ما رسوم الجامعة؟")
        self.assertEqual(rw.terms["رسوم"], 1.0)
        self.assertTrue(any(w < 1.0 for w in rw.terms.values()))
        self.assertTrue(rw.expansions)

    def test_synonym_via_stem_possessive(self):
        rw = self.rewriter.rewrite("وما رسومه؟")
        self.assertIn("رسم", rw.terms)

    def test_normalisation_in_rewrite(self):
        rw = self.rewriter.rewrite("مَا مَوَاعِيدُ العيادة؟")
        self.assertIn("عياد", rw.terms)

    def test_context_terms_added(self):
        rw = self.rewriter.rewrite("وما رسومه؟", context_terms=["عياد", "نور"])
        self.assertEqual(rw.terms["عياد"], 0.6)

    def test_rewriter_validation(self):
        with self.assertRaises(ValueError):
            QueryRewriter(synonym_weight=0)


class TestTFIDFIndex(unittest.TestCase):
    def setUp(self):
        self.index = TFIDFIndex()
        self.index.fit([
            Chunk(text="تفتح المكتبة صباحا ويستعير الطالب الكتب.",
                  doc_id="lib", title="المكتبة"),
            Chunk(text="يحجز المريض موعدا عند الطبيب في العيادة.",
                  doc_id="clinic", title="العيادة"),
            Chunk(text="سقطت غرناطة آخر ممالك الأندلس.",
                  doc_id="hist", title="الأندلس"),
        ])

    def test_search_ranks_relevant_first(self):
        results = self.index.search("استعارة الكتب من المكتبة")
        self.assertEqual(results[0].doc_id, "lib")
        self.assertGreater(results[0].score, 0)

    def test_search_weighted_terms_and_topk(self):
        results = self.index.search({"عياد": 1.0, "طبيب": 1.0}, top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].doc_id, "clinic")

    def test_search_no_match_and_empty(self):
        self.assertEqual(self.index.search("طقس غدا مطر"), [])
        self.assertEqual(TFIDFIndex().search("مكتبة"), [])
        with self.assertRaises(ValueError):
            self.index.search("مكتبة", top_k=0)

    def test_add_remove_clear(self):
        self.index.add([Chunk(text="نص جديد عن الروبوتات.", doc_id="ai")])
        self.assertEqual(len(self.index), 4)
        self.assertEqual(self.index.remove_document("ai"), 1)
        self.assertEqual(self.index.remove_document("ai"), 0)
        self.index.clear()
        self.assertEqual(len(self.index), 0)

    def test_stats_and_persistence_roundtrip(self):
        stats = self.index.stats()
        self.assertEqual(stats["documents"], 3)
        self.assertGreater(stats["vocabulary"], 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            self.index.save(path)
            loaded = TFIDFIndex.load(path)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(loaded.search("مكتبة")[0].doc_id, "lib")


class TestAnswering(BundledEngineCase):
    def test_cited_answer_with_sources(self):
        answer = self.engine.ask("ما مواعيد مكتبة الجامعة المركزية؟")
        self.assertFalse(answer.abstained)
        self.assertIn("[1]", answer.text)
        self.assertEqual(answer.cited_doc_ids[0], "uni_library")
        self.assertIn("المصادر", answer.render())
        self.assertGreater(answer.confidence, 0.3)
        self.assertGreaterEqual(answer.latency_ms, 0)

    def test_answer_is_faithful_by_construction(self):
        answer = self.engine.ask("كم رسوم فتح ملف التقديم في الجامعة؟")
        self.assertIsNotNone(answer.faithfulness)
        self.assertEqual(answer.faithfulness.score, 1.0)
        self.assertTrue(answer.faithfulness.passed)

    def test_dialect_question_answered(self):
        answer = self.engine.ask("ازاي احجز ميعاد كشف في عيادة النور؟")
        self.assertFalse(answer.abstained)
        self.assertIn("clinic_booking", answer.cited_doc_ids)

    def test_abstains_on_unanswerable(self):
        for question in (
            "ما حالة الطقس غدا في الإسكندرية؟",
            "كم سعر الذهب اليوم؟",
            "من فاز في مباراة كرة القدم أمس؟",
        ):
            answer = self.engine.ask(question)
            self.assertTrue(answer.abstained, question)
            self.assertEqual(answer.text, ABSTENTION_TEXT)
            self.assertEqual(answer.citations, [])

    def test_empty_question_raises(self):
        with self.assertRaises(ValueError):
            self.engine.ask("   ")

    def test_answer_to_dict_serialisable(self):
        payload = self.engine.ask("ما فرط التخصيص في تعلم الآلة؟").to_dict()
        json.dumps(payload, ensure_ascii=False)
        self.assertEqual(payload["citations"][0]["doc_id"], "ai_ml")

    def test_engine_stats(self):
        stats = self.engine.stats()
        self.assertEqual(stats["documents"], 16)
        self.assertGreater(stats["chunks"], 40)
        self.assertEqual(set(stats["topics"]),
                         {"university", "clinic", "ai", "history"})

    def test_add_replace_remove_document(self):
        engine = RAGEngine()
        engine.add_document({"id": "x", "title": "روبوتات",
                             "text": "تعمل الروبوتات في المصانع الحديثة بدقة عالية."})
        engine.add_document({"id": "x", "title": "روبوتات",
                             "text": "تستخدم الروبوتات في الجراحة الدقيقة بالمستشفيات."})
        self.assertEqual(engine.stats()["documents"], 1)
        answer = engine.ask("أين تستخدم الروبوتات في الجراحة؟")
        self.assertFalse(answer.abstained)
        self.assertTrue(engine.remove_document("x"))
        self.assertFalse(engine.remove_document("x"))
        self.assertTrue(engine.ask("أين تستخدم الروبوتات؟").abstained)

    def test_alternative_chunk_strategies_answer(self):
        for strategy, kwargs in [
            ("fixed", {"size": 25, "overlap": 5}),
            ("semantic", {"threshold": 0.05, "max_sentences": 3}),
            ("paragraph", {"max_words": 60}),
            ("recursive", {"max_words": 60, "overlap_words": 8}),
        ]:
            engine = load_bundled_engine(
                chunk_strategy=strategy, chunk_kwargs=kwargs
            )
            answer = engine.ask("كم مجلدا ضمت مكتبة قرطبة الملكية؟")
            self.assertFalse(answer.abstained, strategy)
            self.assertIn("أربعمائة", answer.text, strategy)


class TestFaithfulness(unittest.TestCase):
    def test_supported_answer_passes(self):
        chunk = Chunk(text="تفتح المكتبة في الثامنة صباحا.", doc_id="lib")
        report = faithfulness_check("تفتح المكتبة في الثامنة صباحا. [1]", [chunk])
        self.assertEqual(report.score, 1.0)
        self.assertTrue(report.passed)

    def test_injected_claim_detected(self):
        chunk = Chunk(text="تفتح المكتبة في الثامنة صباحا.", doc_id="lib")
        report = faithfulness_check(
            "تفتح المكتبة في الثامنة صباحا وتوزع حواسيب مجانية على الطلاب. [1]",
            [chunk],
        )
        self.assertLess(report.score, 0.8)
        self.assertFalse(report.passed)
        self.assertTrue(report.unsupported_tokens)

    def test_empty_answer_and_validation(self):
        self.assertTrue(faithfulness_check("", []).passed)
        with self.assertRaises(ValueError):
            faithfulness_check("نص", [], threshold=2.0)


class TestConversationMemory(unittest.TestCase):
    def test_followup_borrows_context(self):
        engine = load_bundled_engine()
        first = engine.chat("ما مواعيد عيادة النور؟")
        self.assertFalse(first.abstained)
        followup = engine.chat("وما رسومه؟")
        self.assertFalse(followup.abstained)
        self.assertIn("ثلاثمائة", followup.text)
        self.assertEqual(len(engine.memory), 2)

    def test_standalone_question_gets_no_context(self):
        memory = ConversationMemory()
        memory.add(Turn("ما مواعيد العيادة؟", "إجابة"))
        self.assertEqual(
            memory.context_terms_for("من أسس مدينة بغداد؟"), []
        )
        self.assertTrue(memory.context_terms_for("وما مواعيده؟"))

    def test_memory_bounded_and_roundtrip(self):
        memory = ConversationMemory(max_turns=2)
        for i in range(4):
            memory.add(Turn(f"سؤال {i}", "جواب"))
        self.assertEqual(len(memory), 2)
        clone = ConversationMemory.from_dict(memory.to_dict())
        self.assertEqual(clone.summary(), memory.summary())
        memory.clear()
        self.assertEqual(len(memory), 0)
        with self.assertRaises(ValueError):
            ConversationMemory(max_turns=0)


class TestEvaluation(BundledEngineCase):
    def test_eval_set_size_and_mix(self):
        self.assertGreaterEqual(len(EVAL_QUESTIONS), 40)
        answerable = [q for q in EVAL_QUESTIONS if q.answerable]
        unanswerable = [q for q in EVAL_QUESTIONS if not q.answerable]
        self.assertGreaterEqual(len(answerable), 35)
        self.assertGreaterEqual(len(unanswerable), 5)
        doc_ids = {d.id for d in load_bundled_documents()}
        for question in answerable:
            self.assertTrue(set(question.expected_doc_ids) <= doc_ids)
            self.assertTrue(question.keywords)

    def test_measured_evaluation_quality(self):
        report = evaluate_engine(self.engine)
        self.assertEqual(report["questions"], len(EVAL_QUESTIONS))
        self.assertGreaterEqual(report["answer_accuracy"], 0.95)
        self.assertGreaterEqual(report["citation_precision"], 0.9)
        self.assertGreaterEqual(report["abstention_correctness"], 0.95)
        self.assertGreater(report["latency_ms"]["mean"], 0)
        self.assertEqual(len(report["results"]), len(EVAL_QUESTIONS))

    def test_evaluate_rejects_empty(self):
        with self.assertRaises(ValueError):
            evaluate_engine(self.engine, [])


if __name__ == "__main__":
    unittest.main()
