"""Tests for arabic_ai.chunking (normalisation, tokenisation, strategies)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.chunking import (  # noqa: E402
    Chunk,
    apply_overlap,
    chunk_document,
    chunk_documents,
    chunk_stats,
    deduplicate_chunks,
    fixed_size_chunking,
    light_stem,
    merge_small_chunks,
    normalize_arabic,
    paragraph_chunking,
    recursive_chunking,
    remove_stopwords,
    semantic_chunking,
    sentence_chunking,
    sentence_similarities,
    split_paragraphs,
    split_sentences,
    tokenize,
    word_count,
)

TEXT = (
    "تفتح المكتبة أبوابها صباحا. يستعير الطالب ثلاثة كتب من المكتبة. "
    "مدة الاستعارة أربعة عشر يوما. غرامة التأخير خمسة جنيهات. "
    "تضم المكتبة قاعات مذاكرة هادئة. يعمل أمناء المكتبة على مساعدة الطلاب."
)


class TestNormalization(unittest.TestCase):
    def test_alef_variants_unified(self):
        self.assertEqual(normalize_arabic("إسلام أحمد آمن"), "اسلام احمد امن")

    def test_ta_marbuta_and_ya(self):
        self.assertEqual(normalize_arabic("مدرسة كبرى"), "مدرسه كبري")

    def test_diacritics_and_tatweel_removed(self):
        self.assertEqual(normalize_arabic("الكتـــابُ"), "الكتاب")

    def test_arabic_indic_digits(self):
        self.assertEqual(normalize_arabic("عام ١٩٩٢"), "عام 1992")

    def test_punctuation_option(self):
        self.assertEqual(
            normalize_arabic("مرحبا، بالعالم!", keep_punctuation=False),
            "مرحبا بالعالم",
        )

    def test_empty(self):
        self.assertEqual(normalize_arabic(""), "")


class TestTokenizeStem(unittest.TestCase):
    def test_tokenize_stems_definite_article(self):
        self.assertIn("كتاب", tokenize("الكتاب جديد"))

    def test_light_stem_prefixes(self):
        self.assertEqual(light_stem("والكتاب"), "كتاب")
        self.assertEqual(light_stem("بالجامعة".replace("ة", "ه")), "جامع")

    def test_light_stem_keeps_root_initial_ba(self):
        # برنامج / بغداد must not lose their first root letter.
        self.assertEqual(light_stem("برنامج"), "برنامج")
        self.assertEqual(light_stem("بغداد"), "بغداد")

    def test_light_stem_suffix(self):
        self.assertEqual(light_stem("كتابهم"), "كتاب")

    def test_short_tokens_untouched(self):
        self.assertEqual(light_stem("يد"), "يد")
        self.assertEqual(light_stem("2024"), "2024")

    def test_stopwords_removed_surface_and_clitic(self):
        tokens = tokenize("التي في وكم كتاب", remove_stopwords_flag=True)
        self.assertEqual(tokens, ["كتاب"])

    def test_remove_stopwords_helper(self):
        self.assertEqual(remove_stopwords(["في", "كتاب"]), ["كتاب"])

    def test_word_count(self):
        self.assertEqual(word_count("واحد اثنان ثلاثة"), 3)


class TestSplitting(unittest.TestCase):
    def test_split_sentences_arabic_punctuation(self):
        parts = split_sentences("هل جاء الطالب؟ نعم جاء. ثم غادر!")
        self.assertEqual(len(parts), 3)

    def test_split_sentences_keeps_decimal(self):
        parts = split_sentences("المعدل 3.5 من أربعة. هذا جيد.")
        self.assertEqual(len(parts), 2)
        self.assertIn("3.5", parts[0])

    def test_split_sentences_empty(self):
        self.assertEqual(split_sentences("   "), [])

    def test_split_paragraphs(self):
        self.assertEqual(len(split_paragraphs("أ\n\nب\n\nج")), 3)


class TestFixedChunking(unittest.TestCase):
    def test_fixed_words_overlap(self):
        text = " ".join(f"كلمة{i}" for i in range(20))
        chunks = fixed_size_chunking(text, size=8, overlap=2, doc_id="d")
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(c.words <= 8 for c in chunks))
        # Overlap: tail of chunk 0 reappears at head of chunk 1.
        self.assertEqual(
            chunks[0].text.split()[-2:], chunks[1].text.split()[:2]
        )

    def test_fixed_chars(self):
        chunks = fixed_size_chunking("أ" * 100, size=30, overlap=5, unit="chars")
        self.assertGreaterEqual(len(chunks), 4)

    def test_fixed_invalid_params(self):
        with self.assertRaises(ValueError):
            fixed_size_chunking(TEXT, size=5, overlap=5)
        with self.assertRaises(ValueError):
            fixed_size_chunking(TEXT, size=0)
        with self.assertRaises(ValueError):
            fixed_size_chunking(TEXT, unit="bytes")

    def test_fixed_empty(self):
        self.assertEqual(fixed_size_chunking(""), [])


class TestSentenceChunking(unittest.TestCase):
    def test_groups_whole_sentences(self):
        chunks = sentence_chunking(TEXT, max_sentences=2, overlap_sentences=0)
        self.assertEqual(len(chunks), 3)
        self.assertIn("تفتح المكتبة", chunks[0].text)

    def test_sentence_overlap(self):
        chunks = sentence_chunking(TEXT, max_sentences=3, overlap_sentences=1)
        self.assertIn("مدة الاستعارة", chunks[0].text)
        self.assertIn("مدة الاستعارة", chunks[1].text)

    def test_max_words_cap(self):
        chunks = sentence_chunking(
            TEXT, max_sentences=6, overlap_sentences=0, max_words=10
        )
        self.assertTrue(all(c.words <= 12 for c in chunks))
        self.assertGreater(len(chunks), 1)

    def test_metadata_propagates(self):
        chunks = sentence_chunking(
            TEXT, doc_id="lib", title="المكتبة", topic="university"
        )
        self.assertTrue(
            all(c.doc_id == "lib" and c.topic == "university" for c in chunks)
        )
        self.assertTrue(all(c.chunk_id.startswith("lib#") for c in chunks))


class TestOtherStrategies(unittest.TestCase):
    def test_paragraph_chunking(self):
        text = "فقرة أولى قصيرة.\n\nفقرة ثانية قصيرة أيضا."
        self.assertEqual(len(paragraph_chunking(text)), 2)

    def test_semantic_cuts_on_topic_shift(self):
        text = (
            "يدرس الطالب الرياضيات في الجامعة. يحب الطالب مقررات الرياضيات. "
            "تطبخ الأم الطعام في المطبخ. يأكل الأطفال الطعام اللذيذ."
        )
        chunks = semantic_chunking(text, threshold=0.05, max_sentences=4)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("الرياضيات", chunks[0].text)

    def test_semantic_invalid_threshold(self):
        with self.assertRaises(ValueError):
            semantic_chunking(TEXT, threshold=2.0)

    def test_sentence_similarities_length(self):
        sims = sentence_similarities(TEXT)
        self.assertEqual(len(sims), len(split_sentences(TEXT)) - 1)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in sims))

    def test_recursive_respects_cap(self):
        long_para = " ".join([TEXT] * 4)
        chunks = recursive_chunking(long_para, max_words=40, overlap_words=5)
        self.assertTrue(all(c.words <= 40 for c in chunks))

    def test_apply_overlap(self):
        chunks = sentence_chunking(TEXT, max_sentences=2, overlap_sentences=0)
        overlapped = apply_overlap(chunks, 3)
        self.assertEqual(overlapped[0].text, chunks[0].text)
        self.assertTrue(
            overlapped[1].text.startswith(" ".join(chunks[0].text.split()[-3:]))
        )
        self.assertEqual(apply_overlap(chunks, 0), chunks)


class TestDispatchAndPost(unittest.TestCase):
    def test_chunk_document_strategies(self):
        doc = {"id": "d1", "title": "عنوان", "topic": "t", "text": TEXT}
        for strategy, kwargs in [
            ("fixed", {"size": 10, "overlap": 2}),
            ("sentence", {}),
            ("paragraph", {}),
            ("semantic", {}),
            ("recursive", {}),
        ]:
            chunks = chunk_document(doc, strategy=strategy, **kwargs)
            self.assertTrue(chunks, strategy)
            self.assertTrue(all(c.strategy == strategy for c in chunks))

    def test_chunk_document_unknown_strategy(self):
        with self.assertRaises(ValueError):
            chunk_document(TEXT, strategy="magic")

    def test_chunk_documents_order(self):
        docs = [{"id": "a", "text": TEXT}, {"id": "b", "text": TEXT}]
        chunks = chunk_documents(docs)
        self.assertEqual(chunks[0].doc_id, "a")
        self.assertEqual(chunks[-1].doc_id, "b")

    def test_deduplicate(self):
        chunks = [Chunk(text=TEXT, doc_id="a"), Chunk(text=TEXT, doc_id="b")]
        self.assertEqual(len(deduplicate_chunks(chunks)), 1)

    def test_merge_small_chunks(self):
        chunks = [
            Chunk(text="قصير.", doc_id="a", index=0),
            Chunk(text=TEXT, doc_id="a", index=1),
        ]
        merged = merge_small_chunks(chunks, min_words=8)
        self.assertEqual(len(merged), 1)
        self.assertIn("قصير", merged[0].text)

    def test_chunk_stats(self):
        chunks = sentence_chunking(TEXT, doc_id="d")
        stats = chunk_stats(chunks)
        self.assertEqual(stats["count"], len(chunks))
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(chunk_stats([])["count"], 0)

    def test_chunk_roundtrip_dict(self):
        chunk = sentence_chunking(TEXT, doc_id="d", title="t")[0]
        clone = Chunk.from_dict(chunk.to_dict())
        self.assertEqual(clone.chunk_id, chunk.chunk_id)
        self.assertEqual(clone.text, chunk.text)


if __name__ == "__main__":
    unittest.main()
