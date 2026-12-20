"""Tests for arabic_ai.tokenize and arabic_ai.corpus."""

import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from arabic_ai.corpus import (
    DEMO_LABEL,
    Document,
    QualityConfig,
    assess_quality,
    clean_corpus,
    coerce_document,
    corpus_stats,
    dedupe_exact,
    dedupe_near,
    demo_corpus,
    export_csv,
    export_jsonl,
    filter_quality,
    jaccard,
    label_distribution,
    load_corpus,
    load_csv,
    load_jsonl,
    load_txt,
    near_duplicate_pairs,
    quality_report,
    shingles,
    stratified_split,
    token_frequency,
    train_test_split_stratified,
    type_token_ratio,
    zipf_fit,
)
from arabic_ai.tokenize import (
    BPETokenizer,
    Vocabulary,
    char_ngrams,
    detokenize,
    split_paragraphs,
    split_sentences,
    tokenize,
    tokenize_with_offsets,
    word_ngrams,
    word_tokenize,
)

TRAIN_TEXTS = [
    "الطالب يدرس في الجامعة كل يوم",
    "الطالبة تدرس في الجامعة كل يوم",
    "يدرس الطالب اللغة العربية في الجامعة",
    "الكتاب جديد والمكتبة كبيرة",
    "الطالب يقرأ الكتاب في المكتبة",
    "تدرس الطالبة اللغة العربية كل يوم",
] * 4


class TestWordTokenize(unittest.TestCase):
    def test_basic_arabic(self):
        self.assertEqual(
            word_tokenize("السَّلَامُ عَلَيْكُمْ! كيف الحال؟"),
            ["السلام", "عليكم", "كيف", "الحال"],
        )

    def test_digits_folded(self):
        self.assertEqual(word_tokenize("عام ٢٠٢٦"), ["عام", "2026"])

    def test_keep_punctuation(self):
        self.assertEqual(
            word_tokenize("مرحبا، كيف الحال؟", keep_punctuation=True),
            ["مرحبا", "،", "كيف", "الحال", "؟"],
        )

    def test_without_normalization(self):
        self.assertEqual(
            word_tokenize("المدرسةُ", normalize_text=False), ["المدرسة"]
        )

    def test_mixed_latin_and_numbers(self):
        self.assertEqual(
            word_tokenize("نموذج BERT صدر عام 2018"),
            ["نموذج", "bert", "صدر", "عام", "2018"],
        )

    def test_decimal_number_single_token(self):
        self.assertEqual(word_tokenize("النسبة 3.14 تقريبا"), ["النسبه", "3.14", "تقريبا"])

    def test_min_length(self):
        self.assertEqual(word_tokenize("في البيت كتاب", min_length=3), ["البيت", "كتاب"])
        with self.assertRaises(ValueError):
            word_tokenize("كتاب", min_length=0)

    def test_empty(self):
        self.assertEqual(word_tokenize(""), [])
        self.assertEqual(word_tokenize("؟!..."), [])

    def test_type_error(self):
        with self.assertRaises(TypeError):
            word_tokenize(None)  # type: ignore[arg-type]

    def test_alias_tokenize(self):
        self.assertEqual(tokenize("كتاب جديد"), ["كتاب", "جديد"])

    def test_offsets(self):
        tokens = tokenize_with_offsets("كتاب جديد", normalize_text=False)
        self.assertEqual([(t.text, t.start, t.end) for t in tokens],
                         [("كتاب", 0, 4), ("جديد", 5, 9)])
        self.assertTrue(all(t.is_word for t in tokens))

    def test_detokenize(self):
        self.assertEqual(detokenize(["مرحبا", "،", "كيف", "الحال", "؟"]),
                         "مرحبا، كيف الحال؟")
        self.assertEqual(detokenize([]), "")


class TestSentences(unittest.TestCase):
    def test_arabic_terminators(self):
        self.assertEqual(
            split_sentences("ذهب الطالب إلى الجامعة. هل حضر المحاضرة؟ نعم!"),
            ["ذهب الطالب إلى الجامعة.", "هل حضر المحاضرة؟", "نعم!"],
        )

    def test_decimal_not_terminator(self):
        self.assertEqual(
            split_sentences("النسبة 3.14 تقريبا. انتهى الدرس."),
            ["النسبة 3.14 تقريبا.", "انتهى الدرس."],
        )

    def test_abbreviation_not_terminator(self):
        result = split_sentences("قال د. أحمد إن الدرس انتهى. ثم غادر.")
        self.assertEqual(len(result), 2)
        self.assertIn("د. أحمد", result[0])

    def test_ellipsis_and_quotes(self):
        result = split_sentences("قال: «سأعود غدا...» ثم مشى. انتهى.")
        self.assertEqual(len(result), 2)

    def test_newline_headline(self):
        self.assertEqual(
            split_sentences("عنوان الخبر\nنص الخبر هنا."),
            ["عنوان الخبر", "نص الخبر هنا."],
        )

    def test_no_terminator_and_empty(self):
        self.assertEqual(split_sentences("جملة بلا نقطة"), ["جملة بلا نقطة"])
        self.assertEqual(split_sentences(""), [])
        self.assertEqual(split_sentences("   "), [])

    def test_split_paragraphs(self):
        self.assertEqual(
            split_paragraphs("فقرة أولى.\n\nفقرة ثانية.\n\n\nثالثة."),
            ["فقرة أولى.", "فقرة ثانية.", "ثالثة."],
        )


class TestNgrams(unittest.TestCase):
    def test_char_ngrams(self):
        self.assertEqual(char_ngrams("كتاب", 2), ["كت", "تا", "اب"])

    def test_char_ngrams_range_and_pad(self):
        grams = char_ngrams("اب", (1, 2))
        self.assertEqual(grams, ["ا", "ب", "اب"])
        self.assertIn(" ا", char_ngrams("اب", 2, pad=True))

    def test_char_ngrams_bad_n(self):
        with self.assertRaises(ValueError):
            char_ngrams("كتاب", 0)
        with self.assertRaises(ValueError):
            char_ngrams("كتاب", (3, 2))

    def test_word_ngrams(self):
        self.assertEqual(
            word_ngrams(["الطالب", "يدرس", "العربية"], 2),
            [("الطالب", "يدرس"), ("يدرس", "العربية")],
        )
        self.assertEqual(word_ngrams(["كتاب"], 2), [])


class TestVocabulary(unittest.TestCase):
    def test_build_order_and_specials(self):
        vocab = Vocabulary.build(["كتاب كتاب قلم", "كتاب دفتر"])
        self.assertEqual(vocab.tokens[:4], ["<pad>", "<unk>", "<bos>", "<eos>"])
        self.assertEqual(vocab.tokens[4], "كتاب")  # most frequent first
        self.assertEqual(len(vocab), 4 + 3)

    def test_min_freq_and_max_size(self):
        vocab = Vocabulary.build(["كتاب كتاب قلم"], min_freq=2)
        self.assertIn("كتاب", vocab)
        self.assertNotIn("قلم", vocab)
        capped = Vocabulary.build(["أ ب ج د ه"], max_size=6)
        self.assertEqual(len(capped), 6)

    def test_encode_decode_unk(self):
        vocab = Vocabulary.build(["كتاب جديد"])
        ids = vocab.encode("كتاب غريب", add_bos=True, add_eos=True)
        self.assertEqual(ids[0], vocab.id_of("<bos>"))
        self.assertEqual(ids[-1], vocab.id_of("<eos>"))
        self.assertIn(vocab.unk_id, ids)
        self.assertEqual(vocab.decode(vocab.encode("كتاب جديد")), "كتاب جديد")

    def test_token_of_out_of_range(self):
        vocab = Vocabulary.build(["كتاب"])
        with self.assertRaises(IndexError):
            vocab.token_of(999)

    def test_save_load_roundtrip(self):
        vocab = Vocabulary.build(TRAIN_TEXTS)
        with tempfile.TemporaryDirectory() as tmp:
            path = vocab.save(Path(tmp) / "vocab.json")
            loaded = Vocabulary.load(path)
        self.assertEqual(loaded.tokens, vocab.tokens)


class TestBPE(unittest.TestCase):
    def setUp(self):
        self.bpe = BPETokenizer().train(TRAIN_TEXTS, vocab_size=80, min_frequency=2)

    def test_training_learns_merges(self):
        self.assertGreater(len(self.bpe.merges), 0)
        self.assertLessEqual(self.bpe.vocab_size, 80)
        self.assertEqual(self.bpe.vocab["<unk>"], 0)

    def test_encode_decode_roundtrip(self):
        text = "الطالب يدرس في الجامعة"
        ids = self.bpe.encode(text)
        self.assertTrue(all(isinstance(i, int) for i in ids))
        self.assertEqual(self.bpe.decode(ids), "الطالب يدرس في الجامعه")

    def test_encode_tokens_end_of_word(self):
        pieces = self.bpe.encode_tokens("الطالب")
        self.assertTrue(pieces[-1].endswith("</w>"))
        self.assertEqual("".join(pieces).replace("</w>", ""), "الطالب")

    def test_unseen_character_becomes_unk(self):
        pieces = self.bpe.encode_tokens("طالبx")
        self.assertIn("<unk>", pieces)

    def test_deterministic_training(self):
        again = BPETokenizer().train(TRAIN_TEXTS, vocab_size=80, min_frequency=2)
        self.assertEqual(again.merges, self.bpe.merges)
        self.assertEqual(again.vocab, self.bpe.vocab)

    def test_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            BPETokenizer().encode("كتاب")

    def test_empty_training_raises(self):
        with self.assertRaises(ValueError):
            BPETokenizer().train(["", "؟؟؟"])

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.bpe.save(Path(tmp) / "bpe.json")
            loaded = BPETokenizer.load(path)
        self.assertEqual(loaded.merges, self.bpe.merges)
        self.assertEqual(loaded.encode("الطالب يدرس"), self.bpe.encode("الطالب يدرس"))

    def test_vocab_size_cap_respected_small(self):
        small = BPETokenizer().train(TRAIN_TEXTS, vocab_size=30, min_frequency=2)
        self.assertLessEqual(small.vocab_size, 30)


class TestDocumentAndLoaders(unittest.TestCase):
    def test_coerce_variants(self):
        self.assertEqual(coerce_document("كتاب").text, "كتاب")
        doc = coerce_document({"text": "كتاب", "dialect": "egyptian"})
        self.assertEqual(doc.label, "egyptian")
        self.assertEqual(doc.dialect, "egyptian")
        with self.assertRaises(ValueError):
            coerce_document({"no_text": 1})
        with self.assertRaises(TypeError):
            coerce_document(42)

    def test_demo_corpus_labelled(self):
        docs = demo_corpus()
        self.assertGreaterEqual(len(docs), 10)
        self.assertTrue(all(d.source == DEMO_LABEL for d in docs))
        self.assertTrue(all(d.label for d in docs))

    def test_load_txt_paragraphs_and_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.txt"
            path.write_text("فقرة أولى هنا.\n\nفقرة ثانية هنا.\n", encoding="utf-8")
            self.assertEqual(len(load_txt(path)), 2)
            self.assertEqual(len(load_corpus(path)), 2)
            self.assertEqual(len(load_txt(path, split="document")), 1)

    def test_load_jsonl_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text(
                '{"id": "a", "text": "كتاب جديد", "label": "msa"}\n'
                "\n"
                '{"text": "قلم أزرق"}\n',
                encoding="utf-8",
            )
            docs = load_jsonl(path)
            self.assertEqual([d.id for d in docs], ["a", "doc-0002"])
            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"text": "سليم"}\nnot json\n', encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                load_jsonl(bad)
            self.assertIn(":2:", str(ctx.exception))

    def test_load_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.csv"
            with path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["id", "text", "label", "extra"])
                writer.writerow(["1", "كتاب جديد على المكتب", "msa", "x"])
                writer.writerow(["2", "", "msa", "y"])  # skipped: empty text
            docs = load_csv(path)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].metadata["extra"], "x")
            with self.assertRaises(ValueError):
                load_csv(path, text_column="missing")

    def test_load_corpus_dispatch_and_errors(self):
        self.assertEqual(len(load_corpus(None)), len(demo_corpus()))
        with self.assertRaises(FileNotFoundError):
            load_corpus("/nonexistent/corpus.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.xml"
            path.write_text("<x/>", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_corpus(path)
            empty = Path(tmp) / "empty.txt"
            empty.write_text("  \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_corpus(empty)

    def test_export_jsonl_roundtrip(self):
        docs = demo_corpus()[:3]
        with tempfile.TemporaryDirectory() as tmp:
            path = export_jsonl(docs, Path(tmp) / "out" / "c.jsonl")
            loaded = load_jsonl(path)
            raw = path.read_text(encoding="utf-8")
        self.assertEqual([d.id for d in loaded], [d.id for d in docs])
        self.assertIn("اللغة", raw)  # Arabic not \u-escaped

    def test_export_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_csv(demo_corpus()[:2], Path(tmp) / "c.csv")
            docs = load_csv(path)
        self.assertEqual(len(docs), 2)


class TestDedupe(unittest.TestCase):
    def test_dedupe_exact_canonical(self):
        docs = [
            Document("1", "السَّلَامُ عَلَيْكُمْ يا أحمد"),
            Document("2", "السلام عليكم يا احمد!"),
            Document("3", "صباح الخير يا أحمد"),
        ]
        kept = dedupe_exact(docs)
        self.assertEqual([d.id for d in kept], ["1", "3"])

    def test_shingles_and_jaccard(self):
        a = shingles("الطالب يدرس اللغة العربية اليوم", 3)
        self.assertEqual(len(a), 3)
        self.assertEqual(jaccard(a, a), 1.0)
        self.assertEqual(jaccard(set(), set()), 1.0)
        self.assertEqual(jaccard(a, set()), 0.0)
        self.assertEqual(shingles("كتاب", 3), {("كتاب",)})
        self.assertEqual(shingles("", 3), set())

    def test_near_duplicate_pairs(self):
        docs = [
            Document("a", "ذهب الطالب إلى الجامعة في الصباح الباكر اليوم"),
            Document("b", "ذهب الطالب إلى الجامعة في الصباح الباكر غدا"),
            Document("c", "طبخت الأم طعاما لذيذا في المطبخ الكبير"),
        ]
        pairs = near_duplicate_pairs(docs, threshold=0.5, shingle_size=3)
        self.assertEqual([(x, y) for x, y, _ in pairs], [("a", "b")])
        self.assertGreater(pairs[0][2], 0.5)

    def test_dedupe_near_keeps_first(self):
        docs = [
            Document("a", "ذهب الطالب إلى الجامعة في الصباح الباكر اليوم"),
            Document("b", "ذهب الطالب إلى الجامعة في الصباح الباكر غدا"),
            Document("c", "طبخت الأم طعاما لذيذا في المطبخ الكبير"),
        ]
        kept = dedupe_near(docs, threshold=0.5, shingle_size=3)
        self.assertEqual([d.id for d in kept], ["a", "c"])

    def test_dedupe_threshold_validation(self):
        with self.assertRaises(ValueError):
            near_duplicate_pairs([], threshold=0)
        with self.assertRaises(ValueError):
            shingles("كتاب", 0)


class TestQuality(unittest.TestCase):
    def test_good_document_passes(self):
        ok, reasons = assess_quality("يدرس الطالب اللغة العربية في الجامعة كل يوم")
        self.assertTrue(ok, reasons)

    def test_short_and_non_arabic_rejected(self):
        ok, reasons = assess_quality("hi")
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("too_few_tokens") for r in reasons))
        ok, reasons = assess_quality("this is an english sentence with words")
        self.assertFalse(ok)
        self.assertTrue(any(r.startswith("low_arabic_ratio") for r in reasons))

    def test_digit_spam_rejected(self):
        ok, reasons = assess_quality("12345 67890 12345 67890 11111")
        self.assertFalse(ok)

    def test_repeated_token_rejected(self):
        ok, reasons = assess_quality("كتاب كتاب كتاب كتاب كتاب كتاب قلم")
        self.assertFalse(ok)
        self.assertTrue(any("repeated" in r for r in reasons))

    def test_filter_and_report(self):
        docs = [
            Document("good", "يدرس الطالب اللغة العربية في الجامعة كل يوم"),
            Document("bad", "x"),
        ]
        self.assertEqual([d.id for d in filter_quality(docs)], ["good"])
        report = quality_report(docs)
        self.assertEqual((report["passed"], report["rejected"]), (1, 1))

    def test_custom_config_relaxes(self):
        cfg = QualityConfig(min_tokens=1, min_chars=1, min_arabic_ratio=0.0)
        ok, _ = assess_quality("hi there friend", cfg)
        self.assertTrue(ok)

    def test_clean_corpus_pipeline(self):
        docs = [
            Document("1", "يدرس الطالب اللغة العربية في الجامعة كل يوم"),
            Document("2", "يدرس الطالب اللغة العربية في الجامعة كل يوم!"),
            Document("3", "x"),
            Document("4", "تطبخ الأم الطعام اللذيذ في المطبخ كل مساء"),
        ]
        kept, report = clean_corpus(docs)
        self.assertEqual([d.id for d in kept], ["1", "4"])
        self.assertEqual(report["input"], 4)
        self.assertEqual(report["kept"], 2)


class TestStats(unittest.TestCase):
    def test_corpus_stats_demo_default(self):
        stats = corpus_stats()  # sibling CLI calls with no arguments
        self.assertEqual(stats["dataset"], DEMO_LABEL)
        self.assertGreater(stats["documents"], 0)
        self.assertGreater(stats["tokens"], stats["types"])
        self.assertTrue(0 < stats["type_token_ratio"] <= 1)
        self.assertIn("zipf", stats)
        self.assertTrue(stats["top_terms"])

    def test_corpus_stats_known_values(self):
        docs = [Document("1", "كتاب كتاب قلم", label="msa"),
                Document("2", "كتاب دفتر", label="egyptian")]
        stats = corpus_stats(docs)
        self.assertEqual(stats["documents"], 2)
        self.assertEqual(stats["tokens"], 5)
        self.assertEqual(stats["types"], 3)
        self.assertAlmostEqual(stats["type_token_ratio"], 0.6)
        self.assertEqual(stats["hapax_legomena"], 2)
        self.assertEqual(stats["labels"], {"msa": 1, "egyptian": 1})
        self.assertEqual(stats["top_terms"][0], {"term": "كتاب", "count": 3})

    def test_corpus_stats_empty(self):
        stats = corpus_stats([])
        self.assertEqual(stats["documents"], 0)
        self.assertEqual(stats["tokens"], 0)
        self.assertEqual(stats["type_token_ratio"], 0.0)

    def test_token_frequency_and_ttr(self):
        freq = token_frequency(["كتاب قلم", "كتاب"])
        self.assertEqual(freq, Counter({"كتاب": 2, "قلم": 1}))
        self.assertEqual(type_token_ratio([]), 0.0)
        self.assertAlmostEqual(type_token_ratio(["a", "b", "a"]), 2 / 3)

    def test_zipf_fit_shape(self):
        freq = Counter({f"w{i}": max(1, 1000 // i) for i in range(1, 101)})
        fit = zipf_fit(freq)
        self.assertLess(fit["slope"], -0.5)
        self.assertGreater(fit["r_squared"], 0.8)
        self.assertEqual(zipf_fit(Counter())["slope"], 0.0)

    def test_label_distribution(self):
        docs = [Document("1", "نص", label="msa"), Document("2", "نص آخر")]
        self.assertEqual(label_distribution(docs), {"msa": 1, "unknown": 1})


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.docs = (
            [Document(f"msa-{i}", f"نص فصيح رقم {i} هنا", label="msa")
             for i in range(20)]
            + [Document(f"egy-{i}", f"نص مصري رقم {i} هنا", label="egyptian")
               for i in range(10)]
        )

    def test_stratified_proportions(self):
        splits = stratified_split(self.docs, train=0.8, dev=0.1, test=0.1, seed=7)
        self.assertEqual(
            {k: len(v) for k, v in splits.items()},
            {"train": 24, "dev": 3, "test": 3},
        )
        for name, part in splits.items():
            labels = Counter(d.label for d in part)
            self.assertGreater(labels["msa"], labels["egyptian"], name)

    def test_split_is_partition_and_deterministic(self):
        a = stratified_split(self.docs, seed=3)
        b = stratified_split(self.docs, seed=3)
        self.assertEqual(
            {k: [d.id for d in v] for k, v in a.items()},
            {k: [d.id for d in v] for k, v in b.items()},
        )
        all_ids = [d.id for part in a.values() for d in part]
        self.assertEqual(sorted(all_ids), sorted(d.id for d in self.docs))

    def test_singleton_label_goes_to_train(self):
        docs = self.docs + [Document("solo", "نص وحيد هنا الآن", label="gulf")]
        splits = stratified_split(docs, seed=1)
        self.assertIn("solo", [d.id for d in splits["train"]])

    def test_bad_ratios_raise(self):
        with self.assertRaises(ValueError):
            stratified_split(self.docs, train=0.5, dev=0.5, test=0.5)

    def test_train_test_split(self):
        train, test = train_test_split_stratified(self.docs, test_size=0.2, seed=5)
        self.assertEqual((len(train), len(test)), (24, 6))
        with self.assertRaises(ValueError):
            train_test_split_stratified(self.docs, test_size=1.5)


if __name__ == "__main__":
    unittest.main()
