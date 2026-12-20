import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.finetune_data import (  # noqa: E402
    InstructionExample, NGramLM, TEMPLATES, arabic_ratio, build_dialect_example,
    build_from_records, build_qa_example, build_summarize_example,
    build_translate_example, dataset_card, dataset_stats, dedupe,
    decontaminate, export_alpaca, export_chatml, export_jsonl,
    export_sharegpt, filter_by_quality, jaccard, list_templates, load_jsonl,
    near_duplicate_pairs, ngram_overlap, normalize_text, render_template,
    repetition_ratio, run_pipeline, score_dataset, score_example, to_alpaca,
    to_chatml, to_sharegpt, tokenize, train_val_split, train_val_test_split,
)

GOOD = "عاصمة مصر هي القاهرة وهي أكبر مدنها من حيث عدد السكان وتقع على ضفاف نهر النيل"


def make(n=20):
    tasks = ["qa", "summarize", "translate", "dialect_convert"]
    return [InstructionExample(
        instruction=f"تعليمة رقم {i} عن موضوع مختلف تماما في مجال متنوع",
        output=f"إجابة مفصلة ومفيدة عن الموضوع رقم {i} تتضمن شرحا واضحا وأمثلة عملية كثيرة",
        task=tasks[i % 4], source="test") for i in range(n)]


class TestTemplatesAndBuilders(unittest.TestCase):
    def test_qa_template_contains_question(self):
        ex = build_qa_example("ما عاصمة مصر؟", GOOD, variant=0)
        self.assertIn("ما عاصمة مصر؟", ex.instruction)
        self.assertEqual(ex.task, "qa")

    def test_qa_with_context_uses_context_template(self):
        ex = build_qa_example("متى تأسست؟", "تأسست عام ألف وثمانمائة",
                              context="تأسست المدينة عام 1800 ميلادية")
        self.assertIn("1800", ex.instruction)

    def test_qa_seeded_variant_deterministic(self):
        a = build_qa_example("سؤال ما؟", GOOD, seed=7)
        b = build_qa_example("سؤال ما؟", GOOD, seed=7)
        self.assertEqual(a.instruction, b.instruction)

    def test_summarize_template(self):
        ex = build_summarize_example("نص طويل جدا هنا", "ملخص قصير", variant=0)
        self.assertIn("لخّص", ex.instruction)
        self.assertIn("نص طويل", ex.instruction)

    def test_summarize_sentence_count(self):
        ex = build_summarize_example("نص", "ملخص", sentences=2, variant=2)
        self.assertIn("2", ex.instruction)

    def test_translate_names_languages_in_arabic(self):
        ex = build_translate_example("Hello", "مرحبا بالعالم", variant=0)
        self.assertIn("الإنجليزية", ex.instruction)
        self.assertIn("العربية", ex.instruction)

    def test_translate_to_english_language_field(self):
        ex = build_translate_example("مرحبا", "Hello there friend",
                                     source_lang="ar", target_lang="en")
        self.assertEqual(ex.language, "en")

    def test_dialect_to_fusha(self):
        ex = build_dialect_example("عايز أروح", "أريد أن أذهب")
        self.assertIn("المصرية", ex.instruction)
        self.assertIn("الفصحى", ex.instruction)
        self.assertEqual(ex.metadata["source_dialect"], "egyptian")

    def test_dialect_from_fusha(self):
        ex = build_dialect_example("أريد أن أذهب", "عايز أروح",
                                   source_dialect="msa", target_dialect="egyptian")
        self.assertIn("المصرية", ex.instruction)

    def test_all_tasks_have_templates(self):
        for task in ("qa", "summarize", "translate", "dialect_convert"):
            self.assertGreaterEqual(len(TEMPLATES[task]), 3)

    def test_render_missing_field_raises(self):
        with self.assertRaises(KeyError):
            render_template("qa", {}, variant=0)

    def test_render_unknown_task_raises(self):
        with self.assertRaises(KeyError):
            render_template("nope", {})

    def test_list_templates(self):
        self.assertIn("qa", list_templates())
        self.assertTrue(list_templates("qa"))
        with self.assertRaises(KeyError):
            list_templates("nope")

    def test_build_from_records_dispatch(self):
        exs = build_from_records([
            {"task": "qa", "question": "س؟", "answer": GOOD},
            {"task": "summarize", "text": "نص", "summary": "ملخص النص هنا"},
            {"task": "translate", "text": "hi", "translation": "مرحبا بك هنا"},
            {"task": "dialect_convert", "text": "عايز", "converted": "أريد ذلك"},
            {"instruction": "افعل شيئا", "output": "تم فعل الشيء بنجاح"},
        ])
        self.assertEqual([e.task for e in exs],
                         ["qa", "summarize", "translate", "dialect_convert", "general"])

    def test_build_from_records_missing_field(self):
        with self.assertRaises(KeyError):
            build_from_records([{"task": "qa", "question": "س؟"}])

    def test_example_validation(self):
        with self.assertRaises(ValueError):
            InstructionExample(instruction="", output="x")
        with self.assertRaises(ValueError):
            InstructionExample(instruction="x", output="  ")

    def test_from_dict_aliases(self):
        ex = InstructionExample.from_dict(
            {"question": "س؟", "answer": "جواب", "context": "سياق"})
        self.assertEqual((ex.instruction, ex.output, ex.input), ("س؟", "جواب", "سياق"))

    def test_fingerprint_ignores_diacritics_and_hamza(self):
        a = InstructionExample(instruction="أجب", output="الإجابة هنا")
        b = InstructionExample(instruction="اجب", output="الاجابه هنا")
        self.assertEqual(a.fingerprint(), b.fingerprint())


class TestTextPrimitives(unittest.TestCase):
    def test_arabic_ratio(self):
        self.assertEqual(arabic_ratio("مرحبا بالعالم"), 1.0)
        self.assertEqual(arabic_ratio("hello"), 0.0)
        self.assertAlmostEqual(arabic_ratio("مرحبا hello"), 5 / 10)
        self.assertEqual(arabic_ratio("123 !؟"), 0.0)

    def test_normalize_text(self):
        self.assertEqual(normalize_text("  الإجابةُ   هنا  "), "الاجابه هنا")

    def test_tokenize(self):
        self.assertEqual(tokenize("مرحبا، بالعالم 123"),
                         ["مرحبا", "،", "بالعالم", "123"])

    def test_repetition_ratio(self):
        self.assertEqual(repetition_ratio("كلمة واحدة فقط هنا الآن"), 0.0)
        self.assertGreater(repetition_ratio("نفس الكلام نفس الكلام نفس الكلام"), 0.3)


class TestNGramLM(unittest.TestCase):
    def setUp(self):
        self.lm = NGramLM(n=2).train([
            "ذهب الطالب إلى المدرسة في الصباح",
            "ذهب المعلم إلى المدرسة في المساء",
            "قرأ الطالب الكتاب في المكتبة",
        ])

    def test_perplexity_lower_for_seen_text(self):
        seen = self.lm.perplexity("ذهب الطالب إلى المدرسة")
        unseen = self.lm.perplexity("سبح الحوت الأزرق تحت المحيط العميق")
        self.assertLess(seen, unseen)

    def test_perplexity_positive(self):
        self.assertGreater(self.lm.perplexity("أي نص هنا"), 1.0)

    def test_oov_rate(self):
        self.assertEqual(self.lm.oov_rate("ذهب الطالب"), 0.0)
        self.assertEqual(self.lm.oov_rate("كلمات غريبة تماما"), 1.0)

    def test_invalid_params(self):
        with self.assertRaises(ValueError):
            NGramLM(n=0)
        with self.assertRaises(ValueError):
            NGramLM(k=0)


class TestQuality(unittest.TestCase):
    def test_good_example_scores_higher_than_garbage(self):
        good = InstructionExample(instruction="سؤال؟", output=GOOD)
        bad = InstructionExample(instruction="سؤال؟",
                                 output="hello hello hello hello hello")
        self.assertGreater(score_example(good).total, score_example(bad).total)

    def test_flags_too_short_and_low_arabic(self):
        ex = InstructionExample(instruction="س؟", output="hi")
        flags = score_example(ex).flags
        self.assertIn("too_short", flags)
        self.assertIn("low_arabic_ratio", flags)

    def test_translation_to_english_not_penalised_for_arabic(self):
        ex = build_translate_example("مرحبا بالعالم", "Hello world, welcome everyone",
                                     source_lang="ar", target_lang="en")
        score = score_example(ex)
        self.assertNotIn("low_arabic_ratio", score.flags)
        self.assertEqual(score.arabic_score, 1.0)

    def test_repetition_flag(self):
        ex = InstructionExample(instruction="كرر",
                                output="نفس الكلام يتكرر " * 12)
        self.assertIn("high_repetition", score_example(ex).flags)

    def test_score_components_in_range(self):
        s = score_example(InstructionExample(instruction="س؟", output=GOOD))
        for v in (s.total, s.length_score, s.arabic_score,
                  s.repetition_score, s.fluency_score):
            self.assertTrue(0.0 <= v <= 1.0)
        self.assertIsNotNone(s.perplexity)

    def test_score_dataset_and_filter(self):
        exs = make(10) + [InstructionExample(instruction="x", output="hi")]
        scores = score_dataset(exs)
        self.assertEqual(len(scores), 11)
        kept, dropped = filter_by_quality(exs, min_score=0.5)
        self.assertEqual(len(kept) + len(dropped), 11)
        self.assertTrue(any(e.output == "hi" for e in dropped))


class TestDedupeDecontaminate(unittest.TestCase):
    def test_exact_dedupe(self):
        exs = make(5)
        kept, report = dedupe(exs + [exs[0], exs[1]])
        self.assertEqual(len(kept), 5)
        self.assertEqual(report["exact_removed"], 2)

    def test_near_dedupe(self):
        a = InstructionExample(
            instruction="اشرح نظرية النسبية العامة بأسلوب مبسط وواضح للطلاب",
            output="نظرية النسبية تصف الجاذبية كانحناء في نسيج الزمكان حول الكتل الكبيرة")
        b = InstructionExample(
            instruction="اشرح نظرية النسبية العامة بأسلوب مبسط وواضح للطلاب",
            output="نظرية النسبية تصف الجاذبية كانحناء في نسيج الزمكان حول الكتل الضخمة")
        kept, report = dedupe([a, b] + make(3), near_threshold=0.7)
        self.assertEqual(report["near_removed"], 1)
        self.assertEqual(len(kept), 4)

    def test_dedupe_no_near(self):
        exs = make(4)
        kept, report = dedupe(exs + [exs[0]], near_threshold=None)
        self.assertEqual((len(kept), report["near_removed"]), (4, 0))

    def test_near_duplicate_pairs_and_jaccard(self):
        self.assertEqual(jaccard({1, 2}, {1, 2}), 1.0)
        self.assertEqual(jaccard(set(), {1}), 0.0)
        exs = make(3)
        pairs = near_duplicate_pairs(exs + [exs[0]], threshold=0.9)
        self.assertTrue(any({i, j} == {0, 3} for i, j, _ in pairs))

    def test_decontaminate_removes_eval_overlap(self):
        eval_text = "السؤال السري في الامتحان يطلب شرح دورة الماء في الطبيعة بالتفصيل الكامل"
        dirty = InstructionExample(instruction=eval_text, output=GOOD)
        clean_ex = make(1)[0]
        clean, contaminated, report = decontaminate(
            [dirty, clean_ex], [eval_text], n=5)
        self.assertEqual(contaminated, [dirty])
        self.assertEqual(clean, [clean_ex])
        self.assertEqual(report["contaminated"], 1)

    def test_decontaminate_clean_dataset_untouched(self):
        exs = make(5)
        clean, contaminated, _ = decontaminate(exs, ["نص تقييم مختلف كليا عن كل شيء هنا"])
        self.assertEqual(len(clean), 5)
        self.assertEqual(contaminated, [])

    def test_ngram_overlap(self):
        self.assertEqual(ngram_overlap("a b c d", "a b c d", n=2), 1.0)
        self.assertEqual(ngram_overlap("a b c", "x y z", n=2), 0.0)


class TestExporters(unittest.TestCase):
    def setUp(self):
        self.exs = make(3)
        self.exs[0].input = "سياق إضافي"

    def test_alpaca_shape(self):
        rec = to_alpaca(self.exs[0])
        self.assertEqual(set(rec), {"instruction", "input", "output"})
        self.assertEqual(rec["input"], "سياق إضافي")

    def test_chatml_shape_and_text(self):
        rec = to_chatml(self.exs[0])
        self.assertEqual([m["role"] for m in rec["messages"]],
                         ["system", "user", "assistant"])
        text = to_chatml(self.exs[0], as_text=True)
        self.assertIn("<|im_start|>user", text)
        self.assertIn("<|im_end|>", text)

    def test_chatml_no_system(self):
        rec = to_chatml(self.exs[0], system=None)
        self.assertEqual(len(rec["messages"]), 2)

    def test_sharegpt_shape(self):
        rec = to_sharegpt(self.exs[0])
        self.assertEqual([c["from"] for c in rec["conversations"]],
                         ["system", "human", "gpt"])

    def test_export_jsonl_roundtrip_all_formats(self):
        for fmt in ("alpaca", "chatml", "sharegpt"):
            text = export_jsonl(self.exs, fmt)
            lines = [json.loads(line) for line in text.splitlines()]
            self.assertEqual(len(lines), 3)
            loaded = load_jsonl(text, fmt)
            self.assertEqual([e.output for e in loaded],
                             [e.output for e in self.exs])

    def test_export_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "data.jsonl"
            export_alpaca(self.exs, path)
            self.assertTrue(path.exists())
            self.assertEqual(len(load_jsonl(path, "alpaca")), 3)
            export_chatml(self.exs, Path(tmp) / "c.jsonl")
            export_sharegpt(self.exs, Path(tmp) / "s.jsonl")

    def test_export_unknown_format(self):
        with self.assertRaises(ValueError):
            export_jsonl(self.exs, "xml")

    def test_export_empty(self):
        self.assertEqual(export_alpaca([]), "")


class TestSplitsStatsCard(unittest.TestCase):
    def test_split_sizes_and_disjoint(self):
        exs = make(100)
        train, val = train_val_split(exs, val_ratio=0.2, seed=1)
        self.assertEqual((len(train), len(val)), (80, 20))
        self.assertFalse({id(e) for e in train} & {id(e) for e in val})

    def test_split_deterministic(self):
        exs = make(50)
        a = train_val_split(exs, seed=3)[1]
        b = train_val_split(exs, seed=3)[1]
        self.assertEqual([e.instruction for e in a], [e.instruction for e in b])

    def test_split_stratified_covers_tasks(self):
        _, val = train_val_split(make(100), val_ratio=0.2, seed=1)
        self.assertEqual({e.task for e in val},
                         {"qa", "summarize", "translate", "dialect_convert"})

    def test_split_zero_val(self):
        train, val = train_val_split(make(10), val_ratio=0.0)
        self.assertEqual((len(train), len(val)), (10, 0))

    def test_split_invalid_ratio(self):
        with self.assertRaises(ValueError):
            train_val_split(make(10), val_ratio=1.0)

    def test_three_way_split(self):
        train, val, test = train_val_test_split(make(100), val_ratio=0.1, test_ratio=0.1, seed=2)
        self.assertEqual(len(train) + len(val) + len(test), 100)
        self.assertGreater(len(test), 0)
        self.assertGreater(len(val), 0)

    def test_stats(self):
        stats = dataset_stats(make(20), with_quality=True)
        self.assertEqual(stats.count, 20)
        self.assertEqual(sum(stats.tasks.values()), 20)
        self.assertGreater(stats.output_words_mean, 0)
        self.assertIsNotNone(stats.quality_mean)

    def test_stats_empty(self):
        self.assertEqual(dataset_stats([]).count, 0)

    def test_dataset_card_contents(self):
        card = dataset_card(make(20), name="مجموعة اختبار",
                            splits={"train": 18, "val": 2},
                            extra_notes=["ملاحظة مهمة"])
        for needle in ("# مجموعة اختبار", "Examples: **20**", "| qa |",
                       "| train | 18 |", "ملاحظة مهمة", "## Example"):
            self.assertIn(needle, card)

    def test_run_pipeline(self):
        exs = make(40)
        result = run_pipeline(exs + [exs[0]], val_ratio=0.25, seed=5)
        self.assertEqual(result["train_count"] + result["val_count"],
                         result["dedupe"]["kept"])
        self.assertEqual(result["dedupe"]["exact_removed"], 1)


if __name__ == "__main__":
    unittest.main()
