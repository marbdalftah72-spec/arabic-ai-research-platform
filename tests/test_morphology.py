"""Tests for arabic_ai.morphology (stdlib unittest; also pytest-compatible)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arabic_ai.morphology import (  # noqa: E402
    analyze_text,
    analyze_word,
    extract_entities,
    extract_root,
    is_arabic_word,
    light_stem,
    normalize_orthography,
    segment_clitics,
    segment_text,
    stem_text,
    strip_diacritics,
    tag_sentence,
    tag_word,
    tokenize_with_offsets,
)


class TestNormalizationAndTokenize(unittest.TestCase):
    def test_strip_diacritics(self):
        self.assertEqual(strip_diacritics("الْكِتَابُ"), "الكتاب")

    def test_normalize_alef_and_ya(self):
        self.assertEqual(normalize_orthography("إلى المدرسة"), "الي المدرسة")

    def test_normalize_teh_marbuta_optional(self):
        self.assertEqual(
            normalize_orthography("المدرسة", teh_marbuta=True), "المدرسه")

    def test_is_arabic_word(self):
        self.assertTrue(is_arabic_word("كتاب"))
        self.assertFalse(is_arabic_word("book"))
        self.assertFalse(is_arabic_word(""))

    def test_tokenize_offsets_reconstruct(self):
        text = "قال محمد: أنا ذاهب 123"
        toks = tokenize_with_offsets(text)
        for t in toks:
            self.assertEqual(text[t.start:t.end], t.text)
        kinds = {t.text: t.kind for t in toks}
        self.assertEqual(kinds["123"], "number")
        self.assertEqual(kinds[":"], "punct")
        self.assertEqual(kinds["محمد"], "arabic")


class TestSegmentation(unittest.TestCase):
    def test_article_and_conjunction(self):
        seg = segment_clitics("والكتاب")
        self.assertEqual(seg.prefixes, ["و", "ال"])
        self.assertEqual(seg.stem, "كتاب")
        self.assertEqual(seg.segmented, "و+ال+كتاب")

    def test_fused_preposition_article(self):
        seg = segment_clitics("بالقلم")
        self.assertEqual(seg.prefixes, ["ب", "ال"])
        self.assertEqual(seg.stem, "قلم")

    def test_lam_article_fused(self):
        seg = segment_clitics("للمدرسة")
        self.assertIn("ال", seg.prefixes)
        self.assertEqual(seg.stem, "مدرسة")

    def test_pronoun_suffix(self):
        seg = segment_clitics("كتابهم")
        self.assertEqual(seg.stem, "كتاب")
        self.assertEqual(seg.suffixes, ["هم"])

    def test_pronoun_suffix_ha(self):
        seg = segment_clitics("مدرستها")
        self.assertEqual(seg.suffixes, ["ها"])

    def test_guard_word_not_split(self):
        # كتاب: initial ك is radical, must not become ك+تاب
        seg = segment_clitics("كتاب")
        self.assertEqual(seg.prefixes, [])
        self.assertEqual(seg.stem, "كتاب")

    def test_guard_safar_not_split(self):
        seg = segment_clitics("سافر")
        self.assertEqual(seg.stem, "سافر")

    def test_short_word_unchanged(self):
        seg = segment_clitics("في")
        self.assertEqual(seg.stem, "في")
        self.assertEqual(seg.prefixes, [])

    def test_segment_text_skips_punct(self):
        segs = segment_text("والكتاب جديد.")
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].stem, "كتاب")


class TestLightStemmer(unittest.TestCase):
    def test_plural_at_stripped(self):
        self.assertEqual(light_stem("والكتابات"), "كتاب")

    def test_article_stripped(self):
        self.assertEqual(light_stem("الكتاب"), "كتاب")

    def test_verb_plural_ending(self):
        self.assertEqual(light_stem("يكتبون"), "يكتب")

    def test_feminine_long_word(self):
        self.assertEqual(light_stem("المدرسة"), "مدرس")

    def test_short_word_kept(self):
        self.assertEqual(light_stem("باب"), "باب")

    def test_stem_text(self):
        stems = stem_text("الطلاب يدرسون في الجامعة")
        self.assertIn("طلاب", stems)
        self.assertIn("يدرس", stems)


class TestRootExtraction(unittest.TestCase):
    def test_known_root_lexicon(self):
        r = extract_root("مكتبة")
        self.assertEqual(r.root, "كتب")
        self.assertGreaterEqual(r.confidence, 0.9)

    def test_root_after_segmentation(self):
        self.assertEqual(extract_root("المدرسة").root, "درس")

    def test_present_tense_verb(self):
        self.assertEqual(extract_root("يكتبون").root, "كتب")

    def test_istifal_pattern(self):
        r = extract_root("استخراج")
        self.assertEqual(r.root, "خرج")

    def test_mafoul_pattern_unseen_word(self):
        # منصور is not in the lexicon: مفعول pattern -> نصر
        r = extract_root("منصور")
        self.assertEqual(r.root, "نصر")
        self.assertEqual(r.pattern, "مفعول")

    def test_faail_pattern_unseen_word(self):
        r = extract_root("ناصر")
        self.assertEqual(r.root, "نصر")

    def test_three_letter_root(self):
        r = extract_root("نصر")
        self.assertEqual(r.root, "نصر")
        self.assertLess(r.confidence, 0.9)  # heuristic, honestly < lexicon

    def test_non_arabic_low_confidence(self):
        r = extract_root("book")
        self.assertEqual(r.confidence, 0.0)

    def test_root_letters(self):
        self.assertEqual(extract_root("كتاب").root_letters, ["ك", "ت", "ب"])

    def test_explanation_present(self):
        self.assertTrue(extract_root("استخدام").explanation)


class TestPOSTagger(unittest.TestCase):
    def test_pronoun(self):
        self.assertEqual(tag_word("أنا").tag, "PRON")
        self.assertEqual(tag_word("هم").tag, "PRON")

    def test_preposition(self):
        self.assertEqual(tag_word("في").tag, "PREP")
        self.assertEqual(tag_word("إلى").tag, "PREP")
        self.assertEqual(tag_word("من").tag, "PREP")

    def test_conjunction(self):
        self.assertEqual(tag_word("ثم").tag, "CONJ")
        self.assertEqual(tag_word("لكن").tag, "CONJ")

    def test_demonstrative(self):
        self.assertEqual(tag_word("هذا").tag, "DET")

    def test_common_verb(self):
        self.assertEqual(tag_word("قال").tag, "VERB")
        self.assertEqual(tag_word("يدرس").tag, "VERB")

    def test_present_tense_pattern_verb(self):
        self.assertEqual(tag_word("ينصرون").tag, "VERB")

    def test_common_adjective(self):
        self.assertEqual(tag_word("كبير").tag, "ADJ")
        self.assertEqual(tag_word("جديد").tag, "ADJ")

    def test_definite_adjective(self):
        self.assertEqual(tag_word("الجديدة").tag, "ADJ")
        self.assertEqual(tag_word("الكبيرة").tag, "ADJ")

    def test_definite_noun(self):
        self.assertEqual(tag_word("الكتاب").tag, "NOUN")
        self.assertEqual(tag_word("المدرسة").tag, "NOUN")

    def test_feminine_noun(self):
        self.assertEqual(tag_word("جامعة").tag, "NOUN")

    def test_number(self):
        self.assertEqual(tag_word("123").tag, "NUM")
        self.assertEqual(tag_word("خمسة").tag, "NUM")

    def test_punctuation(self):
        self.assertEqual(tag_word(".").tag, "PUNCT")

    def test_negation_particle(self):
        self.assertEqual(tag_word("لم").tag, "PART")

    def test_tag_sentence_sequence(self):
        tagged = tag_sentence("قال محمد في المدرسة")
        tags = [t.tag for t in tagged]
        self.assertEqual(tags[0], "VERB")
        self.assertIn("PREP", tags)
        self.assertEqual(tags[-1], "NOUN")

    def test_tag_carries_stem_and_root(self):
        t = tag_word("والكتابات")
        self.assertEqual(t.stem, "كتاب")
        self.assertEqual(t.root, "كتب")
        self.assertTrue(t.reason)


class TestNER(unittest.TestCase):
    def test_person_gazetteer(self):
        ents = extract_entities("سافر محمد إلى السوق")
        self.assertTrue(any(e.type == "PERSON" and e.text == "محمد"
                            for e in ents))

    def test_place_gazetteer(self):
        ents = extract_entities("يعيش في القاهرة منذ سنوات")
        self.assertTrue(any(e.type == "PLACE" and "القاهرة" in e.text
                            for e in ents))

    def test_org_gazetteer(self):
        ents = extract_entities("يدرس في جامعة القاهرة")
        self.assertTrue(any(e.type == "ORG" for e in ents))

    def test_person_cue(self):
        ents = extract_entities("قال الدكتور أحمد كلاما مهما")
        self.assertTrue(any(e.type == "PERSON" and e.text == "أحمد"
                            for e in ents))

    def test_place_cue(self):
        ents = extract_entities("ذهب إلى مدينة المنصورة أمس")
        self.assertTrue(any(e.type == "PLACE" for e in ents))

    def test_org_cue(self):
        ents = extract_entities("يعمل في شركة النور للتقنية")
        self.assertTrue(any(e.type == "ORG" for e in ents))

    def test_entity_offsets_match_text(self):
        text = "سافر محمد إلى مدينة الرياض"
        for e in extract_entities(text):
            self.assertEqual(text[e.start:e.end], e.text)
            self.assertGreater(e.confidence, 0.0)
            self.assertTrue(e.cue)

    def test_no_entities_in_plain_sentence(self):
        self.assertEqual(extract_entities("الكتاب جديد والمدرسة كبيرة"), [])

    def test_empty_text(self):
        self.assertEqual(extract_entities(""), [])

    def test_latin_capitalised_person(self):
        ents = extract_entities("قابلت Sara Adel أمس")
        self.assertTrue(any(e.type == "PERSON" and "Sara" in e.text
                            for e in ents))

    def test_no_overlapping_entities(self):
        ents = extract_entities("يدرس محمد في جامعة القاهرة")
        spans = sorted((e.start, e.end) for e in ents)
        for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
            self.assertLessEqual(e1, s2)


class TestCombinedAnalysis(unittest.TestCase):
    def test_analyze_word(self):
        info = analyze_word("والكتابات")
        self.assertEqual(info["light_stem"], "كتاب")
        self.assertEqual(info["root"]["root"], "كتب")
        self.assertEqual(info["segmentation"]["stem"], "كتابات")
        self.assertEqual(info["pos"]["tag"], "NOUN")

    def test_analyze_text_structure(self):
        info = analyze_text("قال الدكتور أحمد إن الطلاب يدرسون في جامعة القاهرة")
        self.assertTrue(info["tokens"])
        self.assertTrue(info["tagged"])
        self.assertTrue(info["entities"])
        self.assertIn("VERB", info["pos_counts"])
        self.assertIn("heuristic", info["note"])


if __name__ == "__main__":
    unittest.main()
