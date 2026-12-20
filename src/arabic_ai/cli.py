#!/usr/bin/env python3
"""Arabic AI Research Platform — command line interface.

Pure Python standard library.  This module is deliberately self-contained:
sibling research modules (corpus, dialect, rag, evaluation, ocr, speech,
retrieval) are imported *gracefully* when present and probed through small
adapters; when they are absent — or when an adapter call fails or returns an
unexpected shape — every command falls back to the transparent demo engines
implemented here, driven by a small, clearly labelled demo corpus.

Honest scope
------------
This is a *research platform / workbench*, not a foundation model.  Nothing
here trains a large language model, and no metric printed by this CLI should
be read as a state-of-the-art claim: the bundled corpus, QA set, OCR pairs
and speech pairs are tiny demonstration datasets, and every result says so.
The value of the platform is the plumbing — corpus statistics, dialect
heuristics, retrieval (keyword / TF-IDF / BM25), extractive RAG with
citations and abstention, evaluation metrics, OCR post-correction, WER/CER
and benchmarking — into which real models and real datasets can be plugged.

Commands
--------
    corpus stats     statistics over the demo corpus or a user corpus file
    dialect          classify the dialect of a piece of Arabic text
    rag ask          retrieve passages and answer extractively, with cites
    eval run         evaluate retrieval/RAG systems on the demo QA set
    ocr correct      post-correct common Arabic OCR errors
    bench            time the demo engines
    modules          report which sibling modules were found
    serve            serve the static dashboard in ``web/`` locally

Every command accepts ``--json`` for machine-readable output.
"""

from __future__ import annotations

import argparse
import collections
import functools
import importlib
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

__all__ = [
    "DEMO_CORPUS",
    "DEMO_QA",
    "DEMO_OCR_PAIRS",
    "DEMO_SPEECH_PAIRS",
    "normalize_arabic",
    "tokenize",
    "corpus_stats",
    "detect_dialect",
    "retrieve",
    "rag_ask",
    "evaluate_system",
    "evaluate_all",
    "ocr_correct",
    "word_error_rate",
    "char_error_rate",
    "run_benchmarks",
    "module_status",
    "load_corpus",
    "build_parser",
    "main",
]

VERSION = "0.1.0"
DEMO_LABEL = "demo dataset (tiny, hand-written; not a benchmark corpus)"
DEMO_LABEL_AR = "مجموعة تجريبية صغيرة مكتوبة يدويًا، ليست مدونة قياس معتمدة"

# ---------------------------------------------------------------------------
# Demo corpus
# ---------------------------------------------------------------------------
# Each document: id, title, text (Arabic), dialect tag, domain, and English
# keywords so that English questions can still retrieve Arabic passages.
# The texts are original, hand-written demonstration sentences.

DEMO_CORPUS: list[dict[str, Any]] = [
    {
        "id": "doc-01",
        "title": "معالجة اللغة العربية",
        "text": "تُعدّ معالجة اللغة العربية الطبيعية مجالًا بحثيًا يدرس كيفية فهم الحاسوب "
        "للنصوص العربية وتحليلها. وتشمل مهام هذا المجال التحليل الصرفي والترجمة الآلية "
        "وتلخيص النصوص والتعرف على الكيانات المسماة. وتواجه العربية تحديات خاصة مثل "
        "الاشتقاق الغني وغياب التشكيل في معظم النصوص المكتوبة.",
        "dialect": "msa",
        "domain": "nlp",
        "keywords": "arabic natural language processing morphology translation summarization",
    },
    {
        "id": "doc-02",
        "title": "الاسترجاع المعزز بالتوليد",
        "text": "يجمع الاسترجاع المعزز بالتوليد بين محرك بحث يسترجع المقاطع ذات الصلة "
        "ونموذج لغوي يصوغ الإجابة اعتمادًا على تلك المقاطع. وتساعد الاستشهادات بالمصادر "
        "على التحقق من صحة الإجابة وتقليل الهلوسة. وعند غياب الأدلة الكافية ينبغي للنظام "
        "أن يمتنع عن الإجابة بدلًا من اختلاق معلومات غير موثقة.",
        "dialect": "msa",
        "domain": "rag",
        "keywords": "retrieval augmented generation rag citations hallucination abstention",
    },
    {
        "id": "doc-03",
        "title": "التعرف الضوئي على الحروف العربية",
        "text": "يحوّل التعرف الضوئي على الحروف صور المستندات إلى نص قابل للتحرير والبحث. "
        "وتتأثر دقة التعرف على العربية بتشابك الحروف وتعدد أشكال الحرف الواحد بحسب موقعه "
        "في الكلمة. وتساعد مرحلة التصحيح اللاحق في إصلاح الأخطاء الشائعة مثل الخلط بين "
        "التاء المربوطة والهاء أو بين الألف المقصورة والياء.",
        "dialect": "msa",
        "domain": "ocr",
        "keywords": "optical character recognition ocr arabic documents correction",
    },
    {
        "id": "doc-04",
        "title": "التعرف على الكلام العربي",
        "text": "يحوّل التعرف التلقائي على الكلام الإشارة الصوتية إلى نص مكتوب. ويُقاس أداء "
        "أنظمة التعرف بمعدل خطأ الكلمات الذي يقارن النص المنتج بالنص المرجعي. وتؤثر "
        "اللهجات المحلية والضوضاء الخلفية وتداخل المتحدثين في دقة التعرف على الكلام "
        "العربي تأثيرًا واضحًا.",
        "dialect": "msa",
        "domain": "speech",
        "keywords": "automatic speech recognition asr word error rate wer audio",
    },
    {
        "id": "doc-05",
        "title": "اللهجات العربية",
        "text": "تتنوع اللهجات العربية بين المصرية والشامية والخليجية والمغاربية والعراقية، "
        "وتختلف في المفردات والنطق وبعض التراكيب النحوية. ويساعد التعرف الآلي على اللهجة "
        "في تكييف أنظمة الترجمة والبحث الصوتي مع المستخدم. وتعتمد النماذج الحديثة على "
        "مدونات نصية موسومة باللهجة لكل منطقة.",
        "dialect": "msa",
        "domain": "dialect",
        "keywords": "arabic dialects egyptian levantine gulf maghrebi iraqi identification",
    },
    {
        "id": "doc-06",
        "title": "تقييم النماذج اللغوية",
        "text": "يعتمد تقييم النماذج اللغوية على مجموعات اختبار موثقة ومقاييس واضحة مثل "
        "الدقة ودرجة إف واحد والاستدعاء عند عدد محدد من النتائج. ويجب الإعلان عن حجم "
        "مجموعة الاختبار ومصدرها حتى لا تُفسَّر النتائج على أنها ادعاءات عامة. كما ينبغي "
        "فصل بيانات التدريب عن بيانات الاختبار فصلًا تامًا لمنع التسرب.",
        "dialect": "msa",
        "domain": "evaluation",
        "keywords": "evaluation metrics accuracy f1 recall test set leakage",
    },
    {
        "id": "doc-07",
        "title": "كلام مصري يومي",
        "text": "إزيك عامل إيه النهارده؟ أنا عايز أروح السوق دلوقتي علشان أشتري حاجات "
        "للبيت، وكده كمان هعدي على صاحبي. الجو حر أوي ومفيش هوا خالص، يلا بينا نتحرك "
        "قبل الزحمة ما تزيد.",
        "dialect": "egyptian",
        "domain": "daily",
        "keywords": "egyptian dialect daily speech cairo market",
    },
    {
        "id": "doc-08",
        "title": "كلام شامي يومي",
        "text": "شو أخبارك اليوم؟ بدي روح عالسوق هلق لأني لازم اشتري غراض للبيت. "
        "الطقس كتير حلو والجو منيح، هيك منقدر نمشي على مهلنا. ليش ما بتجي معي "
        "ومنرجع سوا قبل ما تعتم الدنيا؟",
        "dialect": "levantine",
        "domain": "daily",
        "keywords": "levantine dialect daily speech syria lebanon jordan palestine",
    },
    {
        "id": "doc-09",
        "title": "كلام خليجي يومي",
        "text": "شلونك عساك طيب؟ أبي أروح السوق الحين لأن عندي أغراض وايد لازم أشتريها. "
        "الجو زين اليوم وما فيه غبار، وهني قريب من البيت فما يحتاج سيارة. إذا خلصت "
        "بدري نمر على الأهل ونشرب قهوة عندهم.",
        "dialect": "gulf",
        "domain": "daily",
        "keywords": "gulf dialect daily speech saudi kuwait qatar emirates",
    },
    {
        "id": "doc-10",
        "title": "كلام مغاربي يومي",
        "text": "كيفاش راك اليوم؟ بغيت نمشي للسوق دابا حيث خاصني نشري بزاف ديال الحوايج "
        "للدار. الجو مزيان والشمس طالعة، واخا نمشيو على رجلينا بلا ما ناخدو الطوبيس. "
        "إلا سالينا بكري غادي نرجعو ونشربو أتاي مع العائلة.",
        "dialect": "maghrebi",
        "domain": "daily",
        "keywords": "maghrebi dialect moroccan algerian tunisian daily speech",
    },
    {
        "id": "doc-11",
        "title": "كلام عراقي يومي",
        "text": "شلونك شكو ماكو؟ هسه أريد أروح للسوك لأن عندي هواية شغلات لازم أشتريها "
        "للبيت. الجو اليوم زين وماكو تراب، فخلينا نطلع قبل ما تصير ازدحام بالشارع. "
        "إذا خلصنا من وكت نمر على الأهل ونشرب چاي عدهم.",
        "dialect": "iraqi",
        "domain": "daily",
        "keywords": "iraqi dialect baghdad daily speech",
    },
    {
        "id": "doc-12",
        "title": "مدونات نصية عربية",
        "text": "تُبنى المدونات النصية العربية بجمع نصوص من مصادر متنوعة ثم تنظيفها وإزالة "
        "التكرار وتوسيمها بالموضوع واللهجة وتاريخ النشر. وتفيد إحصاءات المدونة مثل عدد "
        "الكلمات والأنواع الفريدة وتوزيع الأطوال في فهم طبيعة البيانات قبل التدريب. "
        "ويجب احترام حقوق النشر وخصوصية المستخدمين عند جمع أي مدونة.",
        "dialect": "msa",
        "domain": "corpus",
        "keywords": "corpus building arabic text collection cleaning deduplication statistics",
    },
    {
        "id": "doc-13",
        "title": "التضمينات الدلالية",
        "text": "تمثل التضمينات الدلالية الكلمات والجمل في صورة متجهات عددية تلتقط التشابه "
        "في المعنى. وتتيح هذه المتجهات البحث الدلالي الذي يجد المقاطع ذات المعنى القريب "
        "حتى لو اختلفت الألفاظ. وتُقاس جودة التضمينات عادة بمهام التشابه والاسترجاع "
        "والتصنيف على مجموعات اختبار معلنة.",
        "dialect": "msa",
        "domain": "embeddings",
        "keywords": "embeddings semantic search vectors similarity retrieval",
    },
    {
        "id": "doc-14",
        "title": "التحليل الصرفي العربي",
        "text": "يدرس التحليل الصرفي بنية الكلمة العربية وجذرها ووزنها واللواصق المتصلة بها "
        "مثل السوابق واللواحق. ويساعد هذا التحليل في التطبيع النصي والبحث والترجمة لأن "
        "الكلمة الواحدة قد تظهر في صور كثيرة. وتعد إزالة التشكيل وتوحيد صور الألف من "
        "خطوات التطبيع الشائعة قبل الفهرسة.",
        "dialect": "msa",
        "domain": "morphology",
        "keywords": "morphological analysis arabic root pattern affixes normalization",
    },
    {
        "id": "doc-15",
        "title": "الترجمة الآلية العربية",
        "text": "تنقل الترجمة الآلية النص من لغة إلى أخرى مع الحفاظ على المعنى والأسلوب قدر "
        "الإمكان. وتواجه الترجمة من العربية تحديات مثل ترتيب الجملة والضمائر المستترة "
        "والفروق اللهجية. ويُقيَّم ناتج الترجمة بمقاييس آلية وبمراجعة بشرية من مترجمين "
        "متخصصين في المجال.",
        "dialect": "msa",
        "domain": "translation",
        "keywords": "machine translation arabic english evaluation human review",
    },
    {
        "id": "doc-16",
        "title": "أخلاقيات البيانات",
        "text": "تتطلب أبحاث الذكاء الاصطناعي احترام خصوصية الأفراد والحصول على الموافقة عند "
        "جمع البيانات الشخصية. وينبغي توثيق مصدر البيانات وترخيصها وحدود استخدامها في "
        "بطاقة بيانات واضحة. كما يجب فحص التحيز في البيانات والنتائج قبل نشر أي نظام "
        "يمس حياة الناس.",
        "dialect": "msa",
        "domain": "ethics",
        "keywords": "data ethics privacy consent bias documentation datasheet",
    },
    {
        "id": "doc-17",
        "title": "بحث المعلومات",
        "text": "يدرس بحث المعلومات كيفية العثور على المستندات ذات الصلة بسؤال المستخدم "
        "وترتيبها بحسب أهميتها. وتستخدم الأنظمة الكلاسيكية أوزانًا مثل تكرار المصطلح "
        "ومعكوس تكرار المستند أو صيغة بي إم خمسة وعشرين. ويُقاس الأداء بمقاييس مثل "
        "الدقة عند عدد من النتائج ومتوسط الرتبة المعكوسة.",
        "dialect": "msa",
        "domain": "retrieval",
        "keywords": "information retrieval ranking tfidf bm25 precision mrr",
    },
    {
        "id": "doc-18",
        "title": "تلخيص النصوص العربية",
        "text": "يهدف تلخيص النصوص إلى إنتاج نسخة أقصر تحافظ على الأفكار الرئيسية دون "
        "إضافة معلومات جديدة. وقد يكون التلخيص استخراجيًا يختار جملًا من النص الأصلي أو "
        "تجريديًا يعيد صياغة المعنى. ويحتاج تقييم الملخصات إلى مقارنة المحتوى والطلاقة "
        "والوفاء للمصدر.",
        "dialect": "msa",
        "domain": "summarization",
        "keywords": "text summarization extractive abstractive arabic evaluation",
    },
]

# Demo QA: question, gold document id, expected answer keywords.
# ``gold`` is None for deliberately unanswerable questions (abstention test).
DEMO_QA: list[dict[str, Any]] = [
    {"q": "ما الاسترجاع المعزز بالتوليد وكيف يقلل الهلوسة؟", "gold": "doc-02",
     "keywords": ["استرجاع", "مقاطع", "استشهادات", "هلوسة"]},
    {"q": "كيف تُقاس دقة أنظمة التعرف على الكلام؟", "gold": "doc-04",
     "keywords": ["معدل", "خطأ", "الكلمات", "مرجعي"]},
    {"q": "ما أخطاء التعرف الضوئي الشائعة في العربية؟", "gold": "doc-03",
     "keywords": ["تاء", "مربوطة", "هاء", "ألف", "مقصورة"]},
    {"q": "ما اللهجات العربية المذكورة؟", "gold": "doc-05",
     "keywords": ["مصرية", "شامية", "خليجية", "مغاربية", "عراقية"]},
    {"q": "لماذا يجب فصل بيانات التدريب عن الاختبار؟", "gold": "doc-06",
     "keywords": ["تسرب", "اختبار", "تدريب"]},
    {"q": "ما خطوات بناء مدونة نصية عربية؟", "gold": "doc-12",
     "keywords": ["جمع", "تنظيف", "تكرار", "توسيم"]},
    {"q": "كيف تفيد التضمينات الدلالية في البحث؟", "gold": "doc-13",
     "keywords": ["متجهات", "معنى", "بحث", "دلالي"]},
    {"q": "ما دور التحليل الصرفي في البحث العربي؟", "gold": "doc-14",
     "keywords": ["جذر", "لواصق", "تطبيع", "فهرسة"]},
    {"q": "ما تحديات الترجمة الآلية من العربية؟", "gold": "doc-15",
     "keywords": ["ترتيب", "ضمائر", "لهجية"]},
    {"q": "ما مقاييس تقييم بحث المعلومات؟", "gold": "doc-17",
     "keywords": ["دقة", "رتبة", "نتائج"]},
    {"q": "ما الفرق بين التلخيص الاستخراجي والتجريدي؟", "gold": "doc-18",
     "keywords": ["استخراجي", "جمل", "تجريدي", "صياغة"]},
    {"q": "ما واجبات أخلاقيات البيانات في البحث؟", "gold": "doc-16",
     "keywords": ["خصوصية", "موافقة", "تحيز", "توثيق"]},
    {"q": "ما مهام معالجة اللغة العربية الطبيعية؟", "gold": "doc-01",
     "keywords": ["صرفي", "ترجمة", "تلخيص", "كيانات"]},
    {"q": "What is retrieval augmented generation?", "gold": "doc-02",
     "keywords": ["استرجاع", "مقاطع"]},
    {"q": "ما سعر تذكرة الطيران إلى القاهرة غدًا؟", "gold": None, "keywords": []},
    {"q": "من فاز بمباراة كرة القدم أمس؟", "gold": None, "keywords": []},
]

# (corrupted, expected) pairs used by the OCR benchmark — synthetic demo data.
DEMO_OCR_PAIRS: list[tuple[str, str]] = [
    ("الذكاء الاصطناعى يعالج اللغه العربيه", "الذكاء الاصطناعي يعالج اللغة العربية"),
    ("المدرسه الكبيره في المدينه", "المدرسة الكبيرة في المدينة"),
    ("الكتابه الصحيحه مهمه للبحث", "الكتابة الصحيحة مهمة للبحث"),
    ("هذه الجامعه تدرس علوم الحاسوب", "هذه الجامعة تدرس علوم الحاسوب"),
    ("المعلومات متوفره في المكتبه", "المعلومات متوفرة في المكتبة"),
    ("قرأت القصه القصيره أمس", "قرأت القصة القصيرة أمس"),
    ("الترجمه الآليه تتطور بسرعه", "الترجمة الآلية تتطور بسرعة"),
    ("الصفحه الأولى من الكتاب", "الصفحة الأولى من الكتاب"),
]

# (reference, hypothesis) pairs for WER/CER demonstration — synthetic demo data.
DEMO_SPEECH_PAIRS: list[tuple[str, str]] = [
    ("ذهب الطالب إلى الجامعة في الصباح", "ذهب الطالب إلى الجامعة في الصباح"),
    ("أريد حجز تذكرة إلى القاهرة غدا", "أريد حجز تذكره إلى القاهرة غدا"),
    ("الطقس اليوم مشمس والجو لطيف", "الطقس اليوم مشمس والجو"),
    ("افتح الباب من فضلك بسرعة", "افتح الباب من فضلك بسرعة الآن"),
    ("سوف نبدأ الاجتماع بعد عشر دقائق", "سوف نبدأ الاجتماع بعد عشرين دقائق"),
    ("الكتاب الجديد على المكتب الكبير", "الكتاب الجديد على المكتب"),
]

# ---------------------------------------------------------------------------
# Arabic text utilities
# ---------------------------------------------------------------------------

_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ]")
_TATWEEL = "ـ"
_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ɏ؀-ۿ]+", re.UNICODE)
_ARABIC_RE = re.compile(r"[؀-ۿ]")

_ALEF_MAP = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا"})
# Note: ة/ه and ى/ي are *not* folded by default in normalize_arabic because
# the distinction carries meaning; folding is opt-in for search indexing.


def normalize_arabic(text: str, *, fold_teh: bool = False,
                     fold_yeh: bool = False) -> str:
    """Normalize Arabic text for search/comparison.

    Removes diacritics and tatweel, unifies alef forms, collapses
    whitespace.  Optionally folds ة→ه and ى→ي (lossy; useful for indexing).
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    text = unicodedata.normalize("NFC", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = text.translate(_ALEF_MAP)
    if fold_teh:
        text = text.replace("ة", "ه")
    if fold_yeh:
        text = text.replace("ى", "ي")
    return re.sub(r"\s+", " ", text).strip()


@functools.lru_cache(maxsize=4096)
def _tokenize_cached(text: str) -> tuple[str, ...]:
    normalized = normalize_arabic(text, fold_teh=True, fold_yeh=True).lower()
    return tuple(_TOKEN_RE.findall(normalized))


def tokenize(text: str) -> list[str]:
    """Tokenize into normalized word tokens (Arabic + Latin + digits)."""
    return list(_tokenize_cached(text))


def arabic_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Arabic (0..1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ARABIC_RE.match(c)) / len(letters)


def split_sentences(text: str) -> list[str]:
    """Split Arabic/English text into sentences on . ؟ ! …"""
    parts = re.split(r"(?<=[.؟!…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Graceful sibling-module adapters
# ---------------------------------------------------------------------------
# Other builders own modules such as arabic_ai.corpus / .dialect / .rag /
# .evaluation / .ocr / .speech / .retrieval.  We probe a small set of
# plausible names; anything unexpected is ignored and the demo engine is
# used, with the reason recorded for the ``modules`` command.

_SIBLING_CANDIDATES: dict[str, tuple[str, ...]] = {
    "corpus": ("arabic_ai.corpus", "arabic_ai.corpora", "arabic_ai.dataset"),
    "dialect": ("arabic_ai.dialect", "arabic_ai.dialects"),
    "rag": ("arabic_ai.rag", "arabic_ai.qa", "arabic_ai.retrieval_qa"),
    "retrieval": ("arabic_ai.retrieval", "arabic_ai.search", "arabic_ai.index"),
    "evaluation": ("arabic_ai.evaluation", "arabic_ai.eval_harness", "arabic_ai.metrics"),
    "ocr": ("arabic_ai.ocr", "arabic_ai.ocr_correct"),
    "speech": ("arabic_ai.speech_eval", "arabic_ai.speech", "arabic_ai.asr"),
}


@functools.lru_cache(maxsize=None)
def _import_sibling(area: str) -> tuple[Optional[Any], Optional[str], Optional[str]]:
    """Return (module, module_name, error) for the first importable candidate."""
    last_error: Optional[str] = None
    for name in _SIBLING_CANDIDATES.get(area, ()):  # pragma: no branch
        try:
            return importlib.import_module(name), name, None
        except Exception as exc:  # missing module or broken import: fall back
            last_error = f"{type(exc).__name__}: {exc}"
    return None, None, last_error


def module_status() -> dict[str, Any]:
    """Report sibling module availability; never raises."""
    areas: dict[str, Any] = {}
    for area in _SIBLING_CANDIDATES:
        module, name, error = _import_sibling(area)
        areas[area] = {
            "available": module is not None,
            "module": name,
            "error": None if module is not None else error,
            "engine": "sibling module" if module is not None else "built-in demo engine",
        }
    return {
        "platform": "arabic-ai-research",
        "version": VERSION,
        "areas": areas,
        "note": "Missing modules are normal: every command has a demo fallback.",
        "dataset": DEMO_LABEL,
    }


def _call_adapter(area: str, fn_names: Sequence[str],
                  args: tuple[Any, ...]) -> Optional[Any]:
    """Call the first matching sibling function; return None on any failure.

    A sibling result is only trusted when it is a dict (the shape every
    command here emits); anything else triggers the demo fallback so a
    half-finished sibling module can never break the CLI.
    """
    module, _name, _err = _import_sibling(area)
    if module is None:
        return None
    for fn_name in fn_names:
        fn = getattr(module, fn_name, None)
        if not callable(fn):
            continue
        try:
            result = fn(*args)
        except Exception:
            return None
        if isinstance(result, dict) and result:
            result.setdefault("engine", f"sibling:{area}.{fn_name}")
            return result
        return None
    return None


# ---------------------------------------------------------------------------
# Corpus loading + statistics
# ---------------------------------------------------------------------------

def load_corpus(path: Optional[str]) -> list[dict[str, Any]]:
    """Load a user corpus (.jsonl / .json / .txt) or return the demo corpus.

    JSONL/JSON records may carry text/title/dialect/domain/id fields; plain
    text files are split into documents by blank lines.
    """
    if not path:
        return [dict(d) for d in DEMO_CORPUS]
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"corpus file not found: {path}")
    raw = p.read_text(encoding="utf-8")
    docs: list[dict[str, Any]] = []
    if p.suffix == ".jsonl":
        for i, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            docs.append(_coerce_doc(rec, i))
    elif p.suffix == ".json":
        data = json.loads(raw)
        records = data if isinstance(data, list) else data.get("documents", [])
        docs = [_coerce_doc(rec, i) for i, rec in enumerate(records, 1)]
    else:
        chunks = [c.strip() for c in re.split(r"\n\s*\n", raw) if c.strip()]
        docs = [{"id": f"user-{i:03d}", "title": c.splitlines()[0][:60],
                 "text": c, "dialect": "unknown", "domain": "user",
                 "keywords": ""} for i, c in enumerate(chunks, 1)]
    if not docs:
        raise ValueError(f"no documents found in corpus file: {path}")
    return docs


def _coerce_doc(rec: Any, index: int) -> dict[str, Any]:
    if isinstance(rec, str):
        rec = {"text": rec}
    if not isinstance(rec, dict) or not str(rec.get("text", "")).strip():
        raise ValueError(f"corpus record {index} has no 'text' field")
    return {
        "id": str(rec.get("id") or f"user-{index:03d}"),
        "title": str(rec.get("title") or f"document {index}"),
        "text": str(rec["text"]),
        "dialect": str(rec.get("dialect") or "unknown"),
        "domain": str(rec.get("domain") or "user"),
        "keywords": str(rec.get("keywords") or ""),
    }


def corpus_stats(docs: Optional[Sequence[dict[str, Any]]] = None) -> dict[str, Any]:
    """Compute corpus statistics (documents, tokens, types, distributions)."""
    if docs is None:
        adapted = _call_adapter("corpus", ("corpus_stats", "stats", "summarize"), ())
        if adapted is not None:
            return adapted
        docs = DEMO_CORPUS
    per_doc_tokens = [tokenize(d["text"]) for d in docs]
    all_tokens = [t for toks in per_doc_tokens for t in toks]
    counter = collections.Counter(all_tokens)
    lengths = [len(t) for t in per_doc_tokens]
    chars = sum(len(d["text"]) for d in docs)
    diacritics = sum(len(_DIACRITICS.findall(d["text"])) for d in docs)
    return {
        "engine": "built-in demo engine",
        "dataset": DEMO_LABEL if docs is DEMO_CORPUS else "user-supplied corpus",
        "documents": len(docs),
        "tokens": len(all_tokens),
        "types": len(counter),
        "type_token_ratio": round(len(counter) / len(all_tokens), 4) if all_tokens else 0.0,
        "characters": chars,
        "avg_tokens_per_document": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
        "min_tokens": min(lengths) if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "diacritic_ratio": round(diacritics / chars, 4) if chars else 0.0,
        "arabic_ratio": round(
            sum(arabic_ratio(d["text"]) for d in docs) / len(docs), 4) if docs else 0.0,
        "dialects": dict(collections.Counter(d.get("dialect", "unknown") for d in docs)),
        "domains": dict(collections.Counter(d.get("domain", "user") for d in docs)),
        "top_terms": [{"term": t, "count": c} for t, c in counter.most_common(15)],
        "hapax_legomena": sum(1 for c in counter.values() if c == 1),
    }


def _dialect_adapter(text: str) -> Optional[dict[str, Any]]:
    """Use arabic_ai.dialect.identify_dialect when present (NB classifier)."""
    module, _n, _e = _import_sibling("dialect")
    fn = getattr(module, "identify_dialect", None) if module else None
    if not callable(fn):
        return _call_adapter("dialect", ("detect_dialect", "classify"), (text,))
    try:
        pred = fn(text)
        data = pred.as_dict() if hasattr(pred, "as_dict") else dict(pred)
    except Exception:
        return None
    label = str(data.get("dialect", "unknown"))
    top_k = [(str(d), float(p)) for d, p in data.get("top_k", [])]
    return {
        "engine": "sibling:arabic_ai.dialect.identify_dialect",
        "dataset": "bundled dialect examples (demo-scale training data)",
        "text": text,
        "dialect": label,
        "dialect_ar": data.get("dialect_ar") or DIALECT_LABELS.get(
            label, DIALECT_LABELS["unknown"])["ar"],
        "dialect_en": DIALECT_LABELS.get(label, DIALECT_LABELS["unknown"])["en"],
        "confidence": round(float(data.get("confidence", 0.0)), 4),
        "scores": {d: round(p, 4) for d, p in top_k},
        "evidence": {},
        "tokens": len(tokenize(text)),
        "arabic_ratio": round(arabic_ratio(text), 4),
        "note": "Naive-Bayes sibling classifier trained on bundled demo "
                "examples; confidence is not a calibrated probability.",
    }


def _ocr_adapter(text: str) -> Optional[dict[str, Any]]:
    """Use arabic_ai.ocr_correct.correct_with_report when present."""
    module, _n, _e = _import_sibling("ocr")
    fn = getattr(module, "correct_with_report", None) if module else None
    if not callable(fn):
        return None
    try:
        corrected, report = fn(text)
    except Exception:
        return None
    corrections = []
    for item in report:
        original = getattr(item, "original", None)
        fixed = getattr(item, "corrected", None)
        if original and fixed and original != fixed:
            corrections.append({
                "original": original, "replacement": fixed,
                "reason": "sibling lexicon+bigram corrector",
                "confidence": round(1.0 / (1.0 + float(
                    getattr(item, "cost", 0.0) or 0.0)), 4)})
    return {
        "engine": "sibling:arabic_ai.ocr_correct.correct_with_report",
        "dataset": DEMO_LABEL,
        "input": text,
        "corrected": str(corrected),
        "changed": str(corrected) != text.strip(),
        "corrections": corrections,
        "note": "Sibling corrector with its bundled demo lexicon.",
    }


def _rag_adapter(question: str, top_k: int) -> Optional[dict[str, Any]]:
    """Use arabic_ai.rag.load_bundled_engine().ask when present."""
    module, _n, _e = _import_sibling("rag")
    loader = getattr(module, "load_bundled_engine", None) if module else None
    if not callable(loader):
        return None
    try:
        answer = loader().ask(question, top_k=top_k)
        data = answer.to_dict() if hasattr(answer, "to_dict") else dict(answer)
    except Exception:
        return None
    citations = [{"id": c.get("doc_id", ""), "title": c.get("title", ""),
                  "score": c.get("score", 0.0)}
                 for c in data.get("citations", [])]
    passages = [{"rank": i + 1, "id": r.get("doc_id", ""),
                 "title": "", "dialect": "unknown", "domain": "rag",
                 "score": r.get("score", 0.0), "snippet": "",
                 "text": ""}
                for i, r in enumerate(data.get("retrieved", []))]
    for passage, cite in zip(passages, data.get("citations", [])):
        passage["title"] = cite.get("title", "")
        passage["snippet"] = cite.get("snippet", "")
    return {
        "engine": "sibling:arabic_ai.rag.RAGEngine (bundled demo docs)",
        "dataset": "bundled RAG demo documents",
        "question": question,
        "answer": data.get("text", ""),
        "abstained": bool(data.get("abstained", False)),
        "system": "tfidf",
        "confidence": data.get("confidence"),
        "citations": citations,
        "passages": passages,
    }


# ---------------------------------------------------------------------------
# Dialect identification (transparent lexicon heuristic)
# ---------------------------------------------------------------------------

DIALECT_LABELS: dict[str, dict[str, str]] = {
    "msa": {"ar": "الفصحى الحديثة", "en": "Modern Standard Arabic"},
    "egyptian": {"ar": "المصرية", "en": "Egyptian"},
    "levantine": {"ar": "الشامية", "en": "Levantine"},
    "gulf": {"ar": "الخليجية", "en": "Gulf"},
    "maghrebi": {"ar": "المغاربية", "en": "Maghrebi"},
    "iraqi": {"ar": "العراقية", "en": "Iraqi"},
    "unknown": {"ar": "غير محددة", "en": "Unknown"},
}

# Marker lexicons: distinctive everyday words per dialect.  Weights reflect
# how distinctive a marker is (shared words get a lower weight in each list).
_DIALECT_MARKERS: dict[str, dict[str, float]] = {
    "egyptian": {
        "عايز": 2.0, "عاوز": 2.0, "كده": 2.0, "اوي": 1.5, "علشان": 1.5,
        "ازيك": 2.0, "دلوقتي": 2.0, "مفيش": 2.0, "بتاع": 1.5, "يلا": 1.0,
        "النهارده": 2.0, "ايه": 1.5, "كمان": 0.5, "هروح": 1.5, "عشان": 1.0,
        "خالص": 1.0, "امبارح": 1.5, "بكره": 0.5, "قوي": 0.5,
    },
    "levantine": {
        "شو": 2.0, "بدي": 2.0, "هلق": 2.0, "كتير": 1.5, "منيح": 2.0,
        "هيك": 2.0, "ليش": 1.5, "وين": 1.0, "عالسوق": 1.5, "غراض": 1.5,
        "سوا": 1.0, "هلا": 1.0, "يعني": 0.5, "لسا": 1.5, "مشان": 1.5,
        "رح": 1.0, "عم": 1.0, "ابدا": 0.5,
    },
    "gulf": {
        "شلونك": 1.5, "وايد": 2.0, "الحين": 2.0, "ابي": 1.5, "زين": 1.0,
        "هني": 1.5, "عساك": 2.0, "طيب": 0.5, "چذي": 2.0, "جذي": 2.0,
        "شلون": 1.5, "يبغى": 1.5, "عشان": 0.5, "مره": 0.5, "خوش": 1.5,
    },
    "maghrebi": {
        "بزاف": 2.0, "دابا": 2.0, "كيفاش": 2.0, "مزيان": 2.0, "بغيت": 2.0,
        "واخا": 2.0, "خاصني": 2.0, "حوايج": 2.0, "الطوبيس": 2.0, "اتاي": 2.0,
        "شنو": 1.0, "غادي": 1.5, "ديال": 2.0, "سالينا": 1.5, "راك": 1.5,
        "باش": 1.0, "ماشي": 1.5, "علاش": 2.0,
    },
    "iraqi": {
        "هسه": 2.0, "شكو": 2.0, "ماكو": 2.0, "هواية": 2.0, "چاي": 2.0,
        "شلونك": 1.5, "السوك": 2.0, "عدهم": 1.5, "وكت": 1.5, "چا": 2.0,
        "اريد": 0.5, "هسا": 2.0, "خوش": 1.0, "كلش": 2.0, "زين": 0.5,
    },
    "msa": {
        "ان": 0.5, "لقد": 1.5, "سوف": 1.5, "الذي": 1.5, "التي": 1.5,
        "يتم": 1.0, "خلال": 1.0, "وفقا": 1.5, "لذا": 1.0, "حيث": 0.5,
        "بينما": 1.0, "لذلك": 1.0, "ينبغي": 1.5, "تعد": 1.0, "يشمل": 1.0,
        "وفق": 1.0, "لدى": 1.0, "ازاء": 1.5,
    },
}


def detect_dialect(text: str, *, use_adapter: bool = True) -> dict[str, Any]:
    """Classify Arabic text into a dialect with a transparent lexicon score.

    Returns the winning label, a confidence (share of total marker weight),
    per-dialect scores and the markers that fired — so a researcher can see
    *why* the heuristic decided what it decided.  With no markers at all the
    label is ``unknown`` rather than a forced guess.
    """
    if use_adapter:
        adapted = _dialect_adapter(text)
        if adapted is not None:
            return adapted
    tokens = tokenize(text)
    scores: dict[str, float] = {d: 0.0 for d in _DIALECT_MARKERS}
    evidence: dict[str, list[str]] = {d: [] for d in _DIALECT_MARKERS}
    for token in tokens:
        for dialect, markers in _DIALECT_MARKERS.items():
            weight = markers.get(token)
            if weight:
                scores[dialect] += weight
                if token not in evidence[dialect]:
                    evidence[dialect].append(token)
    total = sum(scores.values())
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    if total == 0 or ranked[0][1] == 0:
        label, confidence = "unknown", 0.0
    else:
        label = ranked[0][0]
        confidence = round(ranked[0][1] / total, 4)
    return {
        "engine": "built-in demo engine (lexicon heuristic)",
        "dataset": DEMO_LABEL,
        "text": text,
        "dialect": label,
        "dialect_ar": DIALECT_LABELS[label]["ar"],
        "dialect_en": DIALECT_LABELS[label]["en"],
        "confidence": confidence,
        "scores": {d: round(s, 2) for d, s in ranked},
        "evidence": {d: ev for d, ev in evidence.items() if ev},
        "tokens": len(tokens),
        "arabic_ratio": round(arabic_ratio(text), 4),
        "note": "Heuristic marker lexicon; not a trained dialect classifier.",
    }


# ---------------------------------------------------------------------------
# Retrieval: keyword overlap, TF-IDF cosine, BM25
# ---------------------------------------------------------------------------

STOPWORDS = {
    # Arabic function words (normalized forms)
    "في", "من", "الي", "على", "ان", "ما", "لا", "هو", "هي", "كان", "مع",
    "عن", "بعد", "قبل", "عند", "لدى", "بين", "غير", "كل", "اي", "ذو",
    "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "لم", "لن", "قد", "لقد",
    "او", "ام", "ثم", "بل", "لكن", "حتى", "اذا", "لو", "كي", "حيث",
    # English function words
    "the", "a", "an", "of", "to", "in", "is", "are", "what", "how",
    "why", "when", "where", "who", "and", "or", "for", "on", "with",
}

SYSTEMS = ("keyword", "tfidf", "bm25")


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def _doc_tokens(doc: dict[str, Any]) -> list[str]:
    return _content_tokens(
        f"{doc.get('title', '')} {doc['text']} {doc.get('keywords', '')}")


def retrieve(query: str, docs: Optional[Sequence[dict[str, Any]]] = None,
             *, top_k: int = 3, system: str = "tfidf") -> list[dict[str, Any]]:
    """Rank documents for *query* with keyword / TF-IDF / BM25 scoring."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown retrieval system {system!r}; choose from {SYSTEMS}")
    docs = list(docs) if docs is not None else list(DEMO_CORPUS)
    q_tokens = _content_tokens(query)
    if not q_tokens or not docs:
        return []
    doc_tokens = [_doc_tokens(d) for d in docs]
    n = len(docs)
    df = collections.Counter()
    for toks in doc_tokens:
        df.update(set(toks))
    avg_len = (sum(len(t) for t in doc_tokens) / n) if n else 0.0

    def idf(term: str) -> float:
        return math.log(1.0 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))

    scored: list[tuple[float, int]] = []
    q_counts = collections.Counter(q_tokens)
    for idx, toks in enumerate(doc_tokens):
        counts = collections.Counter(toks)
        if system == "keyword":
            score = sum(1.0 for t in q_counts if counts.get(t))
            score = score / max(len(q_counts), 1)
        elif system == "tfidf":
            def w_idf(term: str) -> float:
                return math.log(1.0 + n / (1.0 + df.get(term, 0)))

            dot = sum(
                q_counts[t] * w_idf(t) ** 2 * (1.0 + math.log(counts[t]))
                for t in q_counts if counts.get(t))
            q_norm = sum((c * w_idf(t)) ** 2 for t, c in q_counts.items())
            d_norm = sum(((1.0 + math.log(c)) * w_idf(t)) ** 2
                         for t, c in counts.items())
            score = dot / (math.sqrt(q_norm) * math.sqrt(d_norm)) \
                if q_norm and d_norm else 0.0
        else:  # bm25
            k1, b = 1.5, 0.75
            score = 0.0
            for term in q_counts:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                denom = tf + k1 * (1.0 - b + b * (len(toks) / avg_len if avg_len else 1.0))
                score += idf(term) * (tf * (k1 + 1.0)) / denom
            score = score / (1.0 + score)  # squash to 0..1 for comparability
        if score > 0:
            scored.append((score, idx))
    scored.sort(key=lambda si: (-si[0], si[1]))
    results = []
    for rank, (score, idx) in enumerate(scored[:top_k], 1):
        doc = docs[idx]
        results.append({
            "rank": rank,
            "id": doc["id"],
            "title": doc.get("title", ""),
            "dialect": doc.get("dialect", "unknown"),
            "domain": doc.get("domain", "user"),
            "score": round(score, 4),
            "snippet": _best_sentence(query, doc["text"]),
            "text": doc["text"],
        })
    return results


def _best_sentence(query: str, text: str) -> str:
    """Sentence of *text* with the largest content-token overlap with query."""
    q = set(_content_tokens(query))
    sentences = split_sentences(text) or [text]
    best = max(sentences, key=lambda s: len(q & set(_content_tokens(s))))
    return best


# ---------------------------------------------------------------------------
# Extractive RAG with citations + abstention
# ---------------------------------------------------------------------------

ABSTAIN_THRESHOLD = 0.08


def rag_ask(question: str, docs: Optional[Sequence[dict[str, Any]]] = None,
            *, top_k: int = 3, system: str = "tfidf",
            threshold: float = ABSTAIN_THRESHOLD) -> dict[str, Any]:
    """Answer *question* extractively from retrieved passages.

    The answer is composed of the best-matching sentences of the top
    passages, each followed by a ``[doc-id]`` citation.  When retrieval
    evidence is too weak the system abstains instead of inventing an answer.
    """
    if docs is None and system == "tfidf":
        adapted = _rag_adapter(question, top_k)
        if adapted is not None:
            return adapted
    hits = retrieve(question, docs, top_k=top_k, system=system)
    is_arabic = arabic_ratio(question) >= 0.3
    strong = [h for h in hits if h["score"] >= threshold]
    if not strong:
        answer = ("لا توجد أدلة كافية في المدونة التجريبية للإجابة عن هذا السؤال، "
                  "لذلك يمتنع النظام عن الإجابة بدلًا من اختلاق معلومات."
                  if is_arabic else
                  "The demo corpus does not contain enough evidence to answer "
                  "this question, so the system abstains rather than inventing "
                  "an answer.")
        return {
            "engine": "built-in demo engine (extractive RAG)",
            "dataset": DEMO_LABEL,
            "question": question,
            "answer": answer,
            "abstained": True,
            "system": system,
            "citations": [],
            "passages": hits,
        }
    sentences: list[str] = []
    citations: list[dict[str, Any]] = []
    for hit in strong[:2]:
        sentence = hit["snippet"].rstrip(".。")
        sentences.append(f"{sentence} [{hit['id']}].")
        citations.append({"id": hit["id"], "title": hit["title"],
                          "score": hit["score"]})
    prefix = "بناءً على المدونة التجريبية: " if is_arabic else \
        "Based on the demo corpus: "
    return {
        "engine": "built-in demo engine (extractive RAG)",
        "dataset": DEMO_LABEL,
        "question": question,
        "answer": prefix + " ".join(sentences),
        "abstained": False,
        "system": system,
        "citations": citations,
        "passages": hits,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _keyword_f1(answer: str, keywords: Sequence[str]) -> float:
    """F1 between answer content tokens and expected answer keywords."""
    if not keywords:
        return 0.0
    ans = set(_content_tokens(answer))
    gold = {normalize_arabic(k, fold_teh=True, fold_yeh=True).lower()
            for k in keywords}
    # allow substring matches for Arabic clitics (e.g. والاستشهادات ~ استشهادات)
    matched = {g for g in gold if any(g in a or a in g for a in ans if len(a) > 2)}
    if not matched or not ans:
        return 0.0
    precision = len(matched) / max(len(ans), 1)
    recall = len(matched) / len(gold)
    # precision over all answer tokens is harsh for extractive answers;
    # report the harmonic mean but cap precision's denominator influence.
    precision = min(1.0, len(matched) / max(min(len(ans), 12), 1))
    return 2 * precision * recall / (precision + recall)


def evaluate_system(system: str = "tfidf",
                    qa: Optional[Sequence[dict[str, Any]]] = None,
                    docs: Optional[Sequence[dict[str, Any]]] = None
                    ) -> dict[str, Any]:
    """Evaluate one retrieval/RAG system on the demo QA set.

    Metrics: Recall@1, Recall@3, MRR (answerable questions), mean keyword
    F1 of extractive answers, and abstention accuracy (unanswerable ones).
    """
    qa = list(qa) if qa is not None else list(DEMO_QA)
    answerable = [item for item in qa if item.get("gold")]
    unanswerable = [item for item in qa if not item.get("gold")]
    r1 = r3 = mrr = f1_sum = 0.0
    details: list[dict[str, Any]] = []
    for item in answerable:
        hits = retrieve(item["q"], docs, top_k=3, system=system)
        ids = [h["id"] for h in hits]
        rank = ids.index(item["gold"]) + 1 if item["gold"] in ids else 0
        r1 += 1.0 if rank == 1 else 0.0
        r3 += 1.0 if rank else 0.0
        mrr += (1.0 / rank) if rank else 0.0
        result = rag_ask(item["q"], docs if docs is not None else DEMO_CORPUS,
                         top_k=3, system=system)
        f1 = _keyword_f1(result["answer"], item.get("keywords", []))
        f1_sum += f1
        details.append({"question": item["q"], "gold": item["gold"],
                        "retrieved": ids, "rank": rank,
                        "keyword_f1": round(f1, 4),
                        "abstained": result["abstained"]})
    abstain_correct = 0
    for item in unanswerable:
        result = rag_ask(item["q"], docs if docs is not None else DEMO_CORPUS,
                         top_k=3, system=system)
        abstain_correct += 1 if result["abstained"] else 0
        details.append({"question": item["q"], "gold": None,
                        "retrieved": [h["id"] for h in result["passages"]],
                        "rank": 0, "keyword_f1": 0.0,
                        "abstained": result["abstained"]})
    na = max(len(answerable), 1)
    return {
        "system": system,
        "dataset": DEMO_LABEL,
        "questions": len(qa),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "recall_at_1": round(r1 / na, 4),
        "recall_at_3": round(r3 / na, 4),
        "mrr": round(mrr / na, 4),
        "keyword_f1": round(f1_sum / na, 4),
        "abstention_accuracy": round(
            abstain_correct / len(unanswerable), 4) if unanswerable else None,
        "details": details,
    }


def evaluate_all(qa: Optional[Sequence[dict[str, Any]]] = None,
                 docs: Optional[Sequence[dict[str, Any]]] = None
                 ) -> dict[str, Any]:
    """Leaderboard over all built-in systems, measured on the demo QA set."""
    adapted = _call_adapter("evaluation", ("evaluate_all", "leaderboard"), ())
    if adapted is not None and "leaderboard" in adapted:
        return adapted
    rows = [evaluate_system(system, qa, docs) for system in SYSTEMS]
    leaderboard = sorted(
        ({k: row[k] for k in ("system", "recall_at_1", "recall_at_3", "mrr",
                              "keyword_f1", "abstention_accuracy")}
         for row in rows),
        key=lambda r: (-(r["mrr"] or 0), -(r["keyword_f1"] or 0)))
    return {
        "engine": "built-in demo engine",
        "dataset": DEMO_LABEL,
        "note": "Measured live on the tiny demo QA set; not comparable to "
                "published Arabic NLP benchmarks.",
        "leaderboard": leaderboard,
        "systems": rows,
    }


# ---------------------------------------------------------------------------
# OCR post-correction
# ---------------------------------------------------------------------------

# Small demonstration dictionary of frequent words whose ة/ه or ى/ي ending is
# commonly confused by OCR.  A production system would plug in a real lexicon
# or a character-level model; the interface (corrections with reasons) is the
# part this platform demonstrates.
_OCR_DICTIONARY = {
    "اللغه": "اللغة", "العربيه": "العربية", "المدرسه": "المدرسة",
    "الكبيره": "الكبيرة", "المدينه": "المدينة", "الكتابه": "الكتابة",
    "الصحيحه": "الصحيحة", "مهمه": "مهمة", "الجامعه": "الجامعة",
    "متوفره": "متوفرة", "المكتبه": "المكتبة", "القصه": "القصة",
    "القصيره": "القصيرة", "الترجمه": "الترجمة", "الآليه": "الآلية",
    "الاليه": "الآلية", "بسرعه": "بسرعة", "الصفحه": "الصفحة",
    "الاصطناعى": "الاصطناعي", "الاولى": "الأولى", "الى": "إلى",
    "ان": "أن", "هذا": "هذا", "هذه": "هذه", "المعلومات": "المعلومات",
    "الحاسوب": "الحاسوب", "البحث": "البحث", "البيانات": "البيانات",
    "النصوص": "النصوص", "الكلمات": "الكلمات", "الجمله": "الجملة",
    "المقاله": "المقالة", "الدراسه": "الدراسة", "النتيجه": "النتيجة",
    "الطريقه": "الطريقة", "المشكله": "المشكلة", "الاجابه": "الإجابة",
    "السوال": "السؤال", "القران": "القرآن", "الاسلام": "الإسلام",
    "الايمان": "الإيمان", "الاخبار": "الأخبار", "الاعمال": "الأعمال",
}

# Letter pairs OCR systems commonly confuse in Arabic print.
_CONFUSABLE = [
    ("ة", "ه"), ("ى", "ي"), ("إ", "ا"), ("أ", "ا"), ("ؤ", "و"),
    ("ئ", "ي"), ("ذ", "د"), ("ز", "ر"), ("ش", "س"), ("ض", "ص"),
    ("ظ", "ط"), ("غ", "ع"), ("ق", "ف"), ("ث", "ت"), ("خ", "ح"),
    ("ج", "ح"), ("ب", "ت"), ("ن", "ب"),
]


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (small strings only)."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_correct(text: str, *, use_adapter: bool = True) -> dict[str, Any]:
    """Post-correct common Arabic OCR errors, explaining every change.

    Steps: whitespace/tatweel cleanup, dictionary lookup for known ة/ه and
    ى/ي confusions, then a conservative edit-distance pass against the demo
    dictionary for remaining unknown words (only when a unique close match
    exists, so the corrector prefers silence over a wrong guess).
    """
    if use_adapter:
        adapted = _ocr_adapter(text)
        if adapted is not None:
            return adapted
    corrections: list[dict[str, Any]] = []
    cleaned = re.sub(r"\s+", " ", text.replace(_TATWEEL, "")).strip()
    if cleaned != text.strip():
        corrections.append({"original": text, "replacement": cleaned,
                            "reason": "whitespace/tatweel cleanup",
                            "confidence": 0.99})
    out_tokens: list[str] = []
    for raw in cleaned.split(" "):
        if not raw:
            continue
        # peel punctuation so lookup sees the bare word
        match = re.match(r"^([^\w؀-ۿ]*)(.*?)([^\w؀-ۿ]*)$", raw, re.UNICODE)
        lead, core, trail = match.groups() if match else ("", raw, "")
        replacement, reason, confidence = core, None, 1.0
        if core in _OCR_DICTIONARY and _OCR_DICTIONARY[core] != core:
            replacement = _OCR_DICTIONARY[core]
            reason = "dictionary: common ة/ه or ى/ي OCR confusion"
            confidence = 0.95
        elif core and core not in _OCR_DICTIONARY and _ARABIC_RE.search(core):
            confusable_pairs = {frozenset(pair) for pair in _CONFUSABLE}
            candidates = []
            for word in set(_OCR_DICTIONARY.values()):
                if len(word) != len(core) or len(core) < 3:
                    continue
                diffs = [(a, b) for a, b in zip(core, word) if a != b]
                if len(diffs) == 1 and frozenset(diffs[0]) in confusable_pairs:
                    candidates.append(word)
            if len(candidates) == 1:
                replacement = candidates[0]
                reason = "unique confusable-letter dictionary match"
                confidence = 0.7
        if replacement != core:
            corrections.append({"original": core, "replacement": replacement,
                                "reason": reason, "confidence": confidence})
        out_tokens.append(f"{lead}{replacement}{trail}")
    corrected = " ".join(out_tokens)
    return {
        "engine": "built-in demo engine (dictionary post-correction)",
        "dataset": DEMO_LABEL,
        "input": text,
        "corrected": corrected,
        "changed": corrected != text.strip(),
        "corrections": corrections,
        "note": "Demo dictionary only; plug in a real lexicon/model for "
                "production OCR correction.",
    }


# ---------------------------------------------------------------------------
# Speech metrics: WER / CER via Levenshtein alignment
# ---------------------------------------------------------------------------

def _levenshtein_ops(ref: Sequence[Any], hyp: Sequence[Any]) -> dict[str, int]:
    """Substitution/deletion/insertion counts between two sequences."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1,          # deletion
                           dp[i][j - 1] + 1,          # insertion
                           dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    # backtrace to split the total into S / D / I
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            subs += 1 if ref[i - 1] != hyp[j - 1] else 0
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return {"substitutions": subs, "deletions": dels, "insertions": ins,
            "errors": subs + dels + ins}


def word_error_rate(reference: str, hypothesis: str) -> dict[str, Any]:
    """WER between a reference transcript and an ASR hypothesis."""
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    ops = _levenshtein_ops(ref, hyp)
    wer = ops["errors"] / len(ref) if ref else (0.0 if not hyp else 1.0)
    return {"reference_words": len(ref), "hypothesis_words": len(hyp),
            **ops, "wer": round(wer, 4)}


def char_error_rate(reference: str, hypothesis: str, *,
                    fold: bool = False) -> dict[str, Any]:
    """CER between reference and hypothesis (normalized, spaces removed).

    ة/ه and ى/ي are *not* folded by default: those are exactly the errors
    OCR/ASR evaluation must see.  Pass ``fold=True`` for a lenient variant.
    """
    ref = normalize_arabic(reference, fold_teh=fold, fold_yeh=fold).replace(" ", "")
    hyp = normalize_arabic(hypothesis, fold_teh=fold, fold_yeh=fold).replace(" ", "")
    ops = _levenshtein_ops(list(ref), list(hyp))
    cer = ops["errors"] / len(ref) if ref else (0.0 if not hyp else 1.0)
    return {"reference_chars": len(ref), "hypothesis_chars": len(hyp),
            **ops, "cer": round(cer, 4)}


def speech_demo_metrics() -> dict[str, Any]:
    """Aggregate WER/CER over the synthetic demo speech pairs."""
    total_ref_words = total_errors = 0
    total_ref_chars = total_char_errors = 0
    rows = []
    for ref, hyp in DEMO_SPEECH_PAIRS:
        w = word_error_rate(ref, hyp)
        c = char_error_rate(ref, hyp)
        total_ref_words += w["reference_words"]
        total_errors += w["errors"]
        total_ref_chars += c["reference_chars"]
        total_char_errors += c["errors"]
        rows.append({"reference": ref, "hypothesis": hyp,
                     "wer": w["wer"], "cer": c["cer"]})
    return {
        "dataset": DEMO_LABEL,
        "pairs": len(DEMO_SPEECH_PAIRS),
        "wer": round(total_errors / total_ref_words, 4) if total_ref_words else 0.0,
        "cer": round(total_char_errors / total_ref_chars, 4) if total_ref_chars else 0.0,
        "rows": rows,
        "note": "Synthetic reference/hypothesis pairs demonstrating the "
                "metric code; no ASR model is bundled or evaluated.",
    }


# ---------------------------------------------------------------------------
# Benchmarks (timing the demo engines)
# ---------------------------------------------------------------------------

def _time_call(fn: Callable[[], Any], iterations: int) -> dict[str, Any]:
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed = time.perf_counter() - start
    return {
        "iterations": iterations,
        "total_seconds": round(elapsed, 4),
        "ms_per_op": round(elapsed * 1000.0 / max(iterations, 1), 4),
        "ops_per_second": round(iterations / elapsed, 1) if elapsed > 0 else None,
    }


def run_benchmarks(iterations: int = 50) -> dict[str, Any]:
    """Time corpus stats, dialect, RAG (per system), OCR and evaluation."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    sample_dialect = DEMO_CORPUS[6]["text"]
    sample_question = DEMO_QA[0]["q"]
    sample_ocr = DEMO_OCR_PAIRS[0][0]
    results: dict[str, Any] = {
        "dataset": DEMO_LABEL,
        "iterations": iterations,
        "corpus_stats": _time_call(lambda: corpus_stats(DEMO_CORPUS), iterations),
        "dialect": _time_call(
            lambda: detect_dialect(sample_dialect, use_adapter=False), iterations),
        "ocr_correct": _time_call(
            lambda: ocr_correct(sample_ocr, use_adapter=False), iterations),
        "eval_one_system": _time_call(
            lambda: evaluate_system("tfidf"), max(1, iterations // 10)),
    }
    for system in SYSTEMS:
        results[f"rag_{system}"] = _time_call(
            lambda s=system: rag_ask(sample_question, DEMO_CORPUS, system=s),
            iterations)
    return results


# ---------------------------------------------------------------------------
# Human-readable rendering
# ---------------------------------------------------------------------------

def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _render_corpus_stats(r: dict[str, Any]) -> str:
    lines = [
        "إحصاءات المدونة | Corpus statistics",
        f"المحرك | engine: {r.get('engine', '-')}",
        f"البيانات | dataset: {r.get('dataset', '-')}",
        f"المستندات | documents: {r['documents']}",
        f"الكلمات | tokens: {r['tokens']}   الأنواع | types: {r['types']}   "
        f"TTR: {r['type_token_ratio']}",
        f"متوسط طول المستند | avg tokens/doc: {r['avg_tokens_per_document']} "
        f"({r['min_tokens']}–{r['max_tokens']})",
        f"نسبة العربية | arabic ratio: {r['arabic_ratio']}   "
        f"نسبة التشكيل | diacritic ratio: {r['diacritic_ratio']}",
        "اللهجات | dialects: " + ", ".join(
            f"{k}={v}" for k, v in sorted(r["dialects"].items())),
        "المجالات | domains: " + ", ".join(
            f"{k}={v}" for k, v in sorted(r["domains"].items())),
        "أكثر الكلمات | top terms: " + ", ".join(
            f"{t['term']}({t['count']})" for t in r["top_terms"][:10]),
    ]
    return "\n".join(lines)


def _render_dialect(r: dict[str, Any]) -> str:
    lines = [
        f"اللهجة | dialect: {r['dialect']} ({r.get('dialect_ar', '')} / "
        f"{r.get('dialect_en', '')})",
        f"الثقة | confidence: {r.get('confidence', '-')}",
        f"المحرك | engine: {r.get('engine', '-')}",
    ]
    if r.get("scores"):
        lines.append("الدرجات | scores: " + ", ".join(
            f"{k}={v}" for k, v in r["scores"].items()))
    if r.get("evidence"):
        lines.append("الأدلة | evidence: " + "; ".join(
            f"{k}: {'، '.join(v)}" for k, v in r["evidence"].items()))
    if r.get("note"):
        lines.append(r["note"])
    return "\n".join(lines)


def _render_rag(r: dict[str, Any]) -> str:
    lines = [f"السؤال | question: {r['question']}",
             f"الإجابة | answer: {r['answer']}",
             f"امتنع؟ | abstained: {r['abstained']}   "
             f"النظام | system: {r.get('system', '-')}"]
    if r.get("citations"):
        lines.append("الاستشهادات | citations: " + ", ".join(
            f"[{c['id']}] {c['title']} ({c['score']})" for c in r["citations"]))
    if r.get("passages"):
        lines.append("المقاطع المسترجعة | passages:")
        for p in r["passages"]:
            lines.append(f"  {p['rank']}. [{p['id']}] {p['title']} "
                         f"score={p['score']} — {p['snippet']}")
    return "\n".join(lines)


def _render_eval(r: dict[str, Any]) -> str:
    if "leaderboard" in r:
        lines = ["لوحة التقييم | Evaluation leaderboard",
                 f"البيانات | dataset: {r['dataset']}",
                 f"{'system':<10} {'R@1':>6} {'R@3':>6} {'MRR':>6} "
                 f"{'kwF1':>6} {'abstain':>8}"]
        for row in r["leaderboard"]:
            lines.append(
                f"{row['system']:<10} {row['recall_at_1']:>6.3f} "
                f"{row['recall_at_3']:>6.3f} {row['mrr']:>6.3f} "
                f"{row['keyword_f1']:>6.3f} "
                f"{(row['abstention_accuracy'] or 0):>8.3f}")
        lines.append(r.get("note", ""))
        return "\n".join(lines)
    return "\n".join([
        f"النظام | system: {r['system']}   الأسئلة | questions: {r['questions']}",
        f"Recall@1={r['recall_at_1']}  Recall@3={r['recall_at_3']}  "
        f"MRR={r['mrr']}  keywordF1={r['keyword_f1']}  "
        f"abstention={r['abstention_accuracy']}",
        f"البيانات | dataset: {r['dataset']}",
    ])


def _render_ocr(r: dict[str, Any]) -> str:
    lines = [f"الأصل | input: {r['input']}",
             f"المصحح | corrected: {r['corrected']}"]
    for c in r.get("corrections", []):
        lines.append(f"  {c['original']} ← {c['replacement']} "
                     f"({c['reason']}, {c['confidence']})")
    if not r.get("corrections"):
        lines.append("  لا تصحيحات | no corrections")
    return "\n".join(lines)


def _render_bench(r: dict[str, Any]) -> str:
    lines = ["قياس الأداء | Benchmarks",
             f"البيانات | dataset: {r['dataset']}   "
             f"التكرارات | iterations: {r['iterations']}"]
    for name, row in r.items():
        if isinstance(row, dict) and "ms_per_op" in row:
            lines.append(f"  {name:<18} {row['ms_per_op']:>9.3f} ms/op   "
                         f"{row['ops_per_second']} ops/s")
    return "\n".join(lines)


def _render_modules(r: dict[str, Any]) -> str:
    lines = [f"{r['platform']} v{r['version']} — sibling modules:"]
    for area, info in r["areas"].items():
        state = info["module"] if info["available"] else "missing (demo fallback)"
        lines.append(f"  {area:<12} {state}")
    lines.append(r["note"])
    return "\n".join(lines)


_RENDERERS = {
    "corpus": _render_corpus_stats,
    "dialect": _render_dialect,
    "rag": _render_rag,
    "eval": _render_eval,
    "ocr": _render_ocr,
    "bench": _render_bench,
    "modules": _render_modules,
}


def _emit(kind: str, result: dict[str, Any], as_json: bool) -> int:
    if as_json:
        _print_json(result)
    else:
        print(_RENDERERS[kind](result))
    return 0


# ---------------------------------------------------------------------------
# Argument parsing + entry point
# ---------------------------------------------------------------------------

def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true",
                        help="emit machine-readable JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arabic-ai",
        description="Arabic AI Research Platform — corpus, dialect, RAG, "
                    "evaluation, OCR and speech-metrics workbench "
                    "(demo datasets; not a foundation model).")
    parser.add_argument("--version", action="version",
                        version=f"arabic-ai {VERSION}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_corpus = sub.add_parser("corpus", help="corpus tools")
    corpus_sub = p_corpus.add_subparsers(dest="corpus_command", metavar="COMMAND")
    p_stats = corpus_sub.add_parser("stats", help="corpus statistics")
    p_stats.add_argument("--corpus", metavar="FILE",
                         help="user corpus (.jsonl/.json/.txt); default: demo")
    _add_json(p_stats)

    p_dialect = sub.add_parser("dialect", help="identify the dialect of text")
    p_dialect.add_argument("text", nargs="*", help="Arabic text to classify")
    p_dialect.add_argument("--file", metavar="FILE",
                           help="read text from a UTF-8 file instead")
    _add_json(p_dialect)

    p_rag = sub.add_parser("rag", help="retrieval-augmented QA")
    rag_sub = p_rag.add_subparsers(dest="rag_command", metavar="COMMAND")
    p_ask = rag_sub.add_parser("ask", help="ask a question over the corpus")
    p_ask.add_argument("question", nargs="+", help="the question")
    p_ask.add_argument("--corpus", metavar="FILE",
                       help="user corpus (.jsonl/.json/.txt); default: demo")
    p_ask.add_argument("--top-k", type=int, default=3,
                       help="passages to retrieve (default 3)")
    p_ask.add_argument("--system", choices=SYSTEMS, default="tfidf",
                       help="retrieval system (default tfidf)")
    _add_json(p_ask)

    p_eval = sub.add_parser("eval", help="evaluation tools")
    eval_sub = p_eval.add_subparsers(dest="eval_command", metavar="COMMAND")
    p_run = eval_sub.add_parser("run", help="run the demo evaluation")
    p_run.add_argument("--system", choices=(*SYSTEMS, "all"), default="all",
                       help="system to evaluate (default all = leaderboard)")
    p_run.add_argument("--corpus", metavar="FILE",
                       help="user corpus (.jsonl/.json/.txt); default: demo")
    _add_json(p_run)

    p_ocr = sub.add_parser("ocr", help="OCR tools")
    ocr_sub = p_ocr.add_subparsers(dest="ocr_command", metavar="COMMAND")
    p_correct = ocr_sub.add_parser("correct", help="post-correct OCR text")
    p_correct.add_argument("text", nargs="*", help="text to correct")
    p_correct.add_argument("--file", metavar="FILE",
                           help="read text from a UTF-8 file instead")
    _add_json(p_correct)

    p_bench = sub.add_parser("bench", help="time the demo engines")
    p_bench.add_argument("--iterations", type=int, default=50,
                         help="iterations per benchmark (default 50)")
    _add_json(p_bench)

    p_modules = sub.add_parser("modules", help="sibling module status")
    _add_json(p_modules)

    p_serve = sub.add_parser("serve", help="serve the web dashboard locally")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--host", default="127.0.0.1")
    return parser


def _read_text_arg(words: Sequence[str], file: Optional[str],
                   what: str) -> str:
    if file:
        return Path(file).read_text(encoding="utf-8").strip()
    text = " ".join(words).strip()
    if not text:
        raise ValueError(f"no {what} text given (pass words or --file)")
    return text


def _find_web_dir() -> Optional[Path]:
    """Locate web/ relative to this file or the current directory."""
    here = Path(__file__).resolve()
    candidates = [here.parents[2] / "web", Path.cwd() / "web",
                  here.parent / "web"]
    for cand in candidates:
        if (cand / "index.html").exists():
            return cand
    return None


def _serve(host: str, port: int) -> int:  # pragma: no cover - manual use
    import functools as _ft
    import http.server

    web = _find_web_dir()
    if web is None:
        print("error: web/index.html not found", file=sys.stderr)
        return 2
    handler = _ft.partial(http.server.SimpleHTTPRequestHandler,
                          directory=str(web))
    with http.server.ThreadingHTTPServer((host, port), handler) as server:
        print(f"dashboard: http://{host}:{port}/  (Ctrl-C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "corpus" and args.corpus_command == "stats":
            docs = load_corpus(args.corpus) if args.corpus else None
            return _emit("corpus", corpus_stats(docs), args.json)
        if args.command == "dialect":
            text = _read_text_arg(args.text, args.file, "dialect")
            return _emit("dialect", detect_dialect(text), args.json)
        if args.command == "rag" and args.rag_command == "ask":
            docs = load_corpus(args.corpus) if args.corpus else None
            result = rag_ask(" ".join(args.question), docs,
                             top_k=max(1, args.top_k), system=args.system)
            return _emit("rag", result, args.json)
        if args.command == "eval" and args.eval_command == "run":
            docs = load_corpus(args.corpus) if args.corpus else None
            result = (evaluate_all(docs=docs) if args.system == "all"
                      else evaluate_system(args.system, docs=docs))
            return _emit("eval", result, args.json)
        if args.command == "ocr" and args.ocr_command == "correct":
            text = _read_text_arg(args.text, args.file, "OCR")
            return _emit("ocr", ocr_correct(text), args.json)
        if args.command == "bench":
            return _emit("bench", run_benchmarks(args.iterations), args.json)
        if args.command == "modules":
            return _emit("modules", module_status(), args.json)
        if args.command == "serve":
            return _serve(args.host, args.port)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2 if argv else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
