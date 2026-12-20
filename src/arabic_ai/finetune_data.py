"""Fine-tuning data pipeline for Arabic instruction datasets.

Pure Python standard library.  Provides:

* instruction-example model + Arabic task templates
  (QA / summarize / translate / dialect-convert, plus classify / rewrite /
  extract / explain variants),
* quality scoring (length, Arabic-script ratio, repetition, and a
  perplexity proxy from an n-gram language model implemented here),
* exact + near-duplicate removal (token-shingle Jaccard),
* decontamination against an evaluation set (n-gram overlap),
* format exporters: Alpaca, ChatML and ShareGPT JSONL,
* deterministic (optionally stratified) train/val/test splits,
* dataset-card generation with descriptive statistics.

No third-party dependencies; deterministic given a seed.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

__all__ = [
    "InstructionExample", "QualityScore", "DatasetStats", "NGramLM",
    "TEMPLATES", "render_template", "list_templates",
    "build_qa_example", "build_summarize_example", "build_translate_example",
    "build_dialect_example", "build_example", "build_from_records",
    "arabic_ratio", "tokenize", "normalize_text", "repetition_ratio",
    "score_example", "score_dataset", "filter_by_quality",
    "dedupe", "near_duplicate_pairs", "decontaminate", "ngram_overlap",
    "to_alpaca", "to_chatml", "to_sharegpt",
    "export_jsonl", "export_alpaca", "export_chatml", "export_sharegpt",
    "train_val_split", "train_val_test_split",
    "dataset_stats", "dataset_card", "write_dataset_card",
]

# ---------------------------------------------------------------------------
# Text primitives
# ---------------------------------------------------------------------------

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
# Arabic letters only (excludes ،؛؟ and Arabic-Indic digits, which tokenise apart)
_TOKEN_RE = re.compile(
    r"[\u0621-\u063A\u0640-\u065F\u066E-\u06D3\u06FA-\u06FC\u06FF]+"
    r"|[A-Za-z]+|\d+(?:[.,]\d+)?|[^\s\w]", re.UNICODE)
_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")  # harakat + tatweel
_WS_RE = re.compile(r"\s+")

# Letter folding used only for matching/dedupe, never for exported text.
_FOLD = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
    "ؤ": "و", "ئ": "ي", "ء": "",
})


def normalize_text(text: str, *, fold_letters: bool = True,
                   strip_diacritics: bool = True, lower: bool = True) -> str:
    """Normalise text for matching: whitespace, diacritics, letter folding."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    out = text
    if strip_diacritics:
        out = _DIACRITICS_RE.sub("", out)
    if fold_letters:
        out = out.translate(_FOLD)
    if lower:
        out = out.lower()
    return _WS_RE.sub(" ", out).strip()


def tokenize(text: str) -> list[str]:
    """Split into Arabic/Latin word, number and punctuation tokens."""
    return _TOKEN_RE.findall(text or "")


def word_tokens(text: str) -> list[str]:
    """Tokens containing at least one letter or digit (no punctuation)."""
    return [t for t in tokenize(text) if any(c.isalnum() for c in t)]


def arabic_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Arabic script, in [0, 1].

    Returns 0.0 when there are no alphabetic characters.
    """
    alpha = [c for c in (text or "") if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if _ARABIC_RE.match(c)) / len(alpha)


def repetition_ratio(text: str, n: int = 3) -> float:
    """Share of word n-grams that are repeats of an earlier n-gram.

    0.0 = nothing repeated, approaching 1.0 = highly repetitive.
    Falls back to unigrams for very short texts.
    """
    words = [normalize_text(w) for w in word_tokens(text)]
    if len(words) < 2:
        return 0.0
    size = n if len(words) >= n else 1
    grams = [tuple(words[i:i + size]) for i in range(len(words) - size + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def _char_ngrams(text: str, n: int) -> set[str]:
    s = normalize_text(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = [normalize_text(w) for w in word_tokens(text)]
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


# ---------------------------------------------------------------------------
# Example model
# ---------------------------------------------------------------------------

TASKS = ("qa", "summarize", "translate", "dialect_convert",
         "classify", "rewrite", "extract", "explain", "general")


@dataclass
class InstructionExample:
    """One supervised fine-tuning example."""
    instruction: str
    output: str
    input: str = ""
    task: str = "general"
    source: str = ""
    language: str = "ar"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must be a non-empty string")
        if not isinstance(self.output, str) or not self.output.strip():
            raise ValueError("output must be a non-empty string")
        if self.task not in TASKS:
            # Keep unknown tasks but normalise whitespace/case; stats group them.
            self.task = str(self.task).strip().lower() or "general"

    @property
    def full_text(self) -> str:
        parts = [self.instruction, self.input, self.output]
        return "\n".join(p for p in parts if p)

    @property
    def prompt_text(self) -> str:
        return (self.instruction + ("\n" + self.input if self.input else "")).strip()

    def fingerprint(self) -> str:
        """Stable hash of normalised instruction+input+output."""
        payload = "\x00".join(normalize_text(p) for p in
                               (self.instruction, self.input, self.output))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def prompt_fingerprint(self) -> str:
        payload = "\x00".join(normalize_text(p) for p in (self.instruction, self.input))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "InstructionExample":
        known = {"instruction", "output", "input", "task", "source",
                 "language", "metadata"}
        kwargs = {k: v for k, v in dict(data).items() if k in known}
        # Tolerate common aliases from external datasets.
        if "instruction" not in kwargs:
            kwargs["instruction"] = data.get("prompt") or data.get("question") or ""
        if "output" not in kwargs:
            kwargs["output"] = (data.get("response") or data.get("answer")
                                or data.get("completion") or "")
        if "input" not in kwargs:
            kwargs["input"] = data.get("context") or ""
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Arabic task templates
# ---------------------------------------------------------------------------
# Each template: instruction skeleton with {placeholders}.  Several phrasings
# per task so a dataset is not monotonously worded; selection is seeded.

TEMPLATES: dict[str, list[str]] = {
    "qa": [
        "أجب عن السؤال التالي إجابة دقيقة ومختصرة: {question}",
        "السؤال: {question}\nأجب بالعربية الفصحى.",
        "بناءً على النص التالي، أجب عن السؤال.\nالنص: {context}\nالسؤال: {question}",
        "ما إجابة السؤال الآتي؟ {question}",
        "اشرح باختصار: {question}",
    ],
    "summarize": [
        "لخّص النص التالي في فقرة واحدة:\n{text}",
        "اكتب ملخصًا موجزًا للنص الآتي مع الحفاظ على الأفكار الرئيسة:\n{text}",
        "لخّص ما يلي في {sentences} جمل:\n{text}",
        "استخرج الفكرة الرئيسة من النص التالي ولخّصها:\n{text}",
    ],
    "translate": [
        "ترجم النص التالي من {source_lang} إلى {target_lang}:\n{text}",
        "ترجم ما يلي إلى {target_lang} ترجمة طبيعية:\n{text}",
        "قدّم ترجمة دقيقة للنص الآتي من {source_lang} إلى {target_lang}، دون شرح إضافي:\n{text}",
    ],
    "dialect_convert": [
        "حوّل النص التالي من اللهجة {source_dialect} إلى العربية الفصحى:\n{text}",
        "أعد صياغة الجملة التالية بالفصحى مع الحفاظ على المعنى:\n{text}",
        "حوّل النص التالي من الفصحى إلى اللهجة {target_dialect}:\n{text}",
        "اكتب ما يلي باللهجة {target_dialect}:\n{text}",
    ],
    "classify": [
        "صنّف النص التالي إلى أحد الأصناف: {labels}\nالنص: {text}",
        "ما تصنيف النص الآتي؟ اختر من: {labels}\n{text}",
    ],
    "rewrite": [
        "أعد كتابة النص التالي بأسلوب أوضح دون تغيير المعنى:\n{text}",
        "صحّح الأخطاء اللغوية في النص التالي وأعد كتابته:\n{text}",
        "أعد صياغة ما يلي بصيغة رسمية:\n{text}",
    ],
    "extract": [
        "استخرج {fields} من النص التالي:\n{text}",
        "من النص الآتي، حدّد {fields}:\n{text}",
    ],
    "explain": [
        "اشرح المفهوم التالي بلغة بسيطة مع مثال: {concept}",
        "ما المقصود بـ{concept}؟ اشرح باختصار.",
    ],
    "general": ["{instruction}"],
}

DIALECTS = {
    "egyptian": "المصرية", "levantine": "الشامية", "gulf": "الخليجية",
    "maghrebi": "المغاربية", "iraqi": "العراقية", "sudanese": "السودانية",
    "msa": "الفصحى", "fusha": "الفصحى",
}
LANGUAGES = {
    "ar": "العربية", "en": "الإنجليزية", "fr": "الفرنسية",
    "de": "الألمانية", "es": "الإسبانية", "tr": "التركية", "ur": "الأردية",
}


def list_templates(task: str | None = None) -> dict[str, list[str]] | list[str]:
    if task is None:
        return {k: list(v) for k, v in TEMPLATES.items()}
    if task not in TEMPLATES:
        raise KeyError(f"unknown task {task!r}; known: {sorted(TEMPLATES)}")
    return list(TEMPLATES[task])


def _dialect_name(value: str) -> str:
    return DIALECTS.get(str(value).strip().lower(), value)


def _language_name(value: str) -> str:
    return LANGUAGES.get(str(value).strip().lower(), value)


def render_template(task: str, fields: Mapping, *, variant: int | None = None,
                    rng: random.Random | None = None) -> str:
    """Render one template for *task* with *fields*.

    Missing placeholders are left visible as ``{name}`` only if they are
    optional defaults handled by the builders; otherwise KeyError is raised
    via str.format_map with a strict mapping.
    """
    if task not in TEMPLATES:
        raise KeyError(f"unknown task {task!r}; known: {sorted(TEMPLATES)}")
    variants = TEMPLATES[task]
    if variant is None:
        variant = (rng or random).randrange(len(variants)) if len(variants) > 1 else 0
    if not 0 <= variant < len(variants):
        raise IndexError(f"variant {variant} out of range for {task!r}")
    template = variants[variant]

    class _Strict(dict):
        def __missing__(self, key):  # noqa: D105
            raise KeyError(f"missing template field {key!r} for task {task!r}")

    return template.format_map(_Strict(fields)).strip()


def _pick_variant(task: str, seed: int | None, salt: str) -> int:
    if seed is None:
        return 0
    digest = hashlib.sha256(f"{seed}:{task}:{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % len(TEMPLATES[task])


def build_example(task: str, output: str, fields: Mapping, *,
                  input_text: str = "", source: str = "", language: str = "ar",
                  variant: int | None = None, seed: int | None = None,
                  metadata: dict | None = None) -> InstructionExample:
    if variant is None and seed is not None:
        variant = _pick_variant(task, seed, str(sorted(fields.items()))[:200])
    instruction = render_template(task, fields, variant=variant if variant is not None else 0)
    return InstructionExample(instruction=instruction, output=output.strip(),
                              input=input_text, task=task, source=source,
                              language=language, metadata=dict(metadata or {}))


def build_qa_example(question: str, answer: str, *, context: str = "",
                     source: str = "", variant: int | None = None,
                     seed: int | None = None) -> InstructionExample:
    if context and variant is None and seed is None:
        variant = 2  # the context-aware phrasing
    fields = {"question": question.strip(), "context": context.strip()}
    if variant is not None and "{context}" not in TEMPLATES["qa"][variant]:
        fields = {"question": question.strip()}
        return build_example("qa", answer, fields, input_text=context,
                             source=source, variant=variant, seed=seed)
    if variant is None and seed is not None:
        variant = _pick_variant("qa", seed, question)
        if "{context}" not in TEMPLATES["qa"][variant]:
            return build_example("qa", answer, {"question": question.strip()},
                                 input_text=context, source=source, variant=variant)
    return build_example("qa", answer, fields, source=source,
                         variant=variant, seed=seed)


def build_summarize_example(text: str, summary: str, *, sentences: int = 3,
                            source: str = "", variant: int | None = None,
                            seed: int | None = None) -> InstructionExample:
    return build_example("summarize", summary,
                         {"text": text.strip(), "sentences": sentences},
                         source=source, variant=variant, seed=seed)


def build_translate_example(text: str, translation: str, *,
                            source_lang: str = "en", target_lang: str = "ar",
                            source: str = "", variant: int | None = None,
                            seed: int | None = None) -> InstructionExample:
    fields = {"text": text.strip(),
              "source_lang": _language_name(source_lang),
              "target_lang": _language_name(target_lang)}
    lang = target_lang if target_lang in LANGUAGES else "ar"
    return build_example("translate", translation, fields, source=source,
                         language=lang, variant=variant, seed=seed)


def build_dialect_example(text: str, converted: str, *,
                          source_dialect: str = "egyptian",
                          target_dialect: str = "msa",
                          source: str = "", variant: int | None = None,
                          seed: int | None = None) -> InstructionExample:
    to_fusha = str(target_dialect).lower() in ("msa", "fusha", "الفصحى")
    if variant is None and seed is None:
        variant = 0 if to_fusha else 2
    fields = {"text": text.strip(),
              "source_dialect": _dialect_name(source_dialect),
              "target_dialect": _dialect_name(target_dialect)}
    ex = build_example("dialect_convert", converted, fields, source=source,
                       variant=variant, seed=seed)
    ex.metadata.update({"source_dialect": source_dialect,
                        "target_dialect": target_dialect})
    return ex


def build_from_records(records: Iterable[Mapping], *, seed: int | None = 0
                       ) -> list[InstructionExample]:
    """Build examples from loose dict records, dispatching on ``task``.

    Recognised keys per task: qa(question, answer, context?),
    summarize(text, summary), translate(text, translation, source_lang,
    target_lang), dialect_convert(text, converted/output, source_dialect,
    target_dialect); anything else needs instruction+output.
    """
    out: list[InstructionExample] = []
    for i, rec in enumerate(records):
        task = str(rec.get("task", "general")).lower()
        src = str(rec.get("source", ""))
        try:
            if task == "qa":
                ex = build_qa_example(rec["question"], rec["answer"],
                                      context=rec.get("context", ""),
                                      source=src, seed=seed)
            elif task == "summarize":
                ex = build_summarize_example(rec["text"], rec["summary"],
                                             sentences=int(rec.get("sentences", 3)),
                                             source=src, seed=seed)
            elif task == "translate":
                ex = build_translate_example(
                    rec["text"], rec.get("translation") or rec["output"],
                    source_lang=rec.get("source_lang", "en"),
                    target_lang=rec.get("target_lang", "ar"),
                    source=src, seed=seed)
            elif task == "dialect_convert":
                ex = build_dialect_example(
                    rec["text"], rec.get("converted") or rec["output"],
                    source_dialect=rec.get("source_dialect", "egyptian"),
                    target_dialect=rec.get("target_dialect", "msa"),
                    source=src, seed=seed)
            else:
                ex = InstructionExample.from_dict(rec)
        except KeyError as exc:
            raise KeyError(f"record {i} (task={task!r}) missing field {exc}") from exc
        out.append(ex)
    return out


# ---------------------------------------------------------------------------
# N-gram language model (perplexity proxy)
# ---------------------------------------------------------------------------

class NGramLM:
    """Word n-gram LM with add-k smoothing; perplexity as quality proxy.

    Trained on the dataset's own outputs (or any reference corpus), text
    that the LM finds wildly improbable is likely garbled / off-domain.
    This is a *proxy*: it rewards in-distribution fluency, not truth.
    """

    BOS = "<s>"
    EOS = "</s>"
    UNK = "<unk>"

    def __init__(self, n: int = 3, k: float = 0.1) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        if k <= 0:
            raise ValueError("smoothing k must be > 0")
        self.n = n
        self.k = k
        self.counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        self.context_totals: Counter = Counter()
        self.vocab: set[str] = {self.BOS, self.EOS, self.UNK}
        self.total_tokens = 0

    def _prepare(self, text: str) -> list[str]:
        words = [normalize_text(w) for w in word_tokens(text)]
        return [self.BOS] * (self.n - 1) + words + [self.EOS]

    def train(self, texts: Iterable[str]) -> "NGramLM":
        for text in texts:
            toks = self._prepare(text)
            self.vocab.update(toks)
            for i in range(self.n - 1, len(toks)):
                ctx = tuple(toks[i - self.n + 1:i]) if self.n > 1 else ()
                self.counts[ctx][toks[i]] += 1
                self.context_totals[ctx] += 1
                self.total_tokens += 1
        return self

    @classmethod
    def from_examples(cls, examples: Sequence[InstructionExample],
                      n: int = 3, k: float = 0.1) -> "NGramLM":
        return cls(n=n, k=k).train(ex.output for ex in examples)

    def logprob_token(self, context: Sequence[str], token: str) -> float:
        ctx = tuple(context[-(self.n - 1):]) if self.n > 1 else ()
        if len(ctx) < self.n - 1:
            ctx = (self.BOS,) * (self.n - 1 - len(ctx)) + ctx
        tok = token if token in self.vocab else self.UNK
        num = self.counts.get(ctx, Counter()).get(tok, 0) + self.k
        den = self.context_totals.get(ctx, 0) + self.k * max(len(self.vocab), 1)
        return math.log(num / den)

    def logprob(self, text: str) -> float:
        toks = self._prepare(text)
        total = 0.0
        for i in range(self.n - 1, len(toks)):
            total += self.logprob_token(toks[:i], toks[i])
        return total

    def perplexity(self, text: str) -> float:
        """exp(-mean logprob).  Lower = more predictable under the LM."""
        toks = self._prepare(text)
        count = max(len(toks) - (self.n - 1), 1)
        return math.exp(-self.logprob(text) / count)

    def oov_rate(self, text: str) -> float:
        words = [normalize_text(w) for w in word_tokens(text)]
        if not words:
            return 0.0
        return sum(1 for w in words if w not in self.vocab) / len(words)


# ---------------------------------------------------------------------------
# Quality scoring
# ---------------------------------------------------------------------------

@dataclass
class QualityScore:
    total: float                 # 0..1 weighted composite
    length_score: float
    arabic_score: float
    repetition_score: float      # 1 = no repetition
    fluency_score: float         # from perplexity proxy, 1 = fluent
    output_words: int
    output_chars: int
    arabic_ratio_output: float
    repetition: float
    perplexity: float | None
    flags: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.flags

    def to_dict(self) -> dict:
        return asdict(self)


# A small built-in reference corpus so fluency scoring works out of the box.
_REFERENCE_CORPUS = [
    "العلم نور والجهل ظلام ومن طلب العلا سهر الليالي",
    "تعد اللغة العربية من أقدم اللغات الحية في العالم ويتحدث بها ملايين البشر",
    "يعمل الباحثون على تطوير نماذج ذكاء اصطناعي تفهم اللغة العربية وتولدها",
    "قرأت الكتاب كاملا ثم كتبت ملخصا لأهم الأفكار الواردة فيه",
    "سافر الطالب إلى القاهرة ليدرس في الجامعة ويحضر المحاضرات كل يوم",
    "يجب على الإنسان أن يحافظ على صحته بممارسة الرياضة وتناول الطعام الصحي",
    "شهدت المدينة تطورا كبيرا في البنية التحتية والخدمات خلال السنوات الأخيرة",
    "قال المعلم لتلاميذه إن الاجتهاد والمثابرة طريق النجاح والتفوق في الحياة",
    "تستخدم الشركات التقنية الحديثة لتحليل البيانات واتخاذ قرارات أفضل",
    "يقع النهر في شمال البلاد ويصب في البحر بعد رحلة طويلة عبر السهول",
    "أعلنت الحكومة عن خطة جديدة لدعم التعليم وتطوير المناهج الدراسية",
    "يحب الأطفال اللعب في الحديقة ومشاهدة الطيور والأزهار الملونة في الربيع",
    "كتب المؤلف رواية جديدة تحكي قصة شاب يبحث عن الحقيقة في مدينة قديمة",
    "إن التعاون بين أفراد الفريق يساعد على إنجاز العمل بسرعة ودقة عالية",
    "تتميز المنطقة بمناخ معتدل وأمطار غزيرة في فصل الشتاء وحر شديد في الصيف",
    "درسنا اليوم قواعد النحو والصرف وتدربنا على إعراب الجمل المختلفة",
    "يقدم المستشفى خدمات طبية متقدمة للمرضى على مدار الساعة طوال الأسبوع",
    "اشتريت حاسوبا جديدا لاستخدامه في الدراسة والعمل والبرمجة وتطوير التطبيقات",
    "تاريخ الحضارة العربية مليء بالإنجازات في الطب والفلك والرياضيات والفلسفة",
    "عندما وصلنا إلى المطار وجدنا الطائرة قد تأخرت ساعتين بسبب سوء الطقس",
]

_DEFAULT_LM: NGramLM | None = None


def default_lm() -> NGramLM:
    global _DEFAULT_LM
    if _DEFAULT_LM is None:
        _DEFAULT_LM = NGramLM(n=2, k=0.1).train(_REFERENCE_CORPUS)
    return _DEFAULT_LM


def _length_score(words: int, *, min_words: int, ideal_words: int,
                  max_words: int) -> float:
    if words <= 0:
        return 0.0
    if words < min_words:
        return 0.5 * words / min_words
    if words <= ideal_words:
        return 0.5 + 0.5 * (words - min_words) / max(ideal_words - min_words, 1)
    if words <= max_words:
        return 1.0
    # Gentle decay beyond the cap rather than a cliff.
    return max(0.2, 1.0 - 0.5 * math.log2(words / max_words + 1))


def score_example(example: InstructionExample, *, lm: NGramLM | None = None,
                  min_words: int = 3, ideal_words: int = 40,
                  max_words: int = 600, min_arabic_ratio: float = 0.5,
                  max_repetition: float = 0.35,
                  weights: Mapping[str, float] | None = None) -> QualityScore:
    """Score one example in [0, 1] with component scores and flags.

    Arabic-ratio expectation is relaxed for translation *into* a non-Arabic
    language (``example.language != 'ar'``) so those are not penalised.
    """
    w = {"length": 0.25, "arabic": 0.30, "repetition": 0.20, "fluency": 0.25}
    if weights:
        w.update(weights)
    total_w = sum(w.values()) or 1.0

    words = word_tokens(example.output)
    n_words = len(words)
    ratio = arabic_ratio(example.output)
    rep = repetition_ratio(example.output)
    model = lm if lm is not None else default_lm()
    ppl = model.perplexity(example.output) if n_words else float("inf")

    length_s = _length_score(n_words, min_words=min_words,
                             ideal_words=ideal_words, max_words=max_words)
    if example.language != "ar":
        arabic_s = 1.0  # output is expected to be non-Arabic
    else:
        arabic_s = min(1.0, ratio / max(min_arabic_ratio, 1e-9)) if ratio < min_arabic_ratio else 1.0
    repetition_s = max(0.0, 1.0 - rep / max(max_repetition, 1e-9)) if rep > 0 else 1.0
    repetition_s = min(1.0, repetition_s)
    # Map perplexity (roughly 5..5000 for this proxy) onto [0,1] log-scale.
    fluency_s = 1.0 / (1.0 + math.log10(max(ppl, 1.0)) / 2.0)

    flags: list[str] = []
    if n_words < min_words:
        flags.append("too_short")
    if n_words > max_words:
        flags.append("too_long")
    if example.language == "ar" and ratio < min_arabic_ratio:
        flags.append("low_arabic_ratio")
    if rep > max_repetition:
        flags.append("high_repetition")
    if normalize_text(example.output) == normalize_text(example.instruction):
        flags.append("output_equals_instruction")
    if any(ord(c) == 0xFFFD for c in example.output):
        flags.append("replacement_char")

    total = (w["length"] * length_s + w["arabic"] * arabic_s
             + w["repetition"] * repetition_s + w["fluency"] * fluency_s) / total_w
    return QualityScore(
        total=round(total, 6), length_score=round(length_s, 6),
        arabic_score=round(arabic_s, 6), repetition_score=round(repetition_s, 6),
        fluency_score=round(fluency_s, 6), output_words=n_words,
        output_chars=len(example.output), arabic_ratio_output=round(ratio, 6),
        repetition=round(rep, 6),
        perplexity=(round(ppl, 4) if math.isfinite(ppl) else None),
        flags=flags)


def score_dataset(examples: Sequence[InstructionExample], *,
                  train_lm: bool = True, **kwargs) -> list[QualityScore]:
    """Score all examples; by default the LM is trained on the dataset."""
    lm = kwargs.pop("lm", None)
    if lm is None and train_lm and len(examples) >= 5:
        lm = NGramLM.from_examples(examples, n=2)
    return [score_example(ex, lm=lm, **kwargs) for ex in examples]


def filter_by_quality(examples: Sequence[InstructionExample], *,
                      min_score: float = 0.5, drop_flagged: bool = False,
                      **kwargs) -> tuple[list[InstructionExample], list[InstructionExample]]:
    """Return (kept, dropped) by composite score / flags."""
    scores = score_dataset(examples, **kwargs)
    kept, dropped = [], []
    for ex, sc in zip(examples, scores):
        if sc.total >= min_score and not (drop_flagged and sc.flags):
            kept.append(ex)
        else:
            dropped.append(ex)
    return kept, dropped


# ---------------------------------------------------------------------------
# Dedupe + decontamination
# ---------------------------------------------------------------------------

def _shingles(example: InstructionExample, n: int = 5) -> set[tuple[str, ...]]:
    return _word_ngrams(example.prompt_text + " " + example.output, n)


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(examples: Sequence[InstructionExample], *,
                         threshold: float = 0.85, shingle_n: int = 5
                         ) -> list[tuple[int, int, float]]:
    """All (i, j, similarity) pairs at/above *threshold* (i < j).

    Uses an inverted index over shingles so it stays usable on thousands
    of examples instead of naive O(n^2) set intersections everywhere.
    """
    shingle_sets = [_shingles(ex, shingle_n) for ex in examples]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, shingles in enumerate(shingle_sets):
        for sh in shingles:
            index[sh].append(i)
    candidates: set[tuple[int, int]] = set()
    for docs in index.values():
        if len(docs) > 200:      # boilerplate shingle, not discriminative
            continue
        for a in range(len(docs)):
            for b in range(a + 1, len(docs)):
                candidates.add((docs[a], docs[b]))
    pairs = []
    for i, j in sorted(candidates):
        sim = jaccard(shingle_sets[i], shingle_sets[j])
        if sim >= threshold:
            pairs.append((i, j, round(sim, 6)))
    return pairs


def dedupe(examples: Sequence[InstructionExample], *,
           near_threshold: float | None = 0.85,
           keep: str = "first") -> tuple[list[InstructionExample], dict]:
    """Remove exact duplicates, then near-duplicates.  Returns (kept, report)."""
    if keep not in ("first", "longest"):
        raise ValueError("keep must be 'first' or 'longest'")
    seen: dict[str, int] = {}
    stage: list[InstructionExample] = []
    exact_removed = 0
    for ex in examples:
        fp = ex.fingerprint()
        if fp in seen:
            exact_removed += 1
            if keep == "longest":
                prev = stage[seen[fp]]
                if len(ex.output) > len(prev.output):
                    stage[seen[fp]] = ex
            continue
        seen[fp] = len(stage)
        stage.append(ex)

    near_removed = 0
    if near_threshold is not None and len(stage) > 1:
        removed: set[int] = set()
        for i, j, _sim in near_duplicate_pairs(stage, threshold=near_threshold):
            if i in removed or j in removed:
                continue
            drop = j
            if keep == "longest" and len(stage[j].output) > len(stage[i].output):
                drop = i
            removed.add(drop)
        near_removed = len(removed)
        stage = [ex for idx, ex in enumerate(stage) if idx not in removed]

    report = {"input": len(examples), "kept": len(stage),
              "exact_removed": exact_removed, "near_removed": near_removed}
    return stage, report


def ngram_overlap(text_a: str, text_b: str, n: int = 8) -> float:
    """Containment of a's word n-grams in b: |A∩B| / |A| (0 if A empty)."""
    a, b = _word_ngrams(text_a, n), _word_ngrams(text_b, n)
    if not a:
        return 0.0
    return len(a & b) / len(a)


def decontaminate(examples: Sequence[InstructionExample],
                  eval_texts: Sequence[str], *, n: int = 8,
                  max_overlap: float = 0.0,
                  check_prompt: bool = True, check_output: bool = True
                  ) -> tuple[list[InstructionExample], list[InstructionExample], dict]:
    """Drop training examples overlapping the eval set.

    An example is contaminated when the share of its word *n*-grams that
    appear anywhere in the eval corpus exceeds *max_overlap* (default: any
    shared 8-gram at all).  Returns (clean, contaminated, report).
    """
    eval_grams: set[tuple[str, ...]] = set()
    for text in eval_texts:
        eval_grams |= _word_ngrams(text, n)
    clean, dirty = [], []
    for ex in examples:
        texts = []
        if check_prompt:
            texts.append(ex.prompt_text)
        if check_output:
            texts.append(ex.output)
        grams: set[tuple[str, ...]] = set()
        for t in texts:
            grams |= _word_ngrams(t, n)
        overlap = (len(grams & eval_grams) / len(grams)) if grams else 0.0
        (dirty if overlap > max_overlap else clean).append(ex)
    report = {"input": len(examples), "clean": len(clean),
              "contaminated": len(dirty), "ngram_n": n,
              "max_overlap": max_overlap, "eval_ngrams": len(eval_grams)}
    return clean, dirty, report


# ---------------------------------------------------------------------------
# Format exporters
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM = "أنت مساعد ذكي يجيب بالعربية الفصحى إجابات دقيقة ومفيدة."


def to_alpaca(example: InstructionExample) -> dict:
    """Alpaca format: {instruction, input, output}."""
    return {"instruction": example.instruction,
            "input": example.input, "output": example.output}


def to_chatml(example: InstructionExample, *, system: str | None = DEFAULT_SYSTEM,
              as_text: bool = False):
    """ChatML: messages list, or the raw ``<|im_start|>`` text form."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": example.prompt_text})
    messages.append({"role": "assistant", "content": example.output})
    if not as_text:
        return {"messages": messages}
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    return "\n".join(parts)


def to_sharegpt(example: InstructionExample, *, system: str | None = DEFAULT_SYSTEM) -> dict:
    """ShareGPT format: {conversations: [{from, value}, ...]}."""
    convs = []
    if system:
        convs.append({"from": "system", "value": system})
    convs.append({"from": "human", "value": example.prompt_text})
    convs.append({"from": "gpt", "value": example.output})
    return {"conversations": convs}


_FORMATTERS = {"alpaca": to_alpaca, "chatml": to_chatml, "sharegpt": to_sharegpt}


def export_jsonl(examples: Sequence[InstructionExample], fmt: str = "alpaca",
                 *, path: str | Path | None = None, system: str | None = DEFAULT_SYSTEM,
                 ensure_ascii: bool = False) -> str:
    """Serialise to JSONL in *fmt*; write to *path* if given. Returns text."""
    if fmt not in _FORMATTERS:
        raise ValueError(f"unknown format {fmt!r}; known: {sorted(_FORMATTERS)}")
    formatter = _FORMATTERS[fmt]
    lines = []
    for ex in examples:
        record = formatter(ex) if fmt == "alpaca" else formatter(ex, system=system)
        lines.append(json.dumps(record, ensure_ascii=ensure_ascii))
    text = "\n".join(lines) + ("\n" if lines else "")
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def export_alpaca(examples, path=None) -> str:
    return export_jsonl(examples, "alpaca", path=path)


def export_chatml(examples, path=None, *, system=DEFAULT_SYSTEM) -> str:
    return export_jsonl(examples, "chatml", path=path, system=system)


def export_sharegpt(examples, path=None, *, system=DEFAULT_SYSTEM) -> str:
    return export_jsonl(examples, "sharegpt", path=path, system=system)


def load_jsonl(text_or_path: str | Path, fmt: str = "alpaca") -> list[InstructionExample]:
    """Inverse of export_jsonl (accepts JSONL text or a path to a file)."""
    if isinstance(text_or_path, Path) or (
            isinstance(text_or_path, str) and "\n" not in text_or_path
            and Path(text_or_path).exists()):
        text = Path(text_or_path).read_text(encoding="utf-8")
    else:
        text = str(text_or_path)
    examples = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if fmt == "alpaca":
            examples.append(InstructionExample(
                instruction=rec["instruction"], input=rec.get("input", ""),
                output=rec["output"]))
        elif fmt == "chatml":
            msgs = rec["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            asst = next(m["content"] for m in msgs if m["role"] == "assistant")
            examples.append(InstructionExample(instruction=user, output=asst))
        elif fmt == "sharegpt":
            convs = rec["conversations"]
            human = next(c["value"] for c in convs if c["from"] == "human")
            gpt = next(c["value"] for c in convs if c["from"] == "gpt")
            examples.append(InstructionExample(instruction=human, output=gpt))
        else:
            raise ValueError(f"unknown format {fmt!r}")
    return examples


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _shuffled(examples: Sequence[InstructionExample], seed: int,
              stratify: bool) -> list[InstructionExample]:
    rng = random.Random(seed)
    if not stratify:
        items = list(examples)
        rng.shuffle(items)
        return items
    by_task: dict[str, list[InstructionExample]] = defaultdict(list)
    for ex in examples:
        by_task[ex.task].append(ex)
    # Round-robin across tasks so any prefix keeps task proportions.
    for group in by_task.values():
        rng.shuffle(group)
    ordered: list[InstructionExample] = []
    queues = [by_task[t] for t in sorted(by_task)]
    while any(queues):
        for q in queues:
            if q:
                ordered.append(q.pop())
    return ordered


def train_val_split(examples: Sequence[InstructionExample], *,
                    val_ratio: float = 0.1, seed: int = 42,
                    stratify: bool = True
                    ) -> tuple[list[InstructionExample], list[InstructionExample]]:
    """Deterministic split; every task appears in val when it has >=2 items
    and val_ratio > 0 (stratified mode)."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    n = len(examples)
    n_val = int(round(n * val_ratio))
    if val_ratio > 0 and n >= 2:
        n_val = max(1, min(n_val, n - 1))
    ordered = _shuffled(examples, seed, stratify)
    # Take val from the tail of the round-robin order for task coverage;
    # simpler and still stratified: sample evenly spaced positions.
    if stratify and n_val:
        step = n / n_val
        val_idx = {int(i * step) for i in range(n_val)}
        # Fix collisions from int truncation.
        k = 0
        while len(val_idx) < n_val:
            if k not in val_idx:
                val_idx.add(k)
            k += 1
        val = [ordered[i] for i in sorted(val_idx)]
        train = [ex for i, ex in enumerate(ordered) if i not in val_idx]
        return train, val
    return ordered[n_val:], ordered[:n_val]


def train_val_test_split(examples: Sequence[InstructionExample], *,
                         val_ratio: float = 0.1, test_ratio: float = 0.1,
                         seed: int = 42, stratify: bool = True):
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1")
    train, rest = train_val_split(examples, val_ratio=val_ratio + test_ratio,
                                  seed=seed, stratify=stratify)
    if not rest:
        return train, [], []
    share = test_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) else 0.5
    val, test = train_val_split(rest, val_ratio=share, seed=seed + 1,
                                stratify=stratify)
    return train, val, test


# ---------------------------------------------------------------------------
# Statistics + dataset card
# ---------------------------------------------------------------------------

@dataclass
class DatasetStats:
    count: int
    tasks: dict
    sources: dict
    languages: dict
    output_words_mean: float
    output_words_median: float
    output_words_min: int
    output_words_max: int
    output_words_stdev: float
    instruction_words_mean: float
    arabic_ratio_mean: float
    total_output_words: int
    total_chars: int
    quality_mean: float | None = None
    quality_min: float | None = None
    flagged: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def dataset_stats(examples: Sequence[InstructionExample], *,
                  with_quality: bool = False) -> DatasetStats:
    if not examples:
        return DatasetStats(0, {}, {}, {}, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, 0, 0,
                            0.0 if with_quality else None,
                            0.0 if with_quality else None,
                            0 if with_quality else None)
    out_words = [len(word_tokens(ex.output)) for ex in examples]
    stats = DatasetStats(
        count=len(examples),
        tasks=dict(Counter(ex.task for ex in examples).most_common()),
        sources=dict(Counter(ex.source or "(unspecified)"
                             for ex in examples).most_common()),
        languages=dict(Counter(ex.language for ex in examples).most_common()),
        output_words_mean=round(statistics.fmean(out_words), 3),
        output_words_median=float(statistics.median(out_words)),
        output_words_min=min(out_words), output_words_max=max(out_words),
        output_words_stdev=round(statistics.pstdev(out_words), 3) if len(out_words) > 1 else 0.0,
        instruction_words_mean=round(statistics.fmean(
            len(word_tokens(ex.instruction)) for ex in examples), 3),
        arabic_ratio_mean=round(statistics.fmean(
            arabic_ratio(ex.output) for ex in examples), 4),
        total_output_words=sum(out_words),
        total_chars=sum(len(ex.full_text) for ex in examples),
    )
    if with_quality:
        scores = score_dataset(examples)
        stats.quality_mean = round(statistics.fmean(s.total for s in scores), 4)
        stats.quality_min = round(min(s.total for s in scores), 4)
        stats.flagged = sum(1 for s in scores if s.flags)
    return stats


def dataset_card(examples: Sequence[InstructionExample], *,
                 name: str = "Arabic Instruction Dataset",
                 description: str = "", license_name: str = "unspecified",
                 splits: Mapping[str, int] | None = None,
                 extra_notes: Sequence[str] = ()) -> str:
    """Render a Markdown dataset card with computed statistics."""
    stats = dataset_stats(examples, with_quality=True)
    lines = [f"# {name}", ""]
    if description:
        lines += [description, ""]
    lines += ["## Summary", "",
              f"- Examples: **{stats.count}**",
              f"- Total output words: {stats.total_output_words}",
              f"- Total characters (instruction+input+output): {stats.total_chars}",
              f"- Mean Arabic-script ratio of outputs: {stats.arabic_ratio_mean:.3f}",
              f"- Mean quality score: {stats.quality_mean} "
              f"(min {stats.quality_min}, flagged {stats.flagged})",
              f"- License: {license_name}", ""]
    if splits:
        lines += ["## Splits", "", "| Split | Examples |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in splits.items()]
        lines.append("")
    lines += ["## Tasks", "", "| Task | Examples | Share |", "|---|---|---|"]
    for task, count in stats.tasks.items():
        share = count / stats.count if stats.count else 0.0
        lines.append(f"| {task} | {count} | {share:.1%} |")
    lines += ["", "## Length (output words)", "",
              f"- Mean: {stats.output_words_mean}, median: {stats.output_words_median}, "
              f"min: {stats.output_words_min}, max: {stats.output_words_max}, "
              f"stdev: {stats.output_words_stdev}",
              f"- Mean instruction words: {stats.instruction_words_mean}", "",
              "## Sources", ""]
    lines += [f"- {src}: {count}" for src, count in stats.sources.items()] or ["- (none)"]
    lines += ["", "## Languages", ""]
    lines += [f"- {lang}: {count}" for lang, count in stats.languages.items()] or ["- (none)"]
    lines += ["", "## Construction", "",
              "Built with the Arabic AI research platform fine-tuning pipeline: "
              "templated Arabic instructions (QA / summarize / translate / "
              "dialect-convert), quality scoring (length, Arabic ratio, "
              "repetition, n-gram perplexity proxy), exact + near-duplicate "
              "removal, and n-gram decontamination against the evaluation set.", ""]
    if extra_notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in extra_notes] + [""]
    if examples:
        ex = examples[0]
        lines += ["## Example", "", "```json",
                  json.dumps(to_alpaca(ex), ensure_ascii=False, indent=2),
                  "```", ""]
    return "\n".join(lines)


def write_dataset_card(examples: Sequence[InstructionExample], path: str | Path,
                       **kwargs) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(dataset_card(examples, **kwargs), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# End-to-end pipeline convenience
# ---------------------------------------------------------------------------

def run_pipeline(examples: Sequence[InstructionExample], *,
                 eval_texts: Sequence[str] = (), min_score: float = 0.4,
                 val_ratio: float = 0.1, seed: int = 42) -> dict:
    """quality-filter -> dedupe -> decontaminate -> split; returns report dict
    with ``train``/``val`` example lists and per-stage counts."""
    kept, dropped_q = filter_by_quality(examples, min_score=min_score)
    deduped, dedupe_report = dedupe(kept)
    if eval_texts:
        clean, contaminated, decon_report = decontaminate(deduped, eval_texts)
    else:
        clean, contaminated, decon_report = deduped, [], {"contaminated": 0}
    train, val = train_val_split(clean, val_ratio=val_ratio, seed=seed)
    return {"train": train, "val": val,
            "input": len(examples), "dropped_quality": len(dropped_q),
            "dedupe": dedupe_report, "decontamination": decon_report,
            "train_count": len(train), "val_count": len(val)}
