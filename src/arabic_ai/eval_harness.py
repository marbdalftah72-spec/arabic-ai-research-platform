"""LLM evaluation harness for Arabic benchmark tasks.

Pure Python standard library only.

What it does
------------
Loads Arabic benchmark items (``data/eval_tasks.jsonl``) spanning five
task families -- multiple choice, extractive/open QA, summarisation,
translation (ar<->en) and dialect identification/conversion -- runs any
model adapter over them, scores every answer with the metrics in
:mod:`arabic_ai.metrics`, and produces aggregate reports, leaderboards
(Markdown + JSON) and pairwise run comparisons with paired-bootstrap
significance.

Model adapters
--------------
``CallableAdapter``
    Wraps any ``prompt -> str`` (or ``prompt -> ModelResponse``) callable:
    a local model, a notebook function, another library's client.
``MockAdapter``
    Deterministic offline models for tests, CI and demos: an oracle
    (returns gold -- ceiling check), a seeded random MCQ guesser, a
    first-choice baseline, a keyword-overlap heuristic, a noisy oracle
    (gold corrupted with probability p) and an echo baseline.  Mock runs
    exercise the whole pipeline with zero network and zero cost.
``HTTPAdapter``
    OpenAI-compatible chat-completions client over ``urllib``.  The API
    key is read from an environment variable (never from code or data
    files); ``stub=True`` (or a missing key with ``allow_stub=True``)
    returns canned responses so the wiring can be tested offline.  A
    ``transport`` callable can be injected for unit tests.

Scoring summary (per task family)
---------------------------------
* mcq / dialect-classify : accuracy of extracted choice letter.
* qa                     : exact match + token F1 (+ faithfulness when a
  context passage is present).
* summarization          : ROUGE-1/2/L, chrF, faithfulness vs source.
* translation            : BLEU, chrF, token F1.
* dialect-convert        : token F1 + chrF against the MSA reference.

Every item also records latency, estimated tokens and dollar cost, and
an optional model confidence (parsed from the reply or supplied by the
adapter) feeding ECE/Brier calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

try:  # package import (src on sys.path) and direct-module import both work
    from arabic_ai import metrics
except ImportError:  # pragma: no cover - exercised only in flat layouts
    import metrics  # type: ignore[no-redef]

__all__ = [
    "CallableAdapter",
    "EvalConfig",
    "EvalItem",
    "HTTPAdapter",
    "ItemResult",
    "LeaderboardEntry",
    "MockAdapter",
    "ModelAdapter",
    "ModelResponse",
    "RunComparison",
    "RunResult",
    "TaskType",
    "build_leaderboard",
    "build_prompt",
    "compare_runs",
    "dataset_stats",
    "extract_choice",
    "extract_confidence",
    "filter_items",
    "leaderboard_json",
    "leaderboard_markdown",
    "load_items",
    "main",
    "make_mock",
    "run_eval",
    "run_leaderboard",
    "sample_items",
    "save_items",
    "score_item",
    "validate_items",
]

CHOICE_LETTERS = ("A", "B", "C", "D", "E", "F")
ARABIC_CHOICE_LETTERS = ("أ", "ب", "ج", "د", "ه", "و")
_ARABIC_TO_LATIN = dict(zip(ARABIC_CHOICE_LETTERS, CHOICE_LETTERS))
_ARABIC_TO_LATIN.update({"ا": "A"})  # bare alef used for أ in casual replies


class TaskType(str, Enum):
    """Benchmark task families."""

    MCQ = "mcq"
    QA = "qa"
    SUMMARIZATION = "summarization"
    TRANSLATION = "translation"
    DIALECT = "dialect"

    @classmethod
    def coerce(cls, value: str | "TaskType") -> "TaskType":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            raise ValueError(
                f"unknown task type {value!r}; expected one of "
                f"{[t.value for t in cls]}"
            ) from None


# ---------------------------------------------------------------------------
# Benchmark items
# ---------------------------------------------------------------------------


@dataclass
class EvalItem:
    """One benchmark item.

    ``gold`` is the reference answer: a choice letter (``"B"``) for MCQ /
    dialect-classify, free text otherwise.  ``choices`` is required for
    MCQ-style items.  ``context`` carries the passage for QA /
    summarisation (also the faithfulness source).  ``meta`` holds
    dialect, difficulty, domain, direction, subtype, source, ...
    """

    id: str
    task: TaskType
    prompt: str
    gold: str
    choices: list[str] = field(default_factory=list)
    context: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.task = TaskType.coerce(self.task)
        self.validate()

    # -- convenience views over meta -------------------------------------
    @property
    def dialect(self) -> str:
        return str(self.meta.get("dialect", "msa"))

    @property
    def difficulty(self) -> str:
        return str(self.meta.get("difficulty", "medium"))

    @property
    def domain(self) -> str:
        return str(self.meta.get("domain", "general"))

    @property
    def subtype(self) -> str:
        return str(self.meta.get("subtype", ""))

    @property
    def is_choice(self) -> bool:
        """True when the answer is a choice letter (MCQ, dialect classify)."""
        return self.task is TaskType.MCQ or (
            self.task is TaskType.DIALECT and self.subtype == "classify"
        )

    def validate(self) -> None:
        if not self.id or not str(self.id).strip():
            raise ValueError("EvalItem.id must be non-empty")
        if not self.prompt or not str(self.prompt).strip():
            raise ValueError(f"item {self.id}: prompt must be non-empty")
        if self.gold is None or str(self.gold).strip() == "":
            raise ValueError(f"item {self.id}: gold must be non-empty")
        if self.is_choice:
            if len(self.choices) < 2:
                raise ValueError(f"item {self.id}: choice items need >=2 choices")
            gold = str(self.gold).strip().upper()
            gold = _ARABIC_TO_LATIN.get(str(self.gold).strip(), gold)
            if gold not in CHOICE_LETTERS[: len(self.choices)]:
                raise ValueError(
                    f"item {self.id}: gold {self.gold!r} is not a valid choice "
                    f"letter for {len(self.choices)} choices"
                )
            self.gold = gold
        if self.task is TaskType.SUMMARIZATION and not self.context.strip():
            raise ValueError(f"item {self.id}: summarization needs a context passage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task.value,
            "prompt": self.prompt,
            "gold": self.gold,
            "choices": self.choices,
            "context": self.context,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "EvalItem":
        return cls(
            id=str(row["id"]),
            task=TaskType.coerce(row["task"]),
            prompt=str(row["prompt"]),
            gold=str(row["gold"]),
            choices=[str(c) for c in row.get("choices", [])],
            context=str(row.get("context", "")),
            meta=dict(row.get("meta", {})),
        )


def load_items(path: str | Path) -> list[EvalItem]:
    """Load benchmark items from a JSONL file (one object per line)."""
    items: list[EvalItem] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                items.append(EvalItem.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid item: {exc}") from exc
    validate_items(items)
    return items


def save_items(items: Sequence[EvalItem], path: str | Path) -> Path:
    """Write items as JSONL (UTF-8, Arabic unescaped)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    return out


def validate_items(items: Sequence[EvalItem]) -> None:
    """Dataset-level checks: unique ids, unique prompts per task."""
    ids = [item.id for item in items]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        raise ValueError(f"duplicate item ids: {dupes}")
    prompts = [
        (item.task.value, metrics.normalize_arabic(item.prompt),
         metrics.normalize_arabic(item.context))
        for item in items
    ]
    dup_prompts = [p for p, c in Counter(prompts).items() if c > 1]
    if dup_prompts:
        raise ValueError(f"duplicate prompts within a task: {len(dup_prompts)}")


def filter_items(
    items: Sequence[EvalItem],
    *,
    tasks: Iterable[str | TaskType] | None = None,
    dialects: Iterable[str] | None = None,
    difficulties: Iterable[str] | None = None,
    domains: Iterable[str] | None = None,
    subtypes: Iterable[str] | None = None,
) -> list[EvalItem]:
    """Filter items by task/dialect/difficulty/domain/subtype."""
    task_set = {TaskType.coerce(t) for t in tasks} if tasks else None
    dialect_set = set(dialects) if dialects else None
    diff_set = set(difficulties) if difficulties else None
    domain_set = set(domains) if domains else None
    subtype_set = set(subtypes) if subtypes else None
    out = []
    for item in items:
        if task_set and item.task not in task_set:
            continue
        if dialect_set and item.dialect not in dialect_set:
            continue
        if diff_set and item.difficulty not in diff_set:
            continue
        if domain_set and item.domain not in domain_set:
            continue
        if subtype_set and item.subtype not in subtype_set:
            continue
        out.append(item)
    return out


def sample_items(
    items: Sequence[EvalItem], n: int, *, seed: int = 42, stratified: bool = True
) -> list[EvalItem]:
    """Sample ``n`` items, stratified by task when possible (seeded)."""
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    if not stratified:
        return rng.sample(list(items), n)
    by_task: dict[TaskType, list[EvalItem]] = defaultdict(list)
    for item in items:
        by_task[item.task].append(item)
    picked: list[EvalItem] = []
    # Proportional allocation, at least one per represented task.
    for task, group in sorted(by_task.items(), key=lambda kv: kv[0].value):
        share = max(1, round(n * len(group) / len(items)))
        picked.extend(rng.sample(group, min(share, len(group))))
    rng.shuffle(picked)
    if len(picked) > n:
        picked = picked[:n]
    elif len(picked) < n:
        rest = [i for i in items if i not in picked]
        picked.extend(rng.sample(rest, n - len(picked)))
    return picked


def dataset_stats(items: Sequence[EvalItem]) -> dict[str, Any]:
    """Counts by task/dialect/difficulty/domain + gold-letter balance."""
    return {
        "n_items": len(items),
        "by_task": dict(Counter(i.task.value for i in items)),
        "by_dialect": dict(Counter(i.dialect for i in items)),
        "by_difficulty": dict(Counter(i.difficulty for i in items)),
        "by_domain": dict(Counter(i.domain for i in items)),
        "gold_letters": dict(Counter(i.gold for i in items if i.is_choice)),
        "with_context": sum(1 for i in items if i.context.strip()),
    }


# ---------------------------------------------------------------------------
# Prompt construction and answer extraction
# ---------------------------------------------------------------------------

_INSTRUCTIONS = {
    TaskType.MCQ: "اختر الإجابة الصحيحة. أجب بحرف الاختيار فقط (أ، ب، ج، أو د).",
    TaskType.QA: "أجب عن السؤال إجابة قصيرة ودقيقة بالعربية.",
    TaskType.SUMMARIZATION: "لخّص النص التالي في جملة أو جملتين بالعربية دون إضافة معلومات من خارجه.",
    TaskType.DIALECT: "أجب بالعربية الفصحى.",
}


def build_prompt(item: EvalItem, *, ask_confidence: bool = False) -> str:
    """Render the model-facing prompt for an item (Arabic instructions)."""
    lines: list[str] = []
    if item.task is TaskType.TRANSLATION:
        direction = item.meta.get("direction", "ar-en")
        if direction == "ar-en":
            lines.append("Translate the following Arabic text into English. "
                         "Output only the translation.")
        else:
            lines.append("ترجم النص الإنجليزي التالي إلى العربية. أخرج الترجمة فقط.")
    elif item.task is TaskType.DIALECT and item.subtype == "classify":
        lines.append("حدد لهجة النص التالي. أجب بحرف الاختيار فقط (أ، ب، ج، أو د).")
    elif item.task is TaskType.DIALECT and item.subtype == "convert":
        lines.append("حوّل الجملة التالية من اللهجة العامية إلى العربية الفصحى مع الحفاظ على المعنى.")
    else:
        lines.append(_INSTRUCTIONS[item.task])
    if item.context.strip():
        lines.append(f"\nالنص:\n{item.context.strip()}")
    lines.append(f"\n{item.prompt.strip()}")
    if item.choices:
        for letter, choice in zip(ARABIC_CHOICE_LETTERS, item.choices):
            lines.append(f"{letter}) {choice}")
    if ask_confidence:
        lines.append("\nوفي سطر أخير اكتب: الثقة: <رقم بين 0 و1>")
    return "\n".join(lines)


_CHOICE_PATTERNS = (
    re.compile(r"(?:الإجابة|الجواب|الاختيار|answer)\s*[:：]?\s*\(?([A-Fأبجدهو])\)?", re.I),
    re.compile(r"^\s*\(?([A-Fأبجدهو])\)\s*[-.:]?\s", re.I),
    re.compile(r"^\s*\(?([A-Fأبجدهو])\)?\s*$", re.I),
)


def extract_choice(reply: str, item: EvalItem | None = None) -> str | None:
    """Extract a choice letter (``A``-``F``) from a free-form reply.

    Handles Latin and Arabic letters, ``الإجابة: ب`` phrasing, a bare
    letter, and -- as a fallback -- a reply that exactly matches one of
    the choice texts (models often answer with the text, not the letter).
    """
    if not reply:
        return None
    text = str(reply).strip()
    for pattern in _CHOICE_PATTERNS:
        match = pattern.search(text)
        if match:
            letter = match.group(1).upper()
            return _ARABIC_TO_LATIN.get(match.group(1), letter)
    if item is not None and item.choices:
        norm_reply = metrics.normalize_arabic(text, strip_punctuation=True)
        for idx, choice in enumerate(item.choices):
            if metrics.normalize_arabic(choice, strip_punctuation=True) == norm_reply:
                return CHOICE_LETTERS[idx]
        # Choice text appearing verbatim inside a longer reply: only trust
        # it when exactly one choice appears (otherwise ambiguous).
        hits = [
            idx for idx, choice in enumerate(item.choices)
            if metrics.normalize_arabic(choice, strip_punctuation=True)
            and metrics.normalize_arabic(choice, strip_punctuation=True) in norm_reply
        ]
        if len(hits) == 1:
            return CHOICE_LETTERS[hits[0]]
    return None


_CONFIDENCE_RE = re.compile(
    r"(?:الثقة|confidence)\s*[:：]?\s*(0?\.\d+|1(?:\.0+)?|\d{1,3}\s*%)", re.I
)


def extract_confidence(reply: str) -> float | None:
    """Parse a self-reported confidence (``الثقة: 0.8`` / ``confidence: 80%``)."""
    if not reply:
        return None
    match = _CONFIDENCE_RE.search(str(reply))
    if not match:
        return None
    raw = match.group(1).replace("%", "").strip()
    value = float(raw)
    if "%" in match.group(1) or value > 1.0:
        value /= 100.0
    return min(1.0, max(0.0, value))


def strip_confidence_line(reply: str) -> str:
    """Remove a trailing confidence line so it does not pollute scoring."""
    return _CONFIDENCE_RE.sub("", str(reply or "")).strip(" \n-")


# ---------------------------------------------------------------------------
# Model adapters
# ---------------------------------------------------------------------------


@dataclass
class ModelResponse:
    """One model reply plus accounting metadata."""

    text: str
    confidence: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float | None = None
    raw: Any = None


class ModelAdapter(Protocol):
    """Anything with a ``name`` and ``generate(prompt, item)``."""

    name: str

    def generate(self, prompt: str, item: EvalItem | None = None) -> ModelResponse:
        ...


class CallableAdapter:
    """Adapt a plain callable: ``fn(prompt)`` or ``fn(prompt, item)``."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        price_per_1k_prompt: float = 0.0,
        price_per_1k_completion: float = 0.0,
    ) -> None:
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "callable")
        self.price_per_1k_prompt = price_per_1k_prompt
        self.price_per_1k_completion = price_per_1k_completion

    def generate(self, prompt: str, item: EvalItem | None = None) -> ModelResponse:
        try:
            result = self.fn(prompt, item)
        except TypeError:
            result = self.fn(prompt)
        if isinstance(result, ModelResponse):
            return result
        if isinstance(result, Mapping):
            return ModelResponse(
                text=str(result.get("text", "")),
                confidence=result.get("confidence"),
                prompt_tokens=result.get("prompt_tokens"),
                completion_tokens=result.get("completion_tokens"),
            )
        return ModelResponse(text=str(result))


class MockAdapter:
    """Deterministic offline mock models (tests, CI, demos, ceilings).

    Strategies
    ----------
    ``oracle``       returns gold (choice letter or reference text).
    ``noisy_oracle`` gold with probability ``1-noise``, else a wrong /
                     degraded answer; confidence tracks correctness, so
                     calibration metrics are meaningful.
    ``random``       seeded random choice letter / generic Arabic filler.
    ``first``        always choice A / a fixed filler sentence.
    ``keyword``      picks the choice sharing most tokens with the
                     prompt+context; for free text, echoes key context
                     sentences (a crude extractive baseline).
    ``echo``         repeats the prompt's last line (floor baseline).
    """

    STRATEGIES = ("oracle", "noisy_oracle", "random", "first", "keyword", "echo")

    def __init__(
        self,
        strategy: str = "noisy_oracle",
        *,
        name: str | None = None,
        seed: int = 42,
        noise: float = 0.25,
        latency_ms: float = 5.0,
        price_per_1k_prompt: float = 0.0,
        price_per_1k_completion: float = 0.0,
    ) -> None:
        if strategy not in self.STRATEGIES:
            raise ValueError(f"unknown mock strategy {strategy!r}; {self.STRATEGIES}")
        self.strategy = strategy
        self.name = name or f"mock-{strategy}"
        self.seed = seed
        self.noise = noise
        self.latency_ms = latency_ms
        self.price_per_1k_prompt = price_per_1k_prompt
        self.price_per_1k_completion = price_per_1k_completion
        self.calls = 0

    def _rng(self, item: EvalItem | None, prompt: str) -> random.Random:
        # Per-item seeded RNG: results do not depend on run order/parallelism.
        key = f"{self.seed}:{self.strategy}:{(item.id if item else prompt)}"
        return random.Random(hashlib.sha256(key.encode()).hexdigest())

    def generate(self, prompt: str, item: EvalItem | None = None) -> ModelResponse:
        self.calls += 1
        rng = self._rng(item, prompt)
        text, confidence = self._answer(prompt, item, rng)
        return ModelResponse(
            text=text,
            confidence=confidence,
            prompt_tokens=metrics.estimate_tokens(prompt),
            completion_tokens=metrics.estimate_tokens(text),
            latency_ms=self.latency_ms * (0.5 + rng.random()),
        )

    def _answer(
        self, prompt: str, item: EvalItem | None, rng: random.Random
    ) -> tuple[str, float]:
        if item is None:  # prompt-only use: cannot know gold
            return "لا أعرف الإجابة.", 0.3
        if self.strategy == "oracle":
            return self._gold_text(item), 0.95
        if self.strategy == "first":
            return (CHOICE_LETTERS[0] if item.is_choice else "الإجابة غير معروفة."), 0.4
        if self.strategy == "echo":
            last = [ln for ln in prompt.splitlines() if ln.strip()][-1]
            return last, 0.2
        if self.strategy == "random":
            if item.is_choice:
                return rng.choice(CHOICE_LETTERS[: len(item.choices)]), 0.25
            return rng.choice(
                ["هذا موضوع مهم يحتاج إلى دراسة.", "الإجابة تعتمد على السياق.",
                 "لا تتوفر معلومات كافية."]
            ), 0.3
        if self.strategy == "keyword":
            return self._keyword_answer(item), 0.55
        # noisy_oracle
        if rng.random() >= self.noise:
            return self._gold_text(item), round(0.7 + 0.3 * rng.random(), 3)
        return self._wrong_text(item, rng), round(0.4 + 0.4 * rng.random(), 3)

    @staticmethod
    def _gold_text(item: EvalItem) -> str:
        if item.is_choice:
            idx = CHOICE_LETTERS.index(item.gold)
            return f"{ARABIC_CHOICE_LETTERS[idx]}) {item.choices[idx]}"
        return item.gold

    def _wrong_text(self, item: EvalItem, rng: random.Random) -> str:
        if item.is_choice:
            wrong = [c for c in CHOICE_LETTERS[: len(item.choices)] if c != item.gold]
            letter = rng.choice(wrong)
            return f"{ARABIC_CHOICE_LETTERS[CHOICE_LETTERS.index(letter)]}) " \
                   f"{item.choices[CHOICE_LETTERS.index(letter)]}"
        if item.task is TaskType.SUMMARIZATION and item.context:
            # Degraded summary: first context sentence + an invented claim.
            first = metrics.split_sentences(item.context)[:1]
            return " ".join(first + ["وقد حدث ذلك عام 1900 في مدينة بعيدة."])
        words = metrics.tokenize(item.gold)
        if len(words) > 3:  # drop half the content words
            kept = [w for i, w in enumerate(words) if i % 2 == 0]
            return " ".join(kept)
        return "إجابة مختلفة تماما عن المطلوب."

    @staticmethod
    def _keyword_answer(item: EvalItem) -> str:
        haystack = set(metrics.tokenize(item.prompt + " " + item.context))
        if item.is_choice:
            scored = [
                (len(haystack & set(metrics.tokenize(choice))), idx)
                for idx, choice in enumerate(item.choices)
            ]
            best = max(scored)[1]
            return f"{ARABIC_CHOICE_LETTERS[best]}) {item.choices[best]}"
        if item.context:  # extractive: two sentences most overlapping prompt
            prompt_tokens = set(metrics.tokenize(item.prompt))
            sentences = metrics.split_sentences(item.context)
            ranked = sorted(
                sentences,
                key=lambda s: len(prompt_tokens & set(metrics.tokenize(s))),
                reverse=True,
            )
            return " ".join(ranked[:2]) if ranked else item.context[:200]
        return "لا أعرف الإجابة."


def make_mock(spec: str, **kwargs: Any) -> MockAdapter:
    """``make_mock("noisy_oracle:0.2")`` -- CLI-friendly mock construction."""
    strategy, _, arg = spec.partition(":")
    if arg:
        kwargs.setdefault("noise", float(arg))
    return MockAdapter(strategy.strip(), **kwargs)


class HTTPAdapter:
    """OpenAI-compatible chat-completions adapter (stdlib ``urllib``).

    The key comes from ``api_key_env`` (default ``ARABIC_AI_API_KEY``,
    falling back to ``OPENAI_API_KEY``) -- never hard-code keys.  With
    ``stub=True`` no network call is made and a canned reply is returned,
    which keeps CI offline; ``transport`` injection allows unit-testing
    request/response handling.  Endpoint/model are configurable for any
    OpenAI-compatible provider.
    """

    def __init__(
        self,
        *,
        name: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "ARABIC_AI_API_KEY",
        stub: bool = False,
        stub_reply: str = "أ) إجابة تجريبية (stub)",
        timeout: float = 60.0,
        temperature: float = 0.0,
        max_tokens: int = 512,
        price_per_1k_prompt: float = 0.0,
        price_per_1k_completion: float = 0.0,
        transport: Callable[[str, dict, dict], dict] | None = None,
    ) -> None:
        self.model = model
        self.name = name or f"http-{model}"
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.stub = stub
        self.stub_reply = stub_reply
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.price_per_1k_prompt = price_per_1k_prompt
        self.price_per_1k_completion = price_per_1k_completion
        self.transport = transport

    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or os.environ.get("OPENAI_API_KEY")

    def build_payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {"role": "system",
                 "content": "أنت مساعد عربي دقيق. أجب بإيجاز وبدقة."},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def generate(self, prompt: str, item: EvalItem | None = None) -> ModelResponse:
        if self.stub:
            return ModelResponse(
                text=self.stub_reply, confidence=0.5,
                prompt_tokens=metrics.estimate_tokens(prompt),
                completion_tokens=metrics.estimate_tokens(self.stub_reply),
                latency_ms=1.0, raw={"stub": True},
            )
        key = self.api_key()
        if not key:
            raise RuntimeError(
                f"no API key: set ${self.api_key_env} (or OPENAI_API_KEY), "
                "or construct HTTPAdapter(stub=True) for offline runs"
            )
        url = f"{self.base_url}/chat/completions"
        payload = self.build_payload(prompt)
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {key}"}
        started = time.perf_counter()
        if self.transport is not None:
            data = self.transport(url, payload, headers)
        else:  # pragma: no cover - real network path, tested via transport
            request = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers=headers, method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
        latency = (time.perf_counter() - started) * 1000.0
        return self.parse_response(data, latency_ms=latency)

    @staticmethod
    def parse_response(data: Mapping[str, Any], *, latency_ms: float | None = None) -> ModelResponse:
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected chat-completions response: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        return ModelResponse(
            text=str(text),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
            raw=dict(data),
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


@dataclass
class ItemResult:
    """Scored outcome for one item under one model."""

    item_id: str
    task: str
    reply: str
    scores: dict[str, float] = field(default_factory=dict)
    primary: float = 0.0          # headline score for this item, 0..1
    correct: bool = False         # primary >= threshold (see score_item)
    confidence: float | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Primary-score correctness thresholds per family (for accuracy/ECE/McNemar).
_CORRECT_THRESHOLD = {
    TaskType.MCQ: 1.0,
    TaskType.QA: 0.5,            # token-F1 >= .5 counts as answered
    TaskType.SUMMARIZATION: 0.3,  # ROUGE-L F1
    TaskType.TRANSLATION: 0.3,    # chrF
    TaskType.DIALECT: 0.5,
}


def score_item(item: EvalItem, reply: str) -> tuple[dict[str, float], float]:
    """Score one reply; returns (metric dict, primary score 0..1)."""
    clean = strip_confidence_line(reply)
    scores: dict[str, float] = {}
    if item.is_choice:
        predicted = extract_choice(clean, item)
        scores["accuracy"] = 1.0 if predicted == item.gold else 0.0
        scores["parse_rate"] = 1.0 if predicted is not None else 0.0
        primary = scores["accuracy"]
    elif item.task is TaskType.QA:
        scores["exact_match"] = metrics.exact_match(clean, item.gold)
        scores["token_f1"] = metrics.token_f1(clean, item.gold)
        scores["char_f1"] = metrics.char_f1(clean, item.gold)
        primary = scores["token_f1"]
    elif item.task is TaskType.SUMMARIZATION:
        scores["rouge1_f1"] = metrics.rouge_n(clean, item.gold, 1)["f1"]
        scores["rouge2_f1"] = metrics.rouge_n(clean, item.gold, 2)["f1"]
        scores["rougeL_f1"] = metrics.rouge_l(clean, item.gold)["f1"]
        scores["chrf"] = metrics.chr_f(clean, item.gold)
        scores["token_f1"] = metrics.token_f1(clean, item.gold)
        primary = scores["rougeL_f1"]
    elif item.task is TaskType.TRANSLATION:
        scores["bleu"] = metrics.sentence_bleu(clean, item.gold)
        scores["chrf"] = metrics.chr_f(clean, item.gold)
        scores["token_f1"] = metrics.token_f1(clean, item.gold)
        scores["exact_match"] = metrics.exact_match(clean, item.gold)
        primary = scores["chrf"]
    elif item.task is TaskType.DIALECT:  # convert to MSA
        scores["token_f1"] = metrics.token_f1(clean, item.gold)
        scores["chrf"] = metrics.chr_f(clean, item.gold)
        scores["exact_match"] = metrics.exact_match(clean, item.gold)
        primary = scores["token_f1"]
    else:  # pragma: no cover - TaskType is closed
        primary = 0.0
    # Faithfulness whenever there is a source passage to check against.
    if item.context.strip() and item.task in (TaskType.QA, TaskType.SUMMARIZATION):
        report = metrics.hallucination_report(clean, item.context)
        scores["faithfulness"] = report.faithfulness
        scores["unsupported_rate"] = report.unsupported_rate
    return scores, primary


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class EvalConfig:
    """Run configuration."""

    ask_confidence: bool = False
    max_workers: int = 1
    retries: int = 0
    retry_delay_s: float = 0.0
    seed: int = 42
    bootstrap_resamples: int = 2000


@dataclass
class RunResult:
    """All item results for one model, plus aggregate views."""

    model: str
    results: list[ItemResult] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def primary_scores(self) -> list[float]:
        return [r.primary for r in self.results]

    @property
    def overall(self) -> float:
        return metrics.mean(self.primary_scores)

    @property
    def accuracy(self) -> float:
        """Fraction of items at/above their family correctness threshold."""
        return metrics.mean([1.0 if r.correct else 0.0 for r in self.results])

    @property
    def errors(self) -> list[ItemResult]:
        return [r for r in self.results if r.error]

    def by_task(self) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[ItemResult]] = defaultdict(list)
        for r in self.results:
            grouped[r.task].append(r)
        return {task: _aggregate(rows) for task, rows in sorted(grouped.items())}

    def by_meta(self, key: str) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[ItemResult]] = defaultdict(list)
        for r in self.results:
            grouped[str(r.meta.get(key, "?"))].append(r)
        return {k: _aggregate(rows) for k, rows in sorted(grouped.items())}

    def calibration(self, *, n_bins: int = 10) -> dict[str, Any]:
        pairs = [(r.confidence, r.correct) for r in self.results
                 if r.confidence is not None]
        if not pairs:
            return {"n": 0, "ece": None, "mce": None, "brier": None, "bins": []}
        confs = [c for c, _ in pairs]
        correct = [ok for _, ok in pairs]
        return {
            "n": len(pairs),
            "ece": metrics.expected_calibration_error(confs, correct, n_bins=n_bins),
            "mce": metrics.maximum_calibration_error(confs, correct, n_bins=n_bins),
            "brier": metrics.brier_score(confs, correct),
            "mean_confidence": metrics.mean(confs),
            "bins": [b.to_dict() for b in
                     metrics.reliability_bins(confs, correct, n_bins=n_bins)],
        }

    def summary(self, *, bootstrap_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
        latencies = [r.latency_ms for r in self.results]
        ci = metrics.bootstrap_ci(
            self.primary_scores, n_resamples=bootstrap_resamples, seed=seed)
        return {
            "model": self.model,
            "n_items": self.n,
            "n_errors": len(self.errors),
            "overall_primary": round(self.overall, 4),
            "overall_ci95": [round(ci.lower, 4), round(ci.upper, 4)],
            "accuracy": round(self.accuracy, 4),
            "by_task": {t: {k: round(v, 4) for k, v in agg.items()}
                        for t, agg in self.by_task().items()},
            "by_dialect": {d: round(a["primary"], 4)
                           for d, a in self.by_meta("dialect").items()},
            "by_difficulty": {d: round(a["primary"], 4)
                              for d, a in self.by_meta("difficulty").items()},
            "metrics": {k: round(v, 4) for k, v in
                        metrics.aggregate_metric_dicts(
                            [r.scores for r in self.results]).items()},
            "calibration": self.calibration(),
            "latency_ms": {k: round(v, 2)
                           for k, v in metrics.latency_stats(latencies).items()},
            "prompt_tokens": sum(r.prompt_tokens for r in self.results),
            "completion_tokens": sum(r.completion_tokens for r in self.results),
            "total_cost_usd": round(sum(r.cost_usd for r in self.results), 6),
        }

    def to_dict(self, *, include_items: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"model": self.model, "config": self.config,
                               "summary": self.summary()}
        if include_items:
            out["items"] = [r.to_dict() for r in self.results]
        return out

    def save_json(self, path: str | Path, *, include_items: bool = True) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(include_items=include_items),
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out


def _aggregate(rows: Sequence[ItemResult]) -> dict[str, float]:
    agg = metrics.aggregate_metric_dicts([r.scores for r in rows])
    agg["primary"] = metrics.mean([r.primary for r in rows])
    agg["accuracy"] = metrics.mean([1.0 if r.correct else 0.0 for r in rows])
    agg["n"] = float(len(rows))
    return agg


def _run_one(
    adapter: ModelAdapter, item: EvalItem, config: EvalConfig
) -> ItemResult:
    prompt = build_prompt(item, ask_confidence=config.ask_confidence)
    last_error = ""
    response: ModelResponse | None = None
    started = time.perf_counter()
    for attempt in range(config.retries + 1):
        try:
            response = adapter.generate(prompt, item)
            last_error = ""
            break
        except Exception as exc:  # adapter failure must not kill the run
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < config.retries and config.retry_delay_s:
                time.sleep(config.retry_delay_s)
    wall_ms = (time.perf_counter() - started) * 1000.0
    meta = {"dialect": item.dialect, "difficulty": item.difficulty,
            "domain": item.domain, "subtype": item.subtype}
    if response is None:
        return ItemResult(item_id=item.id, task=item.task.value, reply="",
                          latency_ms=wall_ms, error=last_error, meta=meta)
    scores, primary = score_item(item, response.text)
    confidence = response.confidence
    if confidence is None:
        confidence = extract_confidence(response.text)
    prompt_tokens = response.prompt_tokens or metrics.estimate_tokens(prompt)
    completion_tokens = response.completion_tokens or metrics.estimate_tokens(response.text)
    cost = metrics.cost_usd(
        prompt_tokens, completion_tokens,
        price_per_1k_prompt=getattr(adapter, "price_per_1k_prompt", 0.0),
        price_per_1k_completion=getattr(adapter, "price_per_1k_completion", 0.0),
    )
    return ItemResult(
        item_id=item.id, task=item.task.value, reply=response.text,
        scores=scores, primary=primary,
        correct=primary >= _CORRECT_THRESHOLD[item.task],
        confidence=confidence,
        latency_ms=response.latency_ms if response.latency_ms is not None else wall_ms,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        cost_usd=cost, meta=meta,
    )


def run_eval(
    adapter: ModelAdapter,
    items: Sequence[EvalItem],
    config: EvalConfig | None = None,
) -> RunResult:
    """Run one adapter over items (optionally threaded; order preserved)."""
    config = config or EvalConfig()
    if config.max_workers and config.max_workers > 1:
        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            results = list(pool.map(lambda it: _run_one(adapter, it, config), items))
    else:
        results = [_run_one(adapter, item, config) for item in items]
    return RunResult(model=adapter.name, results=results, config=asdict(config))


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------


@dataclass
class LeaderboardEntry:
    rank: int
    model: str
    overall: float
    ci_lower: float
    ci_upper: float
    accuracy: float
    by_task: dict[str, float]
    ece: float | None
    latency_p50_ms: float
    latency_p95_ms: float
    total_cost_usd: float
    n_items: int
    n_errors: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_leaderboard(
    runs: Sequence[RunResult], *, bootstrap_resamples: int = 2000, seed: int = 42
) -> list[LeaderboardEntry]:
    """Rank runs by overall primary score (desc), with bootstrap CIs."""
    entries: list[LeaderboardEntry] = []
    for run in runs:
        summary = run.summary(bootstrap_resamples=bootstrap_resamples, seed=seed)
        entries.append(LeaderboardEntry(
            rank=0, model=run.model, overall=run.overall,
            ci_lower=summary["overall_ci95"][0], ci_upper=summary["overall_ci95"][1],
            accuracy=run.accuracy,
            by_task={t: agg["primary"] for t, agg in run.by_task().items()},
            ece=summary["calibration"]["ece"],
            latency_p50_ms=summary["latency_ms"]["p50"],
            latency_p95_ms=summary["latency_ms"]["p95"],
            total_cost_usd=summary["total_cost_usd"],
            n_items=run.n, n_errors=len(run.errors),
        ))
    entries.sort(key=lambda e: (-e.overall, e.model))
    for idx, entry in enumerate(entries, 1):
        entry.rank = idx
    return entries


def leaderboard_markdown(entries: Sequence[LeaderboardEntry]) -> str:
    """Render a leaderboard as a GitHub-flavoured Markdown table."""
    tasks = sorted({t for e in entries for t in e.by_task})
    header = ["#", "Model", "Overall", "95% CI", "Acc"] + tasks + \
             ["ECE", "p50 ms", "p95 ms", "Cost $", "Errors"]
    lines = [
        "# Arabic LLM Evaluation Leaderboard",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for e in entries:
        row = [
            str(e.rank), e.model, f"{e.overall:.3f}",
            f"[{e.ci_lower:.3f}, {e.ci_upper:.3f}]", f"{e.accuracy:.3f}",
        ]
        row += [f"{e.by_task.get(t, float('nan')):.3f}" if t in e.by_task else "-"
                for t in tasks]
        row += [
            f"{e.ece:.3f}" if e.ece is not None else "-",
            f"{e.latency_p50_ms:.0f}", f"{e.latency_p95_ms:.0f}",
            f"{e.total_cost_usd:.4f}", str(e.n_errors),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "_Overall = mean primary score (MCQ accuracy, QA/dialect token-F1, "
        "summarisation ROUGE-L, translation chrF). CI = percentile bootstrap "
        "over items. ECE = expected calibration error (lower is better)._",
    ]
    return "\n".join(lines) + "\n"


def leaderboard_json(entries: Sequence[LeaderboardEntry]) -> str:
    """Render a leaderboard as JSON."""
    return json.dumps(
        {"leaderboard": [e.to_dict() for e in entries]},
        ensure_ascii=False, indent=2,
    )


def run_leaderboard(
    adapters: Sequence[ModelAdapter],
    items: Sequence[EvalItem],
    config: EvalConfig | None = None,
) -> tuple[list[RunResult], list[LeaderboardEntry]]:
    """Run several adapters over the same items and rank them."""
    runs = [run_eval(adapter, items, config) for adapter in adapters]
    return runs, build_leaderboard(runs)


# ---------------------------------------------------------------------------
# Run comparison
# ---------------------------------------------------------------------------


@dataclass
class RunComparison:
    """Pairwise comparison of two runs over shared items."""

    model_a: str
    model_b: str
    n_shared: int
    overall_a: float
    overall_b: float
    mean_diff: float               # A - B on shared items
    ci_lower: float
    ci_upper: float
    significant: bool
    wins_a: int
    wins_b: int
    ties: int
    mcnemar: dict[str, float]
    by_task_diff: dict[str, float]  # A - B primary per task
    regressions: list[str]          # item ids where B beats A by > margin
    improvements: list[str]         # item ids where A beats B by > margin

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def markdown(self) -> str:
        verdict = (
            "significant" if self.significant else "not significant (CI covers 0)"
        )
        lines = [
            f"## {self.model_a} vs {self.model_b}",
            "",
            f"- Shared items: {self.n_shared}",
            f"- Overall: {self.model_a} {self.overall_a:.3f} vs "
            f"{self.model_b} {self.overall_b:.3f}",
            f"- Mean diff (A-B): {self.mean_diff:+.3f} "
            f"95% CI [{self.ci_lower:+.3f}, {self.ci_upper:+.3f}] -- {verdict}",
            f"- Wins: A {self.wins_a} / B {self.wins_b} / ties {self.ties}",
            f"- McNemar: b={self.mcnemar['b']:.0f} c={self.mcnemar['c']:.0f} "
            f"p={self.mcnemar['p_value']:.4f}",
            "- Per-task diff (A-B): " + ", ".join(
                f"{t} {d:+.3f}" for t, d in sorted(self.by_task_diff.items())),
            f"- Regressions (>{0.3:.1f} drop): {len(self.regressions)} "
            f"{self.regressions[:10]}",
            f"- Improvements: {len(self.improvements)} {self.improvements[:10]}",
        ]
        return "\n".join(lines) + "\n"


def compare_runs(
    run_a: RunResult,
    run_b: RunResult,
    *,
    margin: float = 0.3,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> RunComparison:
    """Compare two runs on their shared item ids (paired statistics)."""
    a_by_id = {r.item_id: r for r in run_a.results}
    b_by_id = {r.item_id: r for r in run_b.results}
    shared = sorted(set(a_by_id) & set(b_by_id))
    if not shared:
        raise ValueError("runs share no item ids; cannot compare")
    scores_a = [a_by_id[i].primary for i in shared]
    scores_b = [b_by_id[i].primary for i in shared]
    diff = metrics.paired_bootstrap_diff(
        scores_a, scores_b, n_resamples=bootstrap_resamples, seed=seed)
    by_task: dict[str, list[float]] = defaultdict(list)
    for i in shared:
        by_task[a_by_id[i].task].append(a_by_id[i].primary - b_by_id[i].primary)
    return RunComparison(
        model_a=run_a.model, model_b=run_b.model, n_shared=len(shared),
        overall_a=metrics.mean(scores_a), overall_b=metrics.mean(scores_b),
        mean_diff=float(diff["mean_diff"]),
        ci_lower=float(diff["lower"]), ci_upper=float(diff["upper"]),
        significant=bool(diff["significant"]),
        wins_a=sum(1 for a, b in zip(scores_a, scores_b) if a > b),
        wins_b=sum(1 for a, b in zip(scores_a, scores_b) if b > a),
        ties=sum(1 for a, b in zip(scores_a, scores_b) if a == b),
        mcnemar=metrics.mcnemar_test(
            [a_by_id[i].correct for i in shared],
            [b_by_id[i].correct for i in shared]),
        by_task_diff={t: metrics.mean(d) for t, d in sorted(by_task.items())},
        regressions=[i for i in shared
                     if b_by_id[i].primary - a_by_id[i].primary > margin],
        improvements=[i for i in shared
                      if a_by_id[i].primary - b_by_id[i].primary > margin],
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "eval_tasks.jsonl"


def _adapter_from_spec(spec: str) -> ModelAdapter:
    """``mock:noisy_oracle:0.2`` | ``http:model-name`` | ``http-stub:model``."""
    kind, _, rest = spec.partition(":")
    if kind == "mock":
        return make_mock(rest or "noisy_oracle")
    if kind == "http":
        return HTTPAdapter(model=rest or "gpt-4o-mini")
    if kind == "http-stub":
        return HTTPAdapter(model=rest or "stub-model", stub=True)
    raise ValueError(f"unknown adapter spec {spec!r} "
                     "(use mock:<strategy>, http:<model>, http-stub:<model>)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="arabic_ai.eval_harness",
        description="Run Arabic LLM benchmark items against mock/HTTP models.")
    parser.add_argument("--data", default=str(_DEFAULT_DATA),
                        help="JSONL benchmark file")
    parser.add_argument("--models", nargs="+",
                        default=["mock:oracle", "mock:noisy_oracle:0.25",
                                 "mock:keyword", "mock:random"],
                        help="adapter specs, e.g. mock:oracle http:gpt-4o-mini")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="restrict to task families")
    parser.add_argument("--limit", type=int, default=None,
                        help="stratified sample of N items")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ask-confidence", action="store_true")
    parser.add_argument("--out-dir", default=None,
                        help="write leaderboard.md/.json + per-model JSON here")
    parser.add_argument("--stats-only", action="store_true",
                        help="print dataset stats and exit")
    args = parser.parse_args(argv)

    items = load_items(args.data)
    if args.stats_only:
        print(json.dumps(dataset_stats(items), ensure_ascii=False, indent=2))
        return 0
    if args.tasks:
        items = filter_items(items, tasks=args.tasks)
    if args.limit:
        items = sample_items(items, args.limit, seed=args.seed)
    if not items:
        print("no items selected", file=sys.stderr)
        return 2

    adapters = [_adapter_from_spec(spec) for spec in args.models]
    config = EvalConfig(ask_confidence=args.ask_confidence,
                        max_workers=args.workers, seed=args.seed)
    runs, entries = run_leaderboard(adapters, items, config)
    print(leaderboard_markdown(entries))
    if len(runs) >= 2:
        print(compare_runs(runs[0], runs[1]).markdown())
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "leaderboard.md").write_text(
            leaderboard_markdown(entries), encoding="utf-8")
        (out / "leaderboard.json").write_text(
            leaderboard_json(entries), encoding="utf-8")
        for run in runs:
            safe = re.sub(r"[^\w.-]+", "_", run.model)
            run.save_json(out / f"run_{safe}.json")
        print(f"wrote leaderboard + {len(runs)} run files to {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
