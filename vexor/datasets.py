"""Deterministic dataset loaders, stratified samplers, prompt templates, and answer parsers."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

DEFAULT_SEED = 42

DATASET_TARGETS: dict[str, int] = {
    "mmlu_pro": 700,
    "arc_challenge": 500,
    "gsm8k": 300,
}

# Filler text used for Axis B neighbor-length perturbation (pure deterministic ASCII prose).
_FILLER_SENTENCE = (
    "In numerical linear algebra, floating-point addition is not strictly associative "
    "because intermediate rounding depends on reduction ordering and accumulation width. "
)


@dataclass(frozen=True, slots=True)
class DatasetItem:
    """Normalized evaluation item with deterministic prompt and SHA-256 digest."""

    dataset: str
    item_id: str
    prompt: str
    prompt_sha256: str
    gold_label: str
    choices: list[str] | None
    stratum: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize item to a JSON-compatible dictionary."""
        return asdict(self)


def sha256_text(text: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_filler_text(approx_chars: int) -> str:
    """Build deterministic filler prose of approximately `approx_chars` characters."""
    if approx_chars <= 0:
        return ""
    repeats = max(1, (approx_chars // len(_FILLER_SENTENCE)) + 1)
    return (_FILLER_SENTENCE * repeats)[:approx_chars].strip()


def format_mcq_prompt(question: str, option_texts: Sequence[str], option_labels: Sequence[str]) -> str:
    """Format a deterministic multiple-choice prompt constrained to a single letter."""
    if len(option_texts) != len(option_labels):
        raise ValueError(
            f"Mismatched option_texts ({len(option_texts)}) and option_labels ({len(option_labels)})"
        )
    lines = [f"Question: {question.strip()}", "Options:"]
    for label, text in zip(option_labels, option_texts, strict=True):
        lines.append(f"{label}. {str(text).strip()}")
    lines.append("Respond with only the single capital letter of the correct option.")
    lines.append("Answer:")
    return "\n".join(lines)


def format_gsm8k_prompt(question: str) -> str:
    """Format a deterministic GSM8K chain-of-thought prompt."""
    return (
        "Solve the math problem step by step. End with your final numerical answer "
        "on a new line formatted strictly as: #### <number>\n\n"
        f"Problem: {question.strip()}\n"
        "Solution:"
    )


def stratified_sample(
    rows: Sequence[dict[str, Any]],
    target_n: int,
    stratum_fn: Callable[[dict[str, Any]], str],
    *,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Deterministically sample `target_n` rows stratified by `stratum_fn`."""
    if target_n <= 0:
        return []
    if target_n >= len(rows):
        rng = random.Random(seed)
        copied = list(rows)
        rng.shuffle(copied)
        return copied

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[str(stratum_fn(row))].append(row)

    rng = random.Random(seed)
    sorted_keys = sorted(buckets.keys())
    for key in sorted_keys:
        rng.shuffle(buckets[key])

    total = len(rows)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0

    for key in sorted_keys:
        exact = (len(buckets[key]) * target_n) / total
        floor_val = min(len(buckets[key]), int(exact))
        allocations[key] = floor_val
        assigned += floor_val
        remainders.append((exact - floor_val, key))

    # Distribute remaining slots deterministically by largest remainder, breaking ties by key.
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    idx = 0
    while assigned < target_n and remainders:
        _, key = remainders[idx % len(remainders)]
        if allocations[key] < len(buckets[key]):
            allocations[key] += 1
            assigned += 1
        idx += 1
        if idx > len(remainders) * 4 and assigned < target_n:
            for k in sorted_keys:
                if allocations[k] < len(buckets[k]):
                    allocations[k] += 1
                    assigned += 1
                    if assigned >= target_n:
                        break

    selected: list[dict[str, Any]] = []
    for key in sorted_keys:
        selected.extend(buckets[key][: allocations[key]])

    rng.shuffle(selected)
    return selected


def _normalize_arc_label(label: str) -> str:
    mapping = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    cleaned = str(label).strip().upper()
    return mapping.get(cleaned, cleaned)


def build_mmlu_pro_items(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = DATASET_TARGETS["mmlu_pro"],
    seed: int = DEFAULT_SEED,
) -> list[DatasetItem]:
    """Convert raw MMLU-Pro rows into stratified DatasetItem instances."""
    sampled = stratified_sample(
        rows,
        target_n=target_n,
        stratum_fn=lambda r: str(r.get("category", "unknown")),
        seed=seed,
    )
    items: list[DatasetItem] = []
    for idx, row in enumerate(sampled):
        options = list(row["options"])
        labels = [chr(ord("A") + i) for i in range(len(options))]
        gold = str(row["answer"]).strip().upper()
        if gold not in labels:
            raise ValueError(f"Invalid MMLU-Pro gold label {gold!r} for options {labels}")
        prompt = format_mcq_prompt(str(row["question"]), options, labels)
        raw_id = row.get("question_id", idx)
        items.append(
            DatasetItem(
                dataset="mmlu_pro",
                item_id=f"mmlu_pro:{raw_id}",
                prompt=prompt,
                prompt_sha256=sha256_text(prompt),
                gold_label=gold,
                choices=labels,
                stratum=str(row.get("category", "unknown")),
            )
        )
    return items


def build_arc_challenge_items(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = DATASET_TARGETS["arc_challenge"],
    seed: int = DEFAULT_SEED,
) -> list[DatasetItem]:
    """Convert raw ARC-Challenge rows into stratified DatasetItem instances."""
    sampled = stratified_sample(
        rows,
        target_n=target_n,
        stratum_fn=lambda r: f"choices_{len(r['choices']['text'])}",
        seed=seed,
    )
    items: list[DatasetItem] = []
    for idx, row in enumerate(sampled):
        choice_texts = [str(t) for t in row["choices"]["text"]]
        choice_labels = [_normalize_arc_label(lbl) for lbl in row["choices"]["label"]]
        gold = _normalize_arc_label(str(row["answerKey"]))
        if gold not in choice_labels:
            raise ValueError(f"Invalid ARC gold label {gold!r} for labels {choice_labels}")
        prompt = format_mcq_prompt(str(row["question"]), choice_texts, choice_labels)
        raw_id = row.get("id", idx)
        items.append(
            DatasetItem(
                dataset="arc_challenge",
                item_id=f"arc_challenge:{raw_id}",
                prompt=prompt,
                prompt_sha256=sha256_text(prompt),
                gold_label=gold,
                choices=choice_labels,
                stratum=f"choices_{len(choice_texts)}",
            )
        )
    return items


def _gsm8k_length_stratum(row: dict[str, Any]) -> str:
    steps = str(row.get("answer", "")).count("\n")
    if steps <= 2:
        return "short"
    if steps <= 5:
        return "medium"
    return "long"


def build_gsm8k_items(
    rows: Sequence[dict[str, Any]],
    *,
    target_n: int = DATASET_TARGETS["gsm8k"],
    seed: int = DEFAULT_SEED,
) -> list[DatasetItem]:
    """Convert raw GSM8K rows into stratified DatasetItem instances."""
    indexed_rows = [{**dict(row), "_orig_idx": i} for i, row in enumerate(rows)]
    sampled = stratified_sample(
        indexed_rows,
        target_n=target_n,
        stratum_fn=_gsm8k_length_stratum,
        seed=seed,
    )
    items: list[DatasetItem] = []
    for row in sampled:
        gold = extract_gsm8k_answer(str(row["answer"]))
        if gold is None:
            raise ValueError(f"Could not parse GSM8K gold answer from: {row['answer']!r}")
        prompt = format_gsm8k_prompt(str(row["question"]))
        orig_idx = row["_orig_idx"]
        items.append(
            DatasetItem(
                dataset="gsm8k",
                item_id=f"gsm8k:{orig_idx:05d}",
                prompt=prompt,
                prompt_sha256=sha256_text(prompt),
                gold_label=gold,
                choices=None,
                stratum=_gsm8k_length_stratum(row),
            )
        )
    return items


def load_benchmark_dataset(
    name: str,
    *,
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
) -> list[DatasetItem]:
    """Load and deterministically sample a supported benchmark from HuggingFace Datasets."""
    from datasets import load_dataset

    normalized = name.strip().lower()
    if normalized not in DATASET_TARGETS:
        raise ValueError(
            f"Unsupported dataset {name!r}; expected one of {sorted(DATASET_TARGETS.keys())}"
        )

    target_n = DATASET_TARGETS[normalized] if limit is None else min(limit, DATASET_TARGETS[normalized])
    if limit is not None and limit > DATASET_TARGETS[normalized]:
        target_n = limit

    if normalized == "mmlu_pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        items = build_mmlu_pro_items(list(ds), target_n=DATASET_TARGETS["mmlu_pro"], seed=seed)
    elif normalized == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        items = build_arc_challenge_items(
            list(ds), target_n=DATASET_TARGETS["arc_challenge"], seed=seed
        )
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        items = build_gsm8k_items(list(ds), target_n=DATASET_TARGETS["gsm8k"], seed=seed)

    if limit is not None:
        return items[:limit]
    return items[:target_n]


def build_prompt_manifest(items: Sequence[DatasetItem]) -> dict[str, Any]:
    """Create a deterministic SHA-256 manifest mapping item_id -> prompt metadata."""
    entries = [
        {
            "item_id": item.item_id,
            "dataset": item.dataset,
            "prompt_sha256": item.prompt_sha256,
            "gold_label": item.gold_label,
        }
        for item in items
    ]
    combined = "\n".join(f"{e['item_id']}:{e['prompt_sha256']}" for e in entries)
    return {
        "count": len(entries),
        "manifest_sha256": sha256_text(combined),
        "items": entries,
    }


def save_prompt_manifest(items: Sequence[DatasetItem], path: str | Path) -> dict[str, Any]:
    """Write the prompt SHA-256 manifest to disk and return it."""
    manifest = build_prompt_manifest(items)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    return manifest


def verify_prompt_manifest(items: Sequence[DatasetItem], path: str | Path) -> None:
    """Assert that `items` exactly match the saved SHA-256 prompt manifest."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        saved = json.load(handle)
    current = build_prompt_manifest(items)
    if saved["manifest_sha256"] != current["manifest_sha256"]:
        raise ValueError(
            f"Prompt manifest mismatch against {target}: "
            f"{saved['manifest_sha256']} != {current['manifest_sha256']}"
        )


_HASH_ANSWER_RE = re.compile(r"####\s*([^\n\r#]+)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")


def normalize_numeric_answer(raw: str) -> str | None:
    """Normalize a numeric string (commas, currency, trailing zeros) for exact matching."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    # Strip trailing sentence punctuation and surrounding currency/percent/parens.
    cleaned = cleaned.strip(" \t\r\n.,;:!?()[]{}\"'`$")
    cleaned = cleaned.replace("$", "").replace(",", "").replace(" ", "")
    match = _NUMBER_RE.search(cleaned)
    if not match:
        return None
    token = match.group(0)
    try:
        dec = Decimal(token)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    # Normalize -0 to 0 and remove redundant trailing fractional zeros.
    if dec == 0:
        return "0"
    normalized = format(dec.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer using `#### <number>` with final-number fallback."""
    if not text:
        return None

    hash_matches = _HASH_ANSWER_RE.findall(text)
    for candidate in reversed(hash_matches):
        parsed = normalize_numeric_answer(candidate)
        if parsed is not None:
            return parsed

    boxed_matches = _BOXED_RE.findall(text)
    for candidate in reversed(boxed_matches):
        parsed = normalize_numeric_answer(candidate)
        if parsed is not None:
            return parsed

    all_numbers = _NUMBER_RE.findall(text)
    if all_numbers:
        return normalize_numeric_answer(all_numbers[-1])
    return None


def extract_mcq_answer(text: str, valid_labels: Sequence[str]) -> str | None:
    """Extract a single MCQ option letter from model output text."""
    if not text:
        return None
    valid = {lbl.strip().upper() for lbl in valid_labels}
    stripped = text.strip().upper()
    if stripped in valid:
        return stripped

    patterns = [
        r"^(?:ANSWER\s*:\s*)?[\(\[]?([A-Z])[\)\].:\s]*$",
        r"(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)\s*[\(\[]?([A-Z])[\)\]]?",
        r"^[\(\[]?([A-Z])[\)\].:\s]",
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped)
        if match and match.group(1) in valid:
            return match.group(1)
    return None
