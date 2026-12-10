"""Unit tests for deterministic dataset sampling, prompt hashing, and answer parsers."""

from __future__ import annotations

from pathlib import Path

import pytest

from vexor.datasets import (
    build_arc_challenge_items,
    build_gsm8k_items,
    build_mmlu_pro_items,
    extract_gsm8k_answer,
    extract_mcq_answer,
    make_filler_text,
    normalize_numeric_answer,
    save_prompt_manifest,
    stratified_sample,
    verify_prompt_manifest,
)


def _sample_mmlu_rows() -> list[dict]:
    categories = ["math", "physics", "law", "biology"]
    rows = []
    for i in range(40):
        rows.append(
            {
                "question_id": 1000 + i,
                "question": f"MMLU-Pro sample question {i}?",
                "options": [f"opt_{j}" for j in range(10)],
                "answer": chr(ord("A") + (i % 10)),
                "category": categories[i % len(categories)],
            }
        )
    return rows


def _sample_arc_rows() -> list[dict]:
    rows = []
    for i in range(20):
        use_numeric = i % 2 == 0
        labels = ["1", "2", "3", "4"] if use_numeric else ["A", "B", "C", "D"]
        ans = labels[i % 4]
        rows.append(
            {
                "id": f"arc_{i}",
                "question": f"ARC question {i}?",
                "choices": {"text": ["w", "x", "y", "z"], "label": labels},
                "answerKey": ans,
            }
        )
    return rows


def _sample_gsm8k_rows() -> list[dict]:
    rows = []
    for i in range(24):
        steps = "\n".join(f"Step {k}" for k in range((i % 7) + 1))
        rows.append(
            {
                "question": f"Alice has {i + 2} apples and buys {i + 3} more.",
                "answer": f"{steps}\n#### {(i + 2) + (i + 3)}",
            }
        )
    return rows


def test_stratified_sample_preserves_strata_and_is_deterministic() -> None:
    rows = _sample_mmlu_rows()
    s1 = stratified_sample(rows, target_n=16, stratum_fn=lambda r: r["category"], seed=42)
    s2 = stratified_sample(rows, target_n=16, stratum_fn=lambda r: r["category"], seed=42)
    assert [r["question_id"] for r in s1] == [r["question_id"] for r in s2]
    assert len(s1) == 16

    counts: dict[str, int] = {}
    for row in s1:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    assert counts == {"biology": 4, "law": 4, "math": 4, "physics": 4}


def test_prompt_sha256_determinism_and_manifest(tmp_path: Path) -> None:
    mmlu_a = build_mmlu_pro_items(_sample_mmlu_rows(), target_n=12, seed=42)
    mmlu_b = build_mmlu_pro_items(_sample_mmlu_rows(), target_n=12, seed=42)
    assert [x.prompt_sha256 for x in mmlu_a] == [x.prompt_sha256 for x in mmlu_b]
    assert [x.item_id for x in mmlu_a] == [x.item_id for x in mmlu_b]

    arc_items = build_arc_challenge_items(_sample_arc_rows(), target_n=10, seed=42)
    assert all(item.gold_label in {"A", "B", "C", "D"} for item in arc_items)

    gsm_items = build_gsm8k_items(_sample_gsm8k_rows(), target_n=9, seed=42)
    assert len(gsm_items) == 9
    assert all(item.choices is None for item in gsm_items)

    all_items = mmlu_a + arc_items + gsm_items
    manifest_path = tmp_path / "manifest.json"
    manifest = save_prompt_manifest(all_items, manifest_path)
    assert manifest["count"] == len(all_items)
    verify_prompt_manifest(all_items, manifest_path)

    tampered = list(all_items)
    first = tampered[0]
    tampered[0] = type(first)(
        dataset=first.dataset,
        item_id=first.item_id,
        prompt=first.prompt + " ",
        prompt_sha256="0" * 64,
        gold_label=first.gold_label,
        choices=first.choices,
        stratum=first.stratum,
    )
    with pytest.raises(ValueError, match="Prompt manifest mismatch"):
        verify_prompt_manifest(tampered, manifest_path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We compute 6 * 7 = 42.\n#### 42", "42"),
        ("Total cost is $1,250.00.\n#### $1,250.00", "1250"),
        ("First #### 10, wait no actually #### -3.50", "-3.5"),
        ("Therefore the answer is \\boxed{1,024}.", "1024"),
        ("Without hash tag, the final number is 89.", "89"),
        ("Result equals 0.000", "0"),
        ("No numbers appear here at all.", None),
        ("", None),
    ],
)
def test_extract_gsm8k_answer_edge_cases(text: str, expected: str | None) -> None:
    assert extract_gsm8k_answer(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  $4,200.50 ", "4200.5"),
        ("-0", "0"),
        ("100.00", "100"),
        ("abc", None),
    ],
)
def test_normalize_numeric_answer(raw: str, expected: str | None) -> None:
    assert normalize_numeric_answer(raw) == expected


@pytest.mark.parametrize(
    ("text", "valid", "expected"),
    [
        ("B", ["A", "B", "C", "D"], "B"),
        ("  (c) ", ["A", "B", "C", "D"], "C"),
        ("Answer: D.", ["A", "B", "C", "D"], "D"),
        ("H", ["A", "B", "C", "D"], None),
        ("", ["A", "B", "C", "D"], None),
    ],
)
def test_extract_mcq_answer(text: str, valid: list[str], expected: str | None) -> None:
    assert extract_mcq_answer(text, valid) == expected


def test_make_filler_text_determinism() -> None:
    f1 = make_filler_text(120)
    f2 = make_filler_text(120)
    assert f1 == f2
    assert len(f1) <= 120
    assert make_filler_text(0) == ""
