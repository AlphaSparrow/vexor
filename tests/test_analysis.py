"""Exact-known-answer unit tests for Vexor statistical differential analysis."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from vexor.analysis import (
    compare_traces,
    compute_cohens_kappa,
    compute_top1_logit_l1,
    compute_top20_symmetric_kl,
    exact_mcnemar_p,
    first_divergence_index,
)
from vexor.schema import TraceRecord, write_trace_records


def _make_record(
    *,
    run_id: str,
    item_id: str,
    pred_label: str,
    gold_label: str = "A",
    prompt_sha256: str = "abc123",
    top20_ids: list[int] | None = None,
    top20_logits: list[float] | None = None,
    logit_margin: float = 1.0,
    option_logit_margin: float | None = None,
    generated_token_ids: list[int] | None = None,
    dataset: str = "mmlu_pro",
) -> TraceRecord:
    ids = top20_ids if top20_ids is not None else [10, 11, 12]
    vals = top20_logits if top20_logits is not None else [5.0, 5.0 - logit_margin, 1.0]
    return TraceRecord(
        run_id=run_id,
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        backend="hf",
        kernel="eager",
        dtype="float16",
        batch_size=1,
        neighbor_regime="none",
        dataset=dataset,
        item_id=item_id,
        prompt_sha256=prompt_sha256,
        prompt_len_tokens=32,
        pred_label=pred_label,
        gold_label=gold_label,
        is_correct=(pred_label == gold_label),
        top20_token_ids=ids,
        top20_logits=vals,
        logit_margin=logit_margin,
        option_logit_margin=option_logit_margin,
        generated_token_ids=generated_token_ids,
        wall_ms=10.0,
        peak_vram_mb=2000.0,
    )


def test_exact_mcnemar_known_p_value() -> None:
    # 6 items where A is right and B is wrong, 0 vice versa -> 2 * (0.5 ** 6) = 0.03125.
    correct_a = [True] * 6 + [True, False]
    correct_b = [False] * 6 + [True, False]
    b, c, p = exact_mcnemar_p(correct_a, correct_b)
    assert b == 6
    assert c == 0
    assert math.isclose(p, 0.03125, rel_tol=1e-9)

    # Zero discordant pairs -> p = 1.0.
    assert exact_mcnemar_p([True, False], [True, False]) == (0, 0, 1.0)


def test_cohens_kappa_known_value() -> None:
    # Balanced 2-class confusion: [[4, 1], [1, 4]] -> po=0.8, pe=0.5, kappa=0.6.
    labels_a = ["A"] * 5 + ["B"] * 5
    labels_b = ["A"] * 4 + ["B"] + ["A"] + ["B"] * 4
    kappa = compute_cohens_kappa(labels_a, labels_b)
    assert math.isclose(kappa, 0.6, rel_tol=1e-9)

    assert math.isclose(compute_cohens_kappa(["A", "B"], ["A", "B"]), 1.0, rel_tol=1e-9)


def test_logit_l1_and_symmetric_kl() -> None:
    rec_a = _make_record(
        run_id="a",
        item_id="1",
        pred_label="A",
        top20_ids=[1, 2, 3],
        top20_logits=[4.0, 2.0, 0.0],
    )
    rec_b_same = _make_record(
        run_id="b",
        item_id="1",
        pred_label="A",
        top20_ids=[1, 2, 3],
        top20_logits=[4.0, 2.0, 0.0],
    )
    assert compute_top1_logit_l1(rec_a, rec_b_same) == 0.0
    assert math.isclose(compute_top20_symmetric_kl(rec_a, rec_b_same), 0.0, abs_tol=1e-12)

    rec_b_shifted = _make_record(
        run_id="b",
        item_id="1",
        pred_label="B",
        top20_ids=[2, 1, 3],
        top20_logits=[4.5, 3.25, 0.0],
    )
    # Token 1 in A has logit 4.0; in B token 1 is at index 1 with logit 3.25 -> |4.0 - 3.25| = 0.75.
    assert math.isclose(compute_top1_logit_l1(rec_a, rec_b_shifted), 0.75, rel_tol=1e-9)
    kl_ab = compute_top20_symmetric_kl(rec_a, rec_b_shifted)
    kl_ba = compute_top20_symmetric_kl(rec_b_shifted, rec_a)
    assert kl_ab > 0.0
    assert math.isclose(kl_ab, kl_ba, rel_tol=1e-9)


def test_first_divergence_index() -> None:
    assert first_divergence_index([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence_index([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence_index([1, 2], [1, 2, 3]) == 2


def test_compare_traces_end_to_end_and_sha_check(tmp_path: Path) -> None:
    # Construct 8 items spanning all 4 margin buckets plus GSM8K cascades.
    recs_a = [
        # Margin bucket [0, 0.05): 2 items, 1 flip
        _make_record(run_id="rA", item_id="m1", pred_label="A", gold_label="A", logit_margin=0.01, top20_logits=[5.0, 4.99, 1.0]),
        _make_record(run_id="rA", item_id="m2", pred_label="B", gold_label="B", logit_margin=0.04, top20_logits=[5.0, 4.96, 1.0]),
        # Margin bucket [0.05, 0.2): 2 items, 1 flip
        _make_record(run_id="rA", item_id="m3", pred_label="A", gold_label="A", logit_margin=0.10, top20_logits=[5.0, 4.90, 1.0]),
        _make_record(run_id="rA", item_id="m4", pred_label="C", gold_label="A", logit_margin=0.15, top20_logits=[5.0, 4.85, 1.0]),
        # Margin bucket [0.2, 0.5): 1 item, 0 flips
        _make_record(run_id="rA", item_id="m5", pred_label="D", gold_label="D", logit_margin=0.35, top20_logits=[5.0, 4.65, 1.0]),
        # Margin bucket [0.5, inf): 3 GSM8K items
        _make_record(run_id="rA", item_id="g1", dataset="gsm8k", pred_label="42", gold_label="42", logit_margin=1.2, top20_logits=[5.0, 3.8, 1.0], generated_token_ids=[10, 20, 30]),
        _make_record(run_id="rA", item_id="g2", dataset="gsm8k", pred_label="15", gold_label="15", logit_margin=1.5, top20_logits=[5.0, 3.5, 1.0], generated_token_ids=[10, 21, 31, 41]),
        _make_record(run_id="rA", item_id="g3", dataset="gsm8k", pred_label="7", gold_label="7", logit_margin=2.0, top20_logits=[5.0, 3.0, 1.0], generated_token_ids=[10, 22, 32]),
    ]
    recs_b = [
        _make_record(run_id="rB", item_id="m1", pred_label="B", gold_label="A", logit_margin=0.02, top20_logits=[5.1, 5.08, 1.0]),  # flip
        _make_record(run_id="rB", item_id="m2", pred_label="B", gold_label="B", logit_margin=0.04, top20_logits=[5.0, 4.96, 1.0]),
        _make_record(run_id="rB", item_id="m3", pred_label="D", gold_label="A", logit_margin=0.11, top20_logits=[5.2, 5.09, 1.0]),  # flip
        _make_record(run_id="rB", item_id="m4", pred_label="C", gold_label="A", logit_margin=0.15, top20_logits=[5.0, 4.85, 1.0]),
        _make_record(run_id="rB", item_id="m5", pred_label="D", gold_label="D", logit_margin=0.35, top20_logits=[5.0, 4.65, 1.0]),
        # g1: identical trajectory
        _make_record(run_id="rB", item_id="g1", dataset="gsm8k", pred_label="42", gold_label="42", logit_margin=1.2, top20_logits=[5.0, 3.8, 1.0], generated_token_ids=[10, 20, 30]),
        # g2: trajectory_only (diverges at t*=2, same answer 15)
        _make_record(run_id="rB", item_id="g2", dataset="gsm8k", pred_label="15", gold_label="15", logit_margin=1.5, top20_logits=[5.0, 3.5, 1.0], generated_token_ids=[10, 21, 99, 41]),
        # g3: answer_flip (diverges at t*=1, different answer 8)
        _make_record(run_id="rB", item_id="g3", dataset="gsm8k", pred_label="8", gold_label="7", logit_margin=2.0, top20_logits=[5.0, 3.0, 1.0], generated_token_ids=[10, 88, 32]),
    ]

    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    write_trace_records(path_a, recs_a)
    write_trace_records(path_b, recs_b)

    res = compare_traces(path_a, path_b, n_bootstrap=1000, seed=42)
    assert res.n_items == 8
    assert res.n_flips == 3  # m1, m3, g3
    assert math.isclose(res.flip_rate_pct, 37.5, rel_tol=1e-9)
    assert 0.0 <= res.flip_ci_low_pct <= res.flip_rate_pct <= res.flip_ci_high_pct <= 100.0
    assert math.isclose(res.accuracy_a_pct, 87.5, rel_tol=1e-9)  # 7/8
    assert math.isclose(res.accuracy_b_pct, 50.0, rel_tol=1e-9)  # 4/8
    assert res.mcnemar_b == 3
    assert res.mcnemar_c == 0
    assert math.isclose(res.mcnemar_p_value, 0.25, rel_tol=1e-9)

    buckets = {b.label: b for b in res.margin_buckets}
    assert buckets["[0, 0.05)"].count == 2 and buckets["[0, 0.05)"].flips == 1
    assert buckets["[0.05, 0.2)"].count == 2 and buckets["[0.05, 0.2)"].flips == 1
    assert buckets["[0.2, 0.5)"].count == 1 and buckets["[0.2, 0.5)"].flips == 0
    assert buckets["[0.5, inf)"].count == 3 and buckets["[0.5, inf)"].flips == 1

    assert res.gsm8k_total_pairs == 3
    assert res.gsm8k_divergent_pairs == 2
    assert res.gsm8k_trajectory_only == 1
    assert res.gsm8k_answer_flip == 1
    by_item = {c.item_id: c for c in res.gsm8k_cascades}
    assert by_item["g2"].t_star == 2 and by_item["g2"].classification == "trajectory_only"
    assert by_item["g3"].t_star == 1 and by_item["g3"].classification == "answer_flip"

    # Prompt SHA-256 mismatch must raise ValueError.
    recs_bad = list(recs_b)
    recs_bad[0] = _make_record(run_id="rB", item_id="m1", pred_label="B", prompt_sha256="mismatch")
    path_bad = tmp_path / "bad.jsonl"
    write_trace_records(path_bad, recs_bad)
    with pytest.raises(ValueError, match="prompt_sha256 mismatch"):
        compare_traces(path_a, path_bad)
