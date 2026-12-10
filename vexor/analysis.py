"""Differential statistical analysis engine for Vexor execution traces."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from vexor.schema import TraceRecord, read_run_meta, read_trace_records

logger = logging.getLogger("vexor.analysis")

MARGIN_BUCKETS: tuple[tuple[str, float, float | None], ...] = (
    ("[0, 0.05)", 0.0, 0.05),
    ("[0.05, 0.2)", 0.05, 0.2),
    ("[0.2, 0.5)", 0.2, 0.5),
    ("[0.5, inf)", 0.5, None),
)


@dataclass(slots=True)
class MarginBucketStat:
    """Flip statistics inside a baseline logit-margin bucket."""

    label: str
    low: float
    high: float | None
    count: int
    flips: int
    flip_rate_pct: float
    ci_low_pct: float
    ci_high_pct: float


@dataclass(slots=True)
class CascadeEvent:
    """Single GSM8K token-trajectory divergence event."""

    item_id: str
    t_star: int
    classification: str  # "trajectory_only" | "answer_flip"
    pred_label_a: str
    pred_label_b: str
    gold_label: str
    len_a: int
    len_b: int


@dataclass(slots=True)
class PairwiseComparison:
    """Full differential metrics comparing baseline trace A vs candidate trace B."""

    label: str
    run_id_a: str
    run_id_b: str
    path_a: str
    path_b: str
    n_items: int
    n_flips: int
    flip_rate_pct: float
    flip_ci_low_pct: float
    flip_ci_high_pct: float
    accuracy_a_pct: float
    accuracy_b_pct: float
    accuracy_delta_pct: float
    mcnemar_b: int
    mcnemar_c: int
    mcnemar_p_value: float
    cohens_kappa: float
    logit_l1_mean: float
    logit_l1_median: float
    logit_l1_p95: float
    logit_l1_p99: float
    sym_kl_mean: float
    sym_kl_median: float
    sym_kl_p95: float
    sym_kl_p99: float
    margin_buckets: list[MarginBucketStat]
    gsm8k_total_pairs: int
    gsm8k_divergent_pairs: int
    gsm8k_trajectory_only: int
    gsm8k_answer_flip: int
    gsm8k_cascades: list[CascadeEvent]
    top1_logit_l1_values: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison to a JSON-compatible dictionary."""
        return asdict(self)


def wilson_ci_pct(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute 95% Wilson score binomial confidence interval in percentage [0, 100]."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def paired_bootstrap_flip_ci(
    flips: Sequence[int],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute 1,000-sample paired bootstrap 95% CI for flip rate (%)."""
    n = len(flips)
    if n == 0:
        return 0.0, 0.0
    arr = np.asarray(flips, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_rates = arr[idx].mean(axis=1) * 100.0
    low, high = np.percentile(boot_rates, [2.5, 97.5])
    return float(low), float(high)


def exact_mcnemar_p(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> tuple[int, int, float]:
    """Compute two-sided exact McNemar's test p-value via exact binomial test."""
    if len(correct_a) != len(correct_b):
        raise ValueError("Aligned correctness sequences must have identical length.")
    n_10 = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if a and not b)
    n_01 = sum(1 for a, b in zip(correct_a, correct_b, strict=True) if not a and b)
    discordant = n_10 + n_01
    if discordant == 0:
        return n_10, n_01, 1.0
    res = binomtest(min(n_10, n_01), discordant, 0.5, alternative="two-sided")
    return n_10, n_01, float(res.pvalue)


def compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa between two categorical prediction lists."""
    n = len(labels_a)
    if n == 0:
        return 0.0
    if len(labels_b) != n:
        raise ValueError("Prediction sequences must have identical length.")

    po = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    all_cats = set(counts_a.keys()) | set(counts_b.keys())
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in all_cats)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-12) else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_top1_logit_l1(rec_a: TraceRecord, rec_b: TraceRecord) -> float:
    """Compute top-1 logit L1 drift |l_A - l_B| anchored on A's top-1 token when present in B."""
    if not rec_a.top20_logits or not rec_b.top20_logits:
        return 0.0
    tok_a = rec_a.top20_token_ids[0]
    logit_a = float(rec_a.top20_logits[0])
    if tok_a in rec_b.top20_token_ids:
        idx_b = rec_b.top20_token_ids.index(tok_a)
        logit_b = float(rec_b.top20_logits[idx_b])
    else:
        logit_b = float(rec_b.top20_logits[0])
    return float(abs(logit_a - logit_b))


def compute_top20_symmetric_kl(rec_a: TraceRecord, rec_b: TraceRecord) -> float:
    """Compute 0.5 * (KL(P||Q) + KL(Q||P)) over the union of top-20 token support."""
    if not rec_a.top20_token_ids or not rec_b.top20_token_ids:
        return 0.0

    map_a = dict(zip(rec_a.top20_token_ids, rec_a.top20_logits, strict=True))
    map_b = dict(zip(rec_b.top20_token_ids, rec_b.top20_logits, strict=True))
    union_tokens = list(dict.fromkeys(list(map_a.keys()) + list(map_b.keys())))

    floor_a = min(map_a.values()) - 10.0
    floor_b = min(map_b.values()) - 10.0

    vec_a = np.asarray([map_a.get(t, floor_a) for t in union_tokens], dtype=np.float64)
    vec_b = np.asarray([map_b.get(t, floor_b) for t in union_tokens], dtype=np.float64)

    vec_a -= np.max(vec_a)
    vec_b -= np.max(vec_b)
    prob_a = np.exp(vec_a)
    prob_b = np.exp(vec_b)
    prob_a /= np.sum(prob_a)
    prob_b /= np.sum(prob_b)

    eps = 1e-12
    prob_a = np.clip(prob_a, eps, None)
    prob_b = np.clip(prob_b, eps, None)
    prob_a /= np.sum(prob_a)
    prob_b /= np.sum(prob_b)

    kl_ab = float(np.sum(prob_a * np.log(prob_a / prob_b)))
    kl_ba = float(np.sum(prob_b * np.log(prob_b / prob_a)))
    return float(0.5 * (kl_ab + kl_ba))


def first_divergence_index(seq_a: Sequence[int], seq_b: Sequence[int]) -> int | None:
    """Return 0-based first differing token index, or None if sequences are identical."""
    min_len = min(len(seq_a), len(seq_b))
    for idx in range(min_len):
        if int(seq_a[idx]) != int(seq_b[idx]):
            return idx
    if len(seq_a) != len(seq_b):
        return min_len
    return None


def _effective_margin(rec: TraceRecord) -> float:
    if rec.option_logit_margin is not None:
        return float(rec.option_logit_margin)
    return float(rec.logit_margin)


def _summarize_distribution(values: Sequence[float]) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.median(arr)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def align_trace_records(
    records_a: Sequence[TraceRecord],
    records_b: Sequence[TraceRecord],
) -> list[tuple[TraceRecord, TraceRecord]]:
    """Align two trace collections by item_id and verify identical prompt_sha256."""
    by_id_a = {r.item_id: r for r in records_a}
    by_id_b = {r.item_id: r for r in records_b}

    aligned: list[tuple[TraceRecord, TraceRecord]] = []
    for item_id, rec_a in by_id_a.items():
        rec_b = by_id_b.get(item_id)
        if rec_b is None:
            continue
        if rec_a.prompt_sha256 != rec_b.prompt_sha256:
            raise ValueError(
                f"prompt_sha256 mismatch for item_id={item_id!r}: "
                f"{rec_a.prompt_sha256} != {rec_b.prompt_sha256}"
            )
        aligned.append((rec_a, rec_b))

    if not aligned:
        raise ValueError("No overlapping item_id entries found between trace A and trace B.")
    return aligned


def compare_traces(
    path_a: str | Path,
    path_b: str | Path,
    *,
    label: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    dataset_filter: str | None = None,
) -> PairwiseComparison:
    """Compute all pairwise differential metrics between two JSONL trace files."""
    recs_a = read_trace_records(path_a)
    recs_b = read_trace_records(path_b)
    if dataset_filter is not None:
        recs_a = [r for r in recs_a if r.dataset == dataset_filter]
        recs_b = [r for r in recs_b if r.dataset == dataset_filter]

    aligned = align_trace_records(recs_a, recs_b)
    run_id_a = aligned[0][0].run_id
    run_id_b = aligned[0][1].run_id
    comp_label = label or f"{run_id_a} vs {run_id_b}"

    preds_a = [a.pred_label for a, _ in aligned]
    preds_b = [b.pred_label for _, b in aligned]
    correct_a = [bool(a.is_correct) for a, _ in aligned]
    correct_b = [bool(b.is_correct) for _, b in aligned]
    flips = [1 if pa != pb else 0 for pa, pb in zip(preds_a, preds_b, strict=True)]

    n_items = len(aligned)
    n_flips = int(sum(flips))
    flip_rate_pct = (n_flips / n_items) * 100.0
    ci_low, ci_high = paired_bootstrap_flip_ci(flips, n_bootstrap=n_bootstrap, seed=seed)

    acc_a = (sum(correct_a) / n_items) * 100.0
    acc_b = (sum(correct_b) / n_items) * 100.0
    mcnemar_b, mcnemar_c, p_val = exact_mcnemar_p(correct_a, correct_b)
    kappa = compute_cohens_kappa(preds_a, preds_b)

    l1_vals = [compute_top1_logit_l1(a, b) for a, b in aligned]
    kl_vals = [compute_top20_symmetric_kl(a, b) for a, b in aligned]
    l1_mean, l1_med, l1_p95, l1_p99 = _summarize_distribution(l1_vals)
    kl_mean, kl_med, kl_p95, kl_p99 = _summarize_distribution(kl_vals)

    # Margin-stratified flip probability based on baseline (path_a) margin.
    bucket_stats: list[MarginBucketStat] = []
    for b_label, low, high in MARGIN_BUCKETS:
        bucket_flips: list[int] = []
        for (a, _), is_flip in zip(aligned, flips, strict=True):
            m = max(0.0, _effective_margin(a))
            if high is None:
                in_bucket = m >= low
            else:
                in_bucket = low <= m < high
            if in_bucket:
                bucket_flips.append(is_flip)
        cnt = len(bucket_flips)
        flp = int(sum(bucket_flips))
        rate = (flp / cnt) * 100.0 if cnt > 0 else 0.0
        w_low, w_high = wilson_ci_pct(flp, cnt)
        bucket_stats.append(
            MarginBucketStat(
                label=b_label,
                low=low,
                high=high,
                count=cnt,
                flips=flp,
                flip_rate_pct=rate,
                ci_low_pct=w_low,
                ci_high_pct=w_high,
            )
        )

    # GSM8K autoregressive cascade analysis.
    cascades: list[CascadeEvent] = []
    gsm_total = 0
    traj_only = 0
    ans_flip = 0
    for a, b in aligned:
        if a.generated_token_ids is None or b.generated_token_ids is None:
            continue
        gsm_total += 1
        t_star = first_divergence_index(a.generated_token_ids, b.generated_token_ids)
        if t_star is None:
            continue
        kind = "trajectory_only" if a.pred_label == b.pred_label else "answer_flip"
        if kind == "trajectory_only":
            traj_only += 1
        else:
            ans_flip += 1
        cascades.append(
            CascadeEvent(
                item_id=a.item_id,
                t_star=t_star,
                classification=kind,
                pred_label_a=a.pred_label,
                pred_label_b=b.pred_label,
                gold_label=a.gold_label,
                len_a=len(a.generated_token_ids),
                len_b=len(b.generated_token_ids),
            )
        )

    return PairwiseComparison(
        label=comp_label,
        run_id_a=run_id_a,
        run_id_b=run_id_b,
        path_a=str(path_a),
        path_b=str(path_b),
        n_items=n_items,
        n_flips=n_flips,
        flip_rate_pct=flip_rate_pct,
        flip_ci_low_pct=ci_low,
        flip_ci_high_pct=ci_high,
        accuracy_a_pct=acc_a,
        accuracy_b_pct=acc_b,
        accuracy_delta_pct=acc_b - acc_a,
        mcnemar_b=mcnemar_b,
        mcnemar_c=mcnemar_c,
        mcnemar_p_value=p_val,
        cohens_kappa=kappa,
        logit_l1_mean=l1_mean,
        logit_l1_median=l1_med,
        logit_l1_p95=l1_p95,
        logit_l1_p99=l1_p99,
        sym_kl_mean=kl_mean,
        sym_kl_median=kl_med,
        sym_kl_p95=kl_p95,
        sym_kl_p99=kl_p99,
        margin_buckets=bucket_stats,
        gsm8k_total_pairs=gsm_total,
        gsm8k_divergent_pairs=len(cascades),
        gsm8k_trajectory_only=traj_only,
        gsm8k_answer_flip=ans_flip,
        gsm8k_cascades=cascades,
        top1_logit_l1_values=l1_vals,
    )


def _discover_run_pairs(results_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build meaningful same-model baseline-vs-variant pairs from a results directory."""
    run_dirs = sorted(
        d for d in results_dir.iterdir()
        if d.is_dir() and (d / "traces.jsonl").exists()
    )
    runs_info: list[dict[str, Any]] = []
    for d in run_dirs:
        meta_path = d / "run_meta.json"
        recs = read_trace_records(d / "traces.jsonl")
        if not recs:
            continue
        meta = read_run_meta(meta_path) if meta_path.exists() else None
        first = recs[0]
        runs_info.append(
            {
                "run_id": first.run_id,
                "model_id": first.model_id,
                "backend": first.backend,
                "kernel": first.kernel,
                "batch_size": first.batch_size,
                "neighbor_regime": first.neighbor_regime,
                "trace_path": d / "traces.jsonl",
                "meta": meta,
            }
        )

    pairs: list[tuple[str, Path, Path]] = []
    by_model: dict[str, list[dict[str, Any]]] = {}
    for info in runs_info:
        by_model.setdefault(info["model_id"], []).append(info)

    for model_id, group in by_model.items():
        short_model = model_id.split("/")[-1]
        # Prefer sdpa_flash / sdpa_cudnn / sdpa_efficient B=1 clean as primary anchor if available.
        b1_clean = [
            g for g in group
            if g["backend"] == "hf" and g["batch_size"] == 1 and g["neighbor_regime"] == "none"
        ]
        if not b1_clean:
            b1_clean = group

        sdpa_b1 = next(
            (g for g in b1_clean if g["kernel"] in {"sdpa_flash", "sdpa_cudnn", "sdpa_efficient"}),
            b1_clean[0],
        )

        # Axis A: kernels at B=1
        for other in b1_clean:
            if other["run_id"] != sdpa_b1["run_id"]:
                pairs.append(
                    (
                        f"{short_model} | Axis A: {sdpa_b1['kernel']} vs {other['kernel']} (B=1)",
                        sdpa_b1["trace_path"],
                        other["trace_path"],
                    )
                )

        # Axis A secondary: eager vs sdpa_math if both present
        eager_b1 = next((g for g in b1_clean if g["kernel"] == "eager"), None)
        math_b1 = next((g for g in b1_clean if g["kernel"] == "sdpa_math"), None)
        if eager_b1 and math_b1:
            pairs.append(
                (
                    f"{short_model} | Axis A: eager vs sdpa_math (B=1)",
                    eager_b1["trace_path"],
                    math_b1["trace_path"],
                )
            )

        # Axis B: batch size sweep vs sdpa_b1
        for other in group:
            if (
                other["backend"] == "hf"
                and other["neighbor_regime"] == "none"
                and other["batch_size"] > 1
            ):
                pairs.append(
                    (
                        f"{short_model} | Axis B: B=1 vs B={other['batch_size']} ({other['kernel']})",
                        sdpa_b1["trace_path"],
                        other["trace_path"],
                    )
                )

        # Axis B: neighbor-length perturbation (short_20 vs long_400, plus vs clean B=1)
        short_runs = [g for g in group if g["neighbor_regime"] == "short_20"]
        long_runs = [g for g in group if g["neighbor_regime"] == "long_400"]
        for sr in short_runs:
            pairs.append(
                (
                    f"{short_model} | Axis B: B=1 clean vs B={sr['batch_size']} short_20",
                    sdpa_b1["trace_path"],
                    sr["trace_path"],
                )
            )
        for lr in long_runs:
            pairs.append(
                (
                    f"{short_model} | Axis B: B=1 clean vs B={lr['batch_size']} long_400",
                    sdpa_b1["trace_path"],
                    lr["trace_path"],
                )
            )
        if short_runs and long_runs:
            pairs.append(
                (
                    f"{short_model} | Axis B: short_20 vs long_400 (B={short_runs[0]['batch_size']})",
                    short_runs[0]["trace_path"],
                    long_runs[0]["trace_path"],
                )
            )

        # Axis C: HF vs llama.cpp
        llama_runs = [g for g in group if g["backend"] == "llamacpp"]
        for lr in llama_runs:
            pairs.append(
                (
                    f"{short_model} | Axis C: hf ({sdpa_b1['kernel']}) vs {lr['kernel']}",
                    sdpa_b1["trace_path"],
                    lr["trace_path"],
                )
            )

    return pairs


def summarize_results_dir(results_dir: str | Path) -> dict[str, Any]:
    """Run pairwise comparisons across a results directory and build summary JSON."""
    root = Path(results_dir)
    pairs = _discover_run_pairs(root)
    comparisons = [
        compare_traces(path_a, path_b, label=label).to_dict()
        for label, path_a, path_b in pairs
    ]

    # Collect per-run telemetry (peak VRAM, avg wall_ms, verified kernel, accuracy).
    run_telemetry: list[dict[str, Any]] = []
    for run_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        trace_path = run_dir / "traces.jsonl"
        meta_path = run_dir / "run_meta.json"
        meta = read_run_meta(meta_path).to_dict() if meta_path.exists() else {}
        if not trace_path.exists():
            if meta:
                run_telemetry.append(
                    {
                        "run_id": run_dir.name,
                        "status": meta.get("extra", {}).get("status", "skipped"),
                        "skip_reason": meta.get("extra", {}).get("skip_reason"),
                    }
                )
            continue
        recs = read_trace_records(trace_path)
        if not recs:
            continue
        run_telemetry.append(
            {
                "run_id": recs[0].run_id,
                "status": "completed",
                "model_id": recs[0].model_id,
                "backend": recs[0].backend,
                "kernel": recs[0].kernel,
                "batch_size": recs[0].batch_size,
                "neighbor_regime": recs[0].neighbor_regime,
                "n_items": len(recs),
                "accuracy_pct": (sum(1 for r in recs if r.is_correct) / len(recs)) * 100.0,
                "peak_vram_mb": max(r.peak_vram_mb for r in recs),
                "avg_wall_ms_per_item": sum(r.wall_ms for r in recs) / len(recs),
                "gpu_name": meta.get("gpu_name", "unknown"),
            }
        )

    return {
        "results_dir": str(root),
        "runs": run_telemetry,
        "comparisons": comparisons,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `python -m vexor.analysis`."""
    parser = argparse.ArgumentParser(
        prog="vexor.analysis",
        description="Compute differential statistics between Vexor execution traces.",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        metavar=("TRACE_A", "TRACE_B"),
        default=None,
        help="Compare two explicit traces.jsonl files.",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Analyze all compatible run pairs under a results directory.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output JSON path (defaults to stdout or <results-dir>/summary.json).",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional dataset filter for --pair comparisons.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.pair is not None:
        payload: dict[str, Any] = compare_traces(
            args.pair[0],
            args.pair[1],
            dataset_filter=args.dataset,
        ).to_dict()
    elif args.results_dir is not None:
        payload = summarize_results_dir(args.results_dir)
    else:
        parser.error("Provide either --pair TRACE_A TRACE_B or --results-dir DIR.")

    out_path = Path(args.out) if args.out else (
        Path(args.results_dir) / "summary.json" if args.results_dir else None
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True)
            handle.write("\n")
    else:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
