"""Publication-grade 300 DPI PDF+PNG plotting scripts for Vexor summary JSONs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Muted publication palette (colorblind-safe Okabe-Ito / Slate inspired).
_PALETTE = [
    "#355C7D",  # muted navy
    "#C06C84",  # dusty rose
    "#6C5B7B",  # muted plum
    "#2A9D8F",  # muted teal
    "#E07A5F",  # terracotta
    "#8D99AE",  # cool slate
]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=300)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_margin_flip_curve(summary: dict[str, Any], out_dir: Path) -> None:
    """Plot empirical flip probability vs. baseline logit margin bucket with 95% Wilson CIs."""
    comparisons = summary.get("comparisons", [])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    if not comparisons:
        ax.text(0.5, 0.5, "No pairwise comparisons available", ha="center", va="center")
        ax.set_xlabel("Baseline Logit Margin Bucket")
        ax.set_ylabel("Prediction Flip Probability (%)")
        ax.grid(True, alpha=0.25, linestyle="--")
        _save_dual(fig, out_dir, "fig1_margin_flip_curve")
        return

    bucket_labels = [b["label"] for b in comparisons[0]["margin_buckets"]]
    x_base = np.arange(len(bucket_labels), dtype=np.float64)

    selected = comparisons[:6]
    offsets = np.linspace(-0.18, 0.18, len(selected)) if len(selected) > 1 else [0.0]

    for idx, comp in enumerate(selected):
        buckets = comp["margin_buckets"]
        rates = np.asarray([b["flip_rate_pct"] for b in buckets], dtype=np.float64)
        lows = np.asarray([b["ci_low_pct"] for b in buckets], dtype=np.float64)
        highs = np.asarray([b["ci_high_pct"] for b in buckets], dtype=np.float64)
        yerr_low = np.clip(rates - lows, 0.0, None)
        yerr_high = np.clip(highs - rates, 0.0, None)

        color = _PALETTE[idx % len(_PALETTE)]
        x_pts = x_base + offsets[idx]
        short_lbl = comp["label"].split("|")[-1].strip()
        ax.errorbar(
            x_pts,
            rates,
            yerr=[yerr_low, yerr_high],
            fmt="o-",
            capsize=3.5,
            linewidth=1.5,
            markersize=5,
            color=color,
            label=short_lbl,
        )

    ax.set_xticks(x_base)
    ax.set_xticklabels(bucket_labels)
    ax.set_xlabel(r"Baseline Logit Margin $\Delta = \ell_{(1)} - \ell_{(2)}$")
    ax.set_ylabel("Empirical Flip Rate (%)")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="best")
    _save_dual(fig, out_dir, "fig1_margin_flip_curve")


def plot_logit_drift_ecdf(summary: dict[str, Any], out_dir: Path) -> None:
    """Plot ECDF of top-1 logit L1 drift comparing Axis A vs. Axis B comparisons."""
    comparisons = summary.get("comparisons", [])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))

    plotted = 0
    for idx, comp in enumerate(comparisons[:6]):
        vals = np.asarray(comp.get("top1_logit_l1_values", []), dtype=np.float64)
        if vals.size == 0:
            continue
        sorted_vals = np.sort(vals)
        ecdf_y = np.arange(1, sorted_vals.size + 1, dtype=np.float64) / sorted_vals.size
        color = _PALETTE[idx % len(_PALETTE)]
        linestyle = "-" if "Axis A" in comp["label"] else "--"
        short_lbl = comp["label"].split("|")[-1].strip()
        ax.step(
            sorted_vals,
            ecdf_y,
            where="post",
            linewidth=1.6,
            linestyle=linestyle,
            color=color,
            label=short_lbl,
        )
        plotted += 1

    if plotted == 0:
        ax.text(0.5, 0.5, "No logit drift traces available", ha="center", va="center")
    else:
        ax.set_xscale("symlog", linthresh=1e-4)
        ax.legend(frameon=False, loc="lower right")

    ax.set_xlabel(r"Top-1 Logit $L_1$ Drift $|\ell_A - \ell_B|$")
    ax.set_ylabel("Empirical CDF")
    ax.set_ylim(0.0, 1.03)
    ax.grid(True, alpha=0.25, linestyle="--")
    _save_dual(fig, out_dir, "fig2_logit_drift_ecdf")


def plot_gsm8k_divergence(summary: dict[str, Any], out_dir: Path) -> None:
    """Plot histogram of GSM8K first divergence index t* colored by cascade outcome."""
    comparisons = summary.get("comparisons", [])
    traj_t: list[int] = []
    flip_t: list[int] = []

    for comp in comparisons:
        for event in comp.get("gsm8k_cascades", []):
            if event["classification"] == "trajectory_only":
                traj_t.append(int(event["t_star"]))
            else:
                flip_t.append(int(event["t_star"]))

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    if not traj_t and not flip_t:
        ax.text(
            0.5,
            0.5,
            "No GSM8K token-trajectory divergences observed",
            ha="center",
            va="center",
        )
        ax.set_xlim(0, 64)
        ax.set_ylim(0, 1)
    else:
        max_t = max(traj_t + flip_t, default=16)
        n_bins = min(24, max(6, (max_t // 8) + 1))
        bins = np.linspace(0, max(1, max_t + 1), n_bins + 1)
        ax.hist(
            [traj_t, flip_t],
            bins=bins,
            stacked=True,
            color=[_PALETTE[3], _PALETTE[4]],
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=[
                f"trajectory_only (n={len(traj_t)})",
                f"answer_flip (n={len(flip_t)})",
            ],
        )
        ax.legend(frameon=False, loc="best")

    ax.set_xlabel(r"First Divergent Token Index $t^*$")
    ax.set_ylabel("Divergent GSM8K Pairs (Count)")
    ax.grid(True, alpha=0.25, linestyle="--")
    _save_dual(fig, out_dir, "fig3_gsm8k_divergence")


def generate_all_figures(summary_path: str | Path, out_dir: str | Path) -> Path:
    """Load summary JSON and render all 3 publication figures in PDF and PNG (300 DPI)."""
    _configure_style()
    with Path(summary_path).open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    target_dir = Path(out_dir)
    plot_margin_flip_curve(summary, target_dir)
    plot_logit_drift_ecdf(summary, target_dir)
    plot_gsm8k_divergence(summary, target_dir)
    return target_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="plot_figures",
        description="Render Vexor 300 DPI PDF+PNG figures from summary.json.",
    )
    parser.add_argument("--summary", required=True, help="Path to analysis summary.json.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to write figures (defaults to <summary_parent>/figures).",
    )
    args = parser.parse_args(argv)
    summary_path = Path(args.summary)
    out_dir = Path(args.out_dir) if args.out_dir else summary_path.parent / "figures"
    generate_all_figures(summary_path, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
