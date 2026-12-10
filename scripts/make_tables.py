"""Generate Markdown and LaTeX tables directly from Vexor summary.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _tex_escape(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("$", r"\$"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _render_differential_tables(comparisons: list[dict[str, Any]]) -> tuple[str, str]:
    md_lines = [
        "| Comparison | N | Flip % (95% CI) | Acc A (%) | Acc B (%) | Delta (pp) | McNemar p | Kappa | L1 Mean / P95 | Sym-KL Mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Comparison & $N$ & Flip \% (95\% CI) & Acc A & Acc B & $\Delta$ (pp) & McNemar $p$ & $\kappa$ & Top-1 $L_1$ Mean \\",
        r"\midrule",
    ]

    for c in comparisons:
        ci = f"{c['flip_rate_pct']:.2f} [{c['flip_ci_low_pct']:.2f}, {c['flip_ci_high_pct']:.2f}]"
        l1_pair = f"{c['logit_l1_mean']:.4f} / {c['logit_l1_p95']:.4f}"
        md_lines.append(
            f"| {c['label']} | {c['n_items']} | {ci} | "
            f"{c['accuracy_a_pct']:.2f} | {c['accuracy_b_pct']:.2f} | "
            f"{c['accuracy_delta_pct']:+.2f} | {c['mcnemar_p_value']:.4g} | "
            f"{c['cohens_kappa']:.4f} | {l1_pair} | {c['sym_kl_mean']:.5f} |"
        )
        tex_lines.append(
            f"{_tex_escape(c['label'])} & {c['n_items']} & {ci} & "
            f"{c['accuracy_a_pct']:.2f} & {c['accuracy_b_pct']:.2f} & "
            f"{c['accuracy_delta_pct']:+.2f} & {c['mcnemar_p_value']:.4g} & "
            f"{c['cohens_kappa']:.4f} & {c['logit_l1_mean']:.4f} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n"


def _render_margin_tables(comparisons: list[dict[str, Any]]) -> tuple[str, str]:
    md_lines = [
        "| Comparison | Margin Bucket | Count | Flips | Flip Rate (%) | 95% Wilson CI (%) |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    tex_lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Comparison & Margin Bucket & $n$ & Flips & Flip \% & 95\% Wilson CI \\",
        r"\midrule",
    ]

    for c in comparisons:
        for b in c.get("margin_buckets", []):
            ci = f"[{b['ci_low_pct']:.2f}, {b['ci_high_pct']:.2f}]"
            md_lines.append(
                f"| {c['label']} | {b['label']} | {b['count']} | {b['flips']} | "
                f"{b['flip_rate_pct']:.2f} | {ci} |"
            )
            tex_lines.append(
                f"{_tex_escape(c['label'])} & {_tex_escape(b['label'])} & "
                f"{b['count']} & {b['flips']} & {b['flip_rate_pct']:.2f} & {ci} \\\\"
            )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n"


def _render_telemetry_tables(runs: list[dict[str, Any]]) -> tuple[str, str]:
    md_lines = [
        "| Run ID | Status | Model | Kernel | Batch Size | Neighbor | Items | Peak VRAM (MB) | ms/Item | Acc (%) |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lllrrlrrr}",
        r"\toprule",
        r"Run ID & Model & Kernel & $B$ & Neighbor & $N$ & Peak VRAM (MB) & ms/Item & Acc (\%) \\",
        r"\midrule",
    ]

    for r in runs:
        if r.get("status") != "completed":
            md_lines.append(
                f"| {r['run_id']} | {r.get('status', 'skipped')} | - | - | - | - | 0 | - | - | - |"
            )
            continue
        short_model = str(r["model_id"]).split("/")[-1]
        md_lines.append(
            f"| {r['run_id']} | completed | {short_model} | {r['kernel']} | "
            f"{r['batch_size']} | {r['neighbor_regime']} | {r['n_items']} | "
            f"{r['peak_vram_mb']:.1f} | {r['avg_wall_ms_per_item']:.1f} | {r['accuracy_pct']:.2f} |"
        )
        tex_lines.append(
            f"{_tex_escape(r['run_id'])} & {_tex_escape(short_model)} & "
            f"{_tex_escape(r['kernel'])} & {r['batch_size']} & "
            f"{_tex_escape(r['neighbor_regime'])} & {r['n_items']} & "
            f"{r['peak_vram_mb']:.1f} & {r['avg_wall_ms_per_item']:.1f} & {r['accuracy_pct']:.2f} \\\\"
        )

    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n"


def generate_tables(summary_path: str | Path, out_dir: str | Path) -> Path:
    """Emit Markdown and LaTeX tables directly from summary.json."""
    with Path(summary_path).open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    comparisons = summary.get("comparisons", [])
    runs = summary.get("runs", [])

    diff_md, diff_tex = _render_differential_tables(comparisons)
    marg_md, marg_tex = _render_margin_tables(comparisons)
    tele_md, tele_tex = _render_telemetry_tables(runs)

    (target_dir / "differential_summary.md").write_text(diff_md, encoding="utf-8")
    (target_dir / "margin_buckets.md").write_text(marg_md, encoding="utf-8")
    (target_dir / "telemetry.md").write_text(tele_md, encoding="utf-8")

    (target_dir / "table_differential.tex").write_text(diff_tex, encoding="utf-8")
    (target_dir / "table_margin.tex").write_text(marg_tex, encoding="utf-8")
    (target_dir / "table_telemetry.tex").write_text(tele_tex, encoding="utf-8")
    return target_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="make_tables",
        description="Emit Markdown and LaTeX tables from Vexor summary.json.",
    )
    parser.add_argument("--summary", required=True, help="Path to analysis summary.json.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to write tables (defaults to <summary_parent>/tables).",
    )
    args = parser.parse_args(argv)
    summary_path = Path(args.summary)
    out_dir = Path(args.out_dir) if args.out_dir else summary_path.parent / "tables"
    generate_tables(summary_path, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
