# Vexor

Execution-path differential analysis for greedy (`temperature=0`) LLM inference under fixed FP16/BF16 weights and bit-identical token inputs.

## Overview

Vexor isolates floating-point non-associativity divergence across three orthogonal axes without weight quantization:

- **Axis A -- Computational Kernels (same runtime, same weights):** PyTorch `eager` attention vs. `sdpa` (`FLASH_ATTENTION`, or explicit `CUDNN_ATTENTION` / `EFFICIENT_ATTENTION` on builds without FlashAttention-2) vs. `sdpa` (`MATH`). Every run probes and verifies the actual executed kernel and refuses silent fallback to `MATH`.
- **Axis B -- Batching Geometry (same kernel, same weights):**
  1. Batch-size sweep: `B in {1, 4, 8, 16}` on identical prompt sets.
  2. Neighbor-length perturbation: 300 fixed MCQ prompts evaluated inside `B=8` batches paired with ~20-token (`short_20`) vs. ~400-token (`long_400`) filler neighbors using left-padding with verified `attention_mask` and `position_ids`.
- **Axis C -- Inference Runtimes (cross-stack differential):** HuggingFace Transformers (FP16) vs. `llama.cpp` CUDA (`F16` GGUF, `-np 1` vs. `-np 4`). Skips gracefully with exact build/conversion commands when local binaries or F16 GGUFs are unavailable.

## Installation

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

## Methodology

1. **Deterministic Prompt Construction & Manifest Hashing (`vexor/datasets.py`):**
   Stratified sampling (`seed=42`) builds fixed evaluation subsets for `MMLU-Pro` (700), `ARC-Challenge` (500), and `GSM8K` (300). Each prompt's UTF-8 SHA-256 digest is recorded in `prompt_manifest.json` and checked during pairwise analysis so every execution path operates on bit-identical inputs.
2. **Memory-Bounded Logit Capture (`vexor/backends/hf.py`):**
   Models are loaded sequentially (`low_cpu_mem_usage=True`) in FP16/BF16 under `torch.inference_mode()`. MCQ passes use `logits_to_keep=1` and `use_cache=False`, moving only top-20 final-token logits and option-token logits to CPU. GSM8K uses a `TopKCaptureLogitsProcessor` that moves only step-0 top-20 and per-step top-5 logits to CPU immediately, avoiding full-vocabulary score retention across 256 generation steps.
3. **Differential Statistics (`vexor/analysis.py`):**
   Aligned trace pairs compute exact prediction flip rates with 1,000-sample paired bootstrap 95% CIs, two-sided exact McNemar's test $p$-values, Cohen's $\kappa$, top-1 logit $L_1$ drift, top-20 symmetric KL divergence, margin-stratified flip rates across $\Delta \in \{[0, 0.05), [0.05, 0.2), [0.2, 0.5), [0.5, \infty)\}$, and GSM8K first-divergence cascade classification (`trajectory_only` vs. `answer_flip`).

## Usage

```bash
# Dry-run config validation
python -m vexor.runner --config configs/smoke.yaml --dry-run

# Execute a resumable sweep
python -m vexor.runner --config configs/smoke.yaml --resume

# Compute differential analysis, tables, and 300 DPI figures
python -m vexor.analysis --results-dir results/smoke --out results/smoke/summary.json
python scripts/make_tables.py --summary results/smoke/summary.json
python scripts/plot_figures.py --summary results/smoke/summary.json
```

## Limitations

- **PyTorch Windows SDPA builds:** Standard Windows CUDA PyTorch wheels do not compile `SDPBackend.FLASH_ATTENTION`. When `sdpa_flash` is configured with `strict_kernel: false`, Vexor explicitly probes and locks `SDPBackend.CUDNN_ATTENTION` (or `EFFICIENT_ATTENTION`), logs the exact verified kernel in `traces.jsonl` and `run_meta.json`, and never falls back silently to `MATH`.
- **Gated HF model access:** Evaluating `meta-llama/Llama-3.2-1B-Instruct` requires an authenticated HuggingFace token with gated repository approval; otherwise Vexor logs the gated error and falls back automatically to `Qwen/Qwen2.5-0.5B-Instruct`.
- **Axis C prerequisites:** `llama.cpp` comparisons require a locally built CUDA `llama-server` binary and an unquantized `F16` GGUF conversion of the target weights.
- **Scale & Hardware Scope:** Default sweeps target 0.5B--1.5B instruction-tuned models on a 4 GB usable VRAM budget (`max_input_tokens=512`, `max_new_tokens=256`); flip rates at larger parameter scales or longer contexts are outside the default hardware envelope.

## Repository Layout

```text
vexor/
├── configs/               # YAML experiment definitions (smoke, kernel_sweep, batch_geometry, runtime_diff)
├── vexor/                 # Core package (schema, datasets, backends, runner, analysis)
├── scripts/               # Plotting (300 DPI PDF+PNG), Markdown/LaTeX tables, reproduction script
├── tests/                 # Unit tests for datasets, left-padding/kernel dispatch, and analysis math
└── report/                # 4-page LaTeX technical report skeleton importing generated tables and figures
```
