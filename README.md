# Vexor

Execution-path differential testing for greedy (`temperature=0`) LLM inference in FP16/BF16.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

## Quickstart

```bash
python -m vexor.runner --config configs/smoke.yaml --resume
python -m vexor.analysis --results-dir results/smoke --out results/smoke/summary.json
python scripts/make_tables.py --summary results/smoke/summary.json
python scripts/plot_figures.py --summary results/smoke/summary.json
```

Full sweep: `bash scripts/reproduce.sh` (or run `configs/kernel_sweep.yaml` and `configs/batch_geometry.yaml`).

## Methodology

- **Three orthogonal axes (no quantization):**
  - **Axis A (Kernels):** `eager` vs. `sdpa` (`FLASH_ATTENTION` or explicit `CUDNN_ATTENTION`) vs. `sdpa` (`MATH`) at `B=1`.
  - **Axis B (Batch Geometry):** `B in {1, 4, 8, 16}` plus `B=8` left-padded neighbor-length perturbation (`short_20` vs. `long_400` with verified `attention_mask` and `position_ids`).
  - **Axis C (Runtimes):** HuggingFace FP16 vs. `llama.cpp` CUDA `F16` (`-np 1` vs. `-np 4`).
- **Deterministic inputs & bounded VRAM:** Stratified `seed=42` samples of `MMLU-Pro` (700), `ARC-Challenge` (500), and `GSM8K` (300) locked by SHA-256 prompt manifests; MCQ uses `logits_to_keep=1` and GSM8K moves only top-5 logits/step to CPU.
- **Differential metrics:** Flip rate with 1,000-sample paired bootstrap 95% CI, exact two-sided McNemar $p$-value, Cohen's $\kappa$, top-1 logit $L_1$ drift, top-20 symmetric KL, margin-bucket flip curves, and GSM8K first-divergence index $t^*$.

## Limitations

- Standard Windows PyTorch CUDA wheels omit `FLASH_ATTENTION`; when `strict_kernel: false`, Vexor locks `CUDNN_ATTENTION` (never silent `MATH` fallback) and logs the verified kernel.
- `meta-llama/Llama-3.2-1B-Instruct` requires HF auth; unauthenticated runs fall back automatically to `Qwen/Qwen2.5-0.5B-Instruct`.
- `llama.cpp` runs skip cleanly with build/conversion commands if `llama-server` or an `F16` GGUF is absent.
- Sized for 0.5B--1.5B models on 4 GB usable VRAM (`max_input_tokens=512`, `max_new_tokens=256`).
