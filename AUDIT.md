# Vexor Pre-Sweep Audit Notes

Status: **Parked cleanly after Milestone 7 smoke run (`N=60`, RTX 4050)** — skip the 15+ hour overnight sweep until you finish auditing the items below.

## 1. Key Findings Already Verified on Hardware

1. **Masks & padding at `B=1` (`sdpa_cudnn` vs `eager`):**
   - Checked [vexor/backends/hf.py](vexor/backends/hf.py) (`left_pad_batch`, `_run_mcq_group`, `_run_gsm8k_group`): at `B=1`, `attention_mask` is all `1`s and `position_ids` is `[0, 1, ..., L-1]` identically across `eager`, `sdpa_cudnn`, and `sdpa_math`.
   - Re-tested `mmlu_pro:5112` bypassing `left_pad_batch` entirely (raw `tokenizer(prompt, return_tensors="pt")` at `B=1`):
     - `fp32_eager`: top-1 option `B` (`A: 9.289, B: 11.699, H: 4.978`)
     - `bf16_sdpa_math`: top-1 option `B` (`A: 9.250, B: 11.750, H: 5.406`)
     - `bf16_sdpa_cudnn`: top-1 option `B` (`A: 9.250, B: 11.625, H: 5.062`)
     - `bf16_eager`: top-1 option `H` (`A: 9.688, B: 10.062, H: 11.625`)
   - **Conclusion:** The `28.33%` smoke flip rate (`sdpa_cudnn` vs `eager`) is **not** a Vexor padding/mask bug; `sdpa_cudnn` and `sdpa_math` match the `fp32_eager` reference, whereas HuggingFace `transformers==5.27.0` `eager_attention_forward` in `bfloat16` drifts substantially on its own (likely `bf16` QK matmul / scaling accumulation before softmax vs FP32 accumulation inside SDPA).

2. **Logit margins & `L1` drift on flipped smoke items (`results/smoke/`):**
   - `sdpa_cudnn` vs `sdpa_math` (`B=1`, `N=60`): **10.00%** flips (`6/60`), top-1 `L1` mean `0.1500` / P95 `0.3812`.
   - `B=1` vs `B=8` (`sdpa_cudnn`, `N=60`): **11.67%** flips (`7/60`), top-1 `L1` mean `0.1854` / P95 `0.5000`.
   - `short_20` vs `long_400` (`B=8`, `N=40` MCQ): **2.50%** flips (`1/40`), top-1 `L1` mean `0.2000` / P95 `0.5062`.
   - `sdpa_cudnn` vs `eager` (`B=1`, `N=60`): MCQ flips occurred even at baseline option margins `0.125, 1.125, 1.25, 2.0` specifically because `bf16_eager` shifted top-1 logits by `L1 = 1.0 - 2.125`.

## 2. Audit Checklist Before Running Full Sweeps

- [ ] Inspect `transformers` `Qwen2Attention` / `eager_attention_forward` vs `sdpa_attention_forward` to confirm why `bf16_eager` diverges from `fp32_eager` (and decide whether Axis A should compare `sdpa_cudnn` vs `sdpa_efficient` vs `sdpa_math` alongside `eager`, or verify `Llama-3.2-1B-Instruct` in `float16`).
- [ ] Walk through `left_pad_batch` and `_run_gsm8k_group` in [vexor/backends/hf.py](vexor/backends/hf.py) (`model.generate` internal `position_ids` derivation from `attention_mask` during `B > 1` decoding).
- [ ] Verify `_option_token_map` in [vexor/backends/hf.py](vexor/backends/hf.py) (scoring `max(logit(L), logit(" " + L))` vs raw top-20 vocab tokens).
- [ ] Review [vexor/analysis.py](vexor/analysis.py) (`compute_top1_logit_l1`, `compute_top20_symmetric_kl`, exact two-sided McNemar test, and `first_divergence_index`).
- [ ] Only if full-sample (`N=1,500`) CIs are needed later: run `--limit 100` first or plug in AC / Best Performance mode before running `configs/kernel_sweep.yaml` + `configs/batch_geometry.yaml`.
