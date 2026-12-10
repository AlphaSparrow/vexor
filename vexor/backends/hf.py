"""HuggingFace Transformers backend with verified kernel dispatch and batch-geometry control."""

from __future__ import annotations

import contextlib
import gc
import inspect
import logging
import re
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from vexor.backends.base import Backend, BackendStatus, RunSpec
from vexor.datasets import DatasetItem, extract_gsm8k_answer, make_filler_text
from vexor.schema import TraceRecord, compute_logit_margin

logger = logging.getLogger(__name__)

LLAMA_FALLBACK_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

_SDPA_KERNEL_NAME_TO_BACKEND: dict[str, SDPBackend] = {
    "sdpa_flash": SDPBackend.FLASH_ATTENTION,
    "sdpa_cudnn": SDPBackend.CUDNN_ATTENTION,
    "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "sdpa_math": SDPBackend.MATH,
}

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_torch_dtype(dtype_name: str, *, device: torch.device) -> torch.dtype:
    """Resolve a configured dtype string to a torch.dtype, rejecting unsupported types."""
    key = dtype_name.strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected FP16/BF16.")
    dtype = _DTYPE_MAP[key]
    if device.type == "cpu" and dtype == torch.float16:
        logger.warning("FP16 on CPU is unsupported for many ops; using float32 on CPU.")
        return torch.float32
    return dtype


def left_pad_batch(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad token sequences and produce aligned attention_mask and position_ids.

    Every non-pad token sequence `i` has `position_ids` starting at `0` at its first
    real token and ending at `len(seq) - 1` at column `-1`.
    """
    if not sequences:
        raise ValueError("Cannot left-pad an empty batch.")

    batch_size = len(sequences)
    max_len = max(len(seq) for seq in sequences)
    if max_len == 0:
        raise ValueError("Sequences must contain at least 1 token.")

    input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    position_ids = torch.zeros((batch_size, max_len), dtype=torch.long)

    for row_idx, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len == 0:
            continue
        pad_len = max_len - seq_len
        input_ids[row_idx, pad_len:] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row_idx, pad_len:] = 1
        position_ids[row_idx, pad_len:] = torch.arange(seq_len, dtype=torch.long)

    return input_ids, attention_mask, position_ids


def parse_neighbor_length(regime: str) -> int:
    """Parse neighbor-length regime ('none', 'short_20', 'long_400') into token length."""
    cleaned = regime.strip().lower()
    if cleaned in {"none", "", "clean"}:
        return 0
    if cleaned == "short_20":
        return 20
    if cleaned == "long_400":
        return 400
    match = re.fullmatch(r"(?:short|long)_(\d+)", cleaned)
    if match:
        return int(match.group(1))
    raise ValueError(f"Unknown neighbor_regime {regime!r}")


def build_neighbor_filler_tokens(tokenizer: Any, regime: str) -> list[int]:
    """Create deterministic filler token IDs of exact length for a neighbor regime."""
    target_tokens = parse_neighbor_length(regime)
    if target_tokens <= 0:
        return []
    raw_text = make_filler_text(max(256, target_tokens * 8))
    ids = list(tokenizer.encode(raw_text, add_special_tokens=False))
    if not ids:
        raise RuntimeError("Tokenizer returned empty tokens for neighbor filler.")
    while len(ids) < target_tokens:
        ids.extend(ids)
    return ids[:target_tokens]


class TopKCaptureLogitsProcessor(LogitsProcessor):
    """Lightweight LogitsProcessor that moves only top-k logits per step to CPU."""

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.first_step_top20_ids: list[list[int]] | None = None
        self.first_step_top20_logits: list[list[float]] | None = None
        self.step_top5_ids: list[list[list[int]]] = [[] for _ in range(batch_size)]
        self.step_top5_logits: list[list[list[float]]] = [[] for _ in range(batch_size)]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        with torch.no_grad():
            is_first = self.first_step_top20_ids is None
            k = min(20 if is_first else 5, scores.shape[-1])
            top_vals, top_idx = torch.topk(scores, k=k, dim=-1)
            ids_cpu = top_idx.detach().cpu().tolist()
            vals_cpu = top_vals.float().detach().cpu().tolist()

            if is_first:
                self.first_step_top20_ids = ids_cpu
                self.first_step_top20_logits = vals_cpu

            for row_idx in range(self.batch_size):
                self.step_top5_ids[row_idx].append(ids_cpu[row_idx][:5])
                self.step_top5_logits[row_idx].append(vals_cpu[row_idx][:5])
        return scores


def probe_sdpa_backend(
    requested_kernel: str,
    *,
    strict_kernel: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[str, SDPBackend | None, str | None]:
    """Verify and lock a specific attention kernel without silent MATH fallback."""
    kernel_key = requested_kernel.strip().lower()
    if kernel_key == "eager":
        return "eager", None, None

    if kernel_key not in _SDPA_KERNEL_NAME_TO_BACKEND:
        raise ValueError(
            f"Unsupported HF kernel {requested_kernel!r}; expected one of "
            f"['eager', 'sdpa_flash', 'sdpa_cudnn', 'sdpa_efficient', 'sdpa_math']"
        )

    if device.type != "cuda":
        if kernel_key != "sdpa_math":
            if strict_kernel:
                raise RuntimeError(
                    f"Kernel {kernel_key!r} requires CUDA, but running on {device.type}."
                )
            msg = f"CUDA unavailable; falling back from {kernel_key} to sdpa_math on CPU."
            logger.warning(msg)
            return "sdpa_math", SDPBackend.MATH, msg
        return "sdpa_math", SDPBackend.MATH, None

    def _can_run(backend: SDPBackend) -> tuple[bool, str | None]:
        q = torch.randn((1, 4, 16, 128), device=device, dtype=dtype)
        k = q.clone()
        v = q.clone()
        try:
            with sdpa_kernel(backend):
                _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return True, None
        except RuntimeError as exc:
            return False, str(exc)

    target_backend = _SDPA_KERNEL_NAME_TO_BACKEND[kernel_key]
    ok, err = _can_run(target_backend)
    if ok:
        return kernel_key, target_backend, None

    if strict_kernel or kernel_key != "sdpa_flash":
        raise RuntimeError(
            f"Requested kernel {kernel_key!r} failed hardware probe on {device}: {err}"
        )

    # On Windows PyTorch builds where FLASH_ATTENTION is not compiled, try other fused
    # Flash-equivalent kernels explicitly, NEVER silently falling back to MATH.
    for alt_name, alt_backend in (
        ("sdpa_cudnn", SDPBackend.CUDNN_ATTENTION),
        ("sdpa_efficient", SDPBackend.EFFICIENT_ATTENTION),
    ):
        alt_ok, _ = _can_run(alt_backend)
        if alt_ok:
            reason = (
                f"FLASH_ATTENTION unavailable on this PyTorch build ({err}); "
                f"explicitly locked {alt_name} (never MATH)"
            )
            logger.warning(reason)
            return alt_name, alt_backend, reason

    raise RuntimeError(
        f"FLASH_ATTENTION unavailable ({err}) and no fused SDPA fallback succeeded; "
        "refusing silent fallback to MATH."
    )


@contextlib.contextmanager
def _kernel_context(sdp_backend: SDPBackend | None) -> Iterator[None]:
    if sdp_backend is None:
        yield
    else:
        with sdpa_kernel(sdp_backend):
            yield


def verify_model_attention_dispatch(
    model: Any,
    verified_kernel: str,
    sdp_backend: SDPBackend | None,
    device: torch.device,
) -> dict[str, Any]:
    """Run a 1x8 probe forward pass and confirm actual SDPA vs eager dispatch."""
    orig_sdpa = F.scaled_dot_product_attention
    sdpa_call_count = 0

    def _counting_sdpa(*args: Any, **kwargs: Any) -> Any:
        nonlocal sdpa_call_count
        sdpa_call_count += 1
        return orig_sdpa(*args, **kwargs)

    probe_ids = torch.ones((1, 8), dtype=torch.long, device=device)
    probe_mask = torch.ones((1, 8), dtype=torch.long, device=device)
    probe_pos = torch.arange(8, dtype=torch.long, device=device).unsqueeze(0)
    extra_kwargs = {"logits_to_keep": 1} if _supports_logits_to_keep(model) else {}

    F.scaled_dot_product_attention = _counting_sdpa
    try:
        with torch.inference_mode(), _kernel_context(sdp_backend):
            _ = model(
                input_ids=probe_ids,
                attention_mask=probe_mask,
                position_ids=probe_pos,
                use_cache=False,
                **extra_kwargs,
            )
    finally:
        F.scaled_dot_product_attention = orig_sdpa

    attn_impl = getattr(model.config, "_attn_implementation", None)
    if verified_kernel == "eager":
        if attn_impl != "eager" or sdpa_call_count != 0:
            raise RuntimeError(
                f"Expected eager dispatch (attn_impl='eager', sdpa_calls=0), "
                f"got attn_impl={attn_impl!r}, sdpa_calls={sdpa_call_count}"
            )
    else:
        if attn_impl != "sdpa" or sdpa_call_count == 0:
            raise RuntimeError(
                f"Expected SDPA dispatch (attn_impl='sdpa', sdpa_calls>0), "
                f"got attn_impl={attn_impl!r}, sdpa_calls={sdpa_call_count}"
            )

    return {
        "attn_implementation": attn_impl,
        "probe_sdpa_calls": sdpa_call_count,
        "verified_kernel": verified_kernel,
    }


def _supports_logits_to_keep(model: Any) -> bool:
    """Return True if `model.forward` accepts `logits_to_keep`."""
    try:
        return "logits_to_keep" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False


def _is_gated_auth_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    cls_name = type(exc).__name__.lower()
    markers = ("gated", "401", "403", "unauthorized", "access to model", "authenticate", "token")
    return "gated" in cls_name or any(m in msg for m in markers)


class HFBackend(Backend):
    """PyTorch / HuggingFace Transformers execution backend."""

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype: torch.dtype = torch.float16
        self._verified_kernel: str = "eager"
        self._sdp_backend: SDPBackend | None = None
        self._status: BackendStatus | None = None

    @property
    def status(self) -> BackendStatus | None:
        """Return resolved backend initialization status."""
        return self._status

    def prepare(self, spec: RunSpec) -> BackendStatus:
        self.close()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = resolve_torch_dtype(spec.dtype, device=self._device)

        verified_kernel, sdp_backend, kernel_fallback_reason = probe_sdpa_backend(
            spec.kernel,
            strict_kernel=spec.strict_kernel,
            device=self._device,
            dtype=self._dtype,
        )
        attn_impl = "eager" if verified_kernel == "eager" else "sdpa"

        requested_model = spec.model_id
        resolved_model = requested_model
        model_fallback_reason: str | None = None

        try:
            tokenizer, model = self._load_hf_pair(resolved_model, attn_impl, self._dtype)
        except Exception as exc:
            if requested_model == "meta-llama/Llama-3.2-1B-Instruct" and _is_gated_auth_error(exc):
                model_fallback_reason = (
                    f"Gated HF auth failure for {requested_model} ({exc}); "
                    f"falling back to {LLAMA_FALLBACK_MODEL}"
                )
                logger.warning(model_fallback_reason)
                resolved_model = LLAMA_FALLBACK_MODEL
                tokenizer, model = self._load_hf_pair(resolved_model, attn_impl, self._dtype)
            else:
                raise

        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            else:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
                model.resize_token_embeddings(len(tokenizer))
        tokenizer.padding_side = "left"

        model.to(self._device)
        model.eval()

        dispatch_info = verify_model_attention_dispatch(
            model,
            verified_kernel=verified_kernel,
            sdp_backend=sdp_backend,
            device=self._device,
        )

        self._model = model
        self._tokenizer = tokenizer
        self._verified_kernel = verified_kernel
        self._sdp_backend = sdp_backend

        combined_reason = "; ".join(
            part for part in (model_fallback_reason, kernel_fallback_reason) if part
        ) or None
        self._status = BackendStatus(
            resolved_model_id=resolved_model,
            requested_model_id=requested_model,
            verified_kernel=verified_kernel,
            fallback_reason=combined_reason,
            extra=dispatch_info,
        )
        return self._status

    def _load_hf_pair(self, model_id: str, attn_impl: str, dtype: torch.dtype) -> tuple[Any, Any]:
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            attn_implementation=attn_impl,
        )
        return tokenizer, model

    def _encode_prompt(self, prompt: str, max_input_tokens: int) -> list[int]:
        ids = list(self._tokenizer.encode(prompt, add_special_tokens=True))
        if len(ids) > max_input_tokens:
            # Keep the tail so the trailing question/Answer: suffix remains intact.
            ids = ids[-max_input_tokens:]
        return ids

    def _option_token_map(self, labels: Sequence[str]) -> dict[str, list[int]]:
        mapping: dict[str, list[int]] = {}
        for lbl in labels:
            candidates: list[int] = []
            for variant in (lbl, f" {lbl}"):
                encoded = self._tokenizer.encode(variant, add_special_tokens=False)
                if len(encoded) == 1 and int(encoded[0]) not in candidates:
                    candidates.append(int(encoded[0]))
            if not candidates:
                encoded = self._tokenizer.encode(lbl, add_special_tokens=False)
                candidates = [int(encoded[-1])]
            mapping[lbl] = candidates
        return mapping

    def run_items(
        self,
        items: Sequence[DatasetItem],
        spec: RunSpec,
        *,
        on_record: Callable[[TraceRecord], None] | None = None,
    ) -> list[TraceRecord]:
        if self._model is None or self._tokenizer is None or self._status is None:
            raise RuntimeError("HFBackend.prepare(spec) must be called before run_items().")
        if not items:
            return []

        batch_size = max(1, int(spec.batch_size))
        filler_tokens = build_neighbor_filler_tokens(self._tokenizer, spec.neighbor_regime)
        records: list[TraceRecord] = []

        # Partition items into MCQ vs GSM8K preserving order within homogeneous batches.
        mcq_items = [item for item in items if item.choices is not None]
        gsm_items = [item for item in items if item.choices is None]

        if mcq_items:
            records.extend(
                self._run_mcq_group(mcq_items, spec, batch_size, filler_tokens, on_record)
            )
        if gsm_items:
            records.extend(
                self._run_gsm8k_group(gsm_items, spec, batch_size, filler_tokens, on_record)
            )
        return records

    def _build_batches(
        self,
        items: Sequence[DatasetItem],
        batch_size: int,
        filler_tokens: list[int],
        max_input_tokens: int,
    ) -> list[tuple[list[DatasetItem], list[list[int]]]]:
        batches: list[tuple[list[DatasetItem], list[list[int]]]] = []
        if filler_tokens and batch_size > 1:
            # Place 1 target prompt + (B - 1) controlled filler neighbors per batch so every
            # target item sees identical neighbor-length geometry without cross-item interference.
            for item in items:
                target_ids = self._encode_prompt(item.prompt, max_input_tokens=max_input_tokens)
                seqs = [target_ids] + [filler_tokens for _ in range(batch_size - 1)]
                batches.append(([item], seqs))
            return batches

        for start in range(0, len(items), batch_size):
            chunk = list(items[start : start + batch_size])
            seqs = [
                self._encode_prompt(it.prompt, max_input_tokens=max_input_tokens) for it in chunk
            ]
            batches.append((chunk, seqs))
        return batches

    def _sync_and_reset_peak_vram(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            torch.cuda.reset_peak_memory_stats(self._device)

    def _read_peak_vram_mb(self) -> float:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            return float(torch.cuda.max_memory_allocated(self._device) / (1024.0 * 1024.0))
        return 0.0

    def _run_mcq_group(
        self,
        items: Sequence[DatasetItem],
        spec: RunSpec,
        batch_size: int,
        filler_tokens: list[int],
        on_record: Callable[[TraceRecord], None] | None,
    ) -> list[TraceRecord]:
        assert self._status is not None
        pad_id = int(self._tokenizer.pad_token_id)
        batches = self._build_batches(
            items,
            batch_size=batch_size,
            filler_tokens=filler_tokens,
            max_input_tokens=spec.max_input_tokens,
        )
        extra_kwargs = {"logits_to_keep": 1} if _supports_logits_to_keep(self._model) else {}

        option_cache: dict[tuple[str, ...], dict[str, list[int]]] = {}
        records: list[TraceRecord] = []

        for target_items, raw_seqs in batches:
            input_ids, attention_mask, position_ids = left_pad_batch(raw_seqs, pad_token_id=pad_id)
            input_ids = input_ids.to(self._device)
            attention_mask = attention_mask.to(self._device)
            position_ids = position_ids.to(self._device)

            self._sync_and_reset_peak_vram()
            t0 = time.perf_counter()
            with torch.inference_mode(), _kernel_context(self._sdp_backend):
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    **extra_kwargs,
                )
                # Extract only the final-token logits for target rows immediately to CPU.
                n_targets = len(target_items)
                last_logits = outputs.logits[:n_targets, -1, :]
                if torch.isnan(last_logits).any() or torch.isinf(last_logits).any():
                    raise RuntimeError(
                        f"Non-finite logits detected in {self._status.resolved_model_id} "
                        f"(dtype={self._dtype}, kernel={self._verified_kernel}). "
                        "Use bfloat16 for models that overflow float16."
                    )
                last_logits_fp32 = last_logits.float()
                k20 = min(20, last_logits_fp32.shape[-1])
                top20_vals, top20_idx = torch.topk(last_logits_fp32, k=k20, dim=-1)
                top20_vals_cpu = top20_vals.detach().cpu().tolist()
                top20_idx_cpu = top20_idx.detach().cpu().tolist()
                last_logits_cpu = last_logits_fp32.detach().cpu()
                del outputs, last_logits, last_logits_fp32, top20_vals, top20_idx
            peak_vram_mb = self._read_peak_vram_mb()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / len(target_items)

            del input_ids, attention_mask, position_ids

            for row_idx, item in enumerate(target_items):
                assert item.choices is not None
                key = tuple(item.choices)
                if key not in option_cache:
                    option_cache[key] = self._option_token_map(item.choices)
                opt_map = option_cache[key]

                row_logits = last_logits_cpu[row_idx]
                option_logits = {
                    lbl: max(float(row_logits[tid].item()) for tid in tids)
                    for lbl, tids in opt_map.items()
                }
                sorted_opts = sorted(option_logits.items(), key=lambda kv: kv[1], reverse=True)
                pred_label = sorted_opts[0][0]
                opt_margin = (
                    float(sorted_opts[0][1] - sorted_opts[1][1])
                    if len(sorted_opts) >= 2
                    else 0.0
                )

                top20_ids = [int(x) for x in top20_idx_cpu[row_idx]]
                top20_logits = [float(x) for x in top20_vals_cpu[row_idx]]
                raw_pred = self._tokenizer.decode([top20_ids[0]]).strip()

                record = TraceRecord(
                    run_id=spec.run_id,
                    model_id=self._status.resolved_model_id,
                    backend="hf",
                    kernel=self._verified_kernel,
                    dtype=str(self._dtype).replace("torch.", ""),
                    batch_size=batch_size,
                    neighbor_regime=spec.neighbor_regime,
                    dataset=item.dataset,
                    item_id=item.item_id,
                    prompt_sha256=item.prompt_sha256,
                    prompt_len_tokens=len(raw_seqs[row_idx]),
                    pred_label=pred_label,
                    gold_label=item.gold_label,
                    is_correct=(pred_label == item.gold_label),
                    top20_token_ids=top20_ids,
                    top20_logits=top20_logits,
                    logit_margin=compute_logit_margin(top20_logits),
                    generated_token_ids=None,
                    wall_ms=per_item_ms,
                    peak_vram_mb=peak_vram_mb,
                    option_logits=option_logits,
                    option_logit_margin=opt_margin,
                    raw_pred_label=raw_pred,
                )
                records.append(record)
                if on_record is not None:
                    on_record(record)

        return records

    def _run_gsm8k_group(
        self,
        items: Sequence[DatasetItem],
        spec: RunSpec,
        batch_size: int,
        filler_tokens: list[int],
        on_record: Callable[[TraceRecord], None] | None,
    ) -> list[TraceRecord]:
        assert self._status is not None
        pad_id = int(self._tokenizer.pad_token_id)
        eos_id = self._tokenizer.eos_token_id
        batches = self._build_batches(
            items,
            batch_size=batch_size,
            filler_tokens=filler_tokens,
            max_input_tokens=spec.max_input_tokens,
        )

        records: list[TraceRecord] = []
        for target_items, raw_seqs in batches:
            input_ids, attention_mask, _ = left_pad_batch(raw_seqs, pad_token_id=pad_id)
            prompt_width = input_ids.shape[1]
            input_ids = input_ids.to(self._device)
            attention_mask = attention_mask.to(self._device)

            capture = TopKCaptureLogitsProcessor(batch_size=input_ids.shape[0])
            processors = LogitsProcessorList([capture])

            self._sync_and_reset_peak_vram()
            t0 = time.perf_counter()
            with torch.inference_mode(), _kernel_context(self._sdp_backend):
                gen_out = self._model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=spec.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    logits_processor=processors,
                    output_scores=False,
                    return_dict_in_generate=False,
                    use_cache=True,
                )
                gen_cpu = gen_out[:, prompt_width:].detach().cpu().tolist()
                del gen_out
            peak_vram_mb = self._read_peak_vram_mb()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_item_ms = elapsed_ms / len(target_items)

            del input_ids, attention_mask

            for row_idx, item in enumerate(target_items):
                raw_gen = [int(t) for t in gen_cpu[row_idx]]
                # Trim tokens after the first EOS token if present.
                if eos_id is not None and int(eos_id) in raw_gen:
                    eos_pos = raw_gen.index(int(eos_id))
                    trimmed_gen = raw_gen[: eos_pos + 1]
                else:
                    trimmed_gen = raw_gen

                decoded = self._tokenizer.decode(trimmed_gen, skip_special_tokens=True)
                parsed_ans = extract_gsm8k_answer(decoded)
                pred_label = parsed_ans if parsed_ans is not None else ""

                top20_ids = (
                    [int(x) for x in capture.first_step_top20_ids[row_idx]]
                    if capture.first_step_top20_ids is not None
                    else []
                )
                top20_logits = (
                    [float(x) for x in capture.first_step_top20_logits[row_idx]]
                    if capture.first_step_top20_logits is not None
                    else []
                )

                n_steps = len(trimmed_gen)
                step_top5_ids = capture.step_top5_ids[row_idx][:n_steps]
                step_top5_vals = capture.step_top5_logits[row_idx][:n_steps]

                record = TraceRecord(
                    run_id=spec.run_id,
                    model_id=self._status.resolved_model_id,
                    backend="hf",
                    kernel=self._verified_kernel,
                    dtype=str(self._dtype).replace("torch.", ""),
                    batch_size=batch_size,
                    neighbor_regime=spec.neighbor_regime,
                    dataset=item.dataset,
                    item_id=item.item_id,
                    prompt_sha256=item.prompt_sha256,
                    prompt_len_tokens=len(raw_seqs[row_idx]),
                    pred_label=pred_label,
                    gold_label=item.gold_label,
                    is_correct=(pred_label == item.gold_label),
                    top20_token_ids=top20_ids,
                    top20_logits=top20_logits,
                    logit_margin=compute_logit_margin(top20_logits),
                    generated_token_ids=trimmed_gen,
                    wall_ms=per_item_ms,
                    peak_vram_mb=peak_vram_mb,
                    step_top5_token_ids=step_top5_ids,
                    step_top5_logits=step_top5_vals,
                )
                records.append(record)
                if on_record is not None:
                    on_record(record)

        return records

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._status = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
