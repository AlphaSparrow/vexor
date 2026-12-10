"""Unit tests for left-padding alignment, position_ids equivalence, and kernel verification."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from vexor.backends.hf import (
    TopKCaptureLogitsProcessor,
    left_pad_batch,
    parse_neighbor_length,
    probe_sdpa_backend,
    verify_model_attention_dispatch,
)


def test_left_pad_batch_alignment_and_position_ids() -> None:
    seqs = [
        [10, 11, 12],
        [20, 21, 22, 23, 24],
        [30],
    ]
    input_ids, attention_mask, position_ids = left_pad_batch(seqs, pad_token_id=99)

    assert input_ids.shape == (3, 5)
    assert attention_mask.shape == (3, 5)
    assert position_ids.shape == (3, 5)

    assert input_ids[0].tolist() == [99, 99, 10, 11, 12]
    assert attention_mask[0].tolist() == [0, 0, 1, 1, 1]
    assert position_ids[0].tolist() == [0, 0, 0, 1, 2]

    assert input_ids[1].tolist() == [20, 21, 22, 23, 24]
    assert attention_mask[1].tolist() == [1, 1, 1, 1, 1]
    assert position_ids[1].tolist() == [0, 1, 2, 3, 4]

    assert input_ids[2].tolist() == [99, 99, 99, 99, 30]
    assert attention_mask[2].tolist() == [0, 0, 0, 0, 1]
    assert position_ids[2].tolist() == [0, 0, 0, 0, 0]


def test_left_pad_neighbor_perturbation_preserves_target_tokens_and_positions() -> None:
    target = list(range(10, 70))  # 60 tokens
    short_neighbor = [5] * 20
    long_neighbor = [7] * 400

    ids_single, mask_single, pos_single = left_pad_batch([target], pad_token_id=0)
    ids_short, mask_short, pos_short = left_pad_batch(
        [target] + [short_neighbor] * 7, pad_token_id=0
    )
    ids_long, mask_long, pos_long = left_pad_batch(
        [target] + [long_neighbor] * 7, pad_token_id=0
    )

    assert ids_short.shape == (8, 60)
    assert ids_long.shape == (8, 400)

    # Target row suffix must be bit-identical in tokens, mask=1, and position_ids [0..59].
    assert torch.equal(ids_single[0], ids_short[0])
    assert torch.equal(pos_single[0], pos_short[0])

    suffix = slice(-len(target), None)
    assert torch.equal(ids_single[0], ids_long[0, suffix])
    assert torch.equal(mask_single[0], mask_long[0, suffix])
    assert torch.equal(pos_single[0], pos_long[0, suffix])
    assert torch.all(mask_long[0, : -len(target)] == 0)


def test_toy_transformer_left_padding_numerical_equivalence() -> None:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(cfg).eval()

    target = [11, 22, 33, 44, 55, 66]
    long_neighbor = [9] * 25

    ids_b1, mask_b1, pos_b1 = left_pad_batch([target], pad_token_id=0)
    ids_b4, mask_b4, pos_b4 = left_pad_batch(
        [target, long_neighbor, [3, 4], long_neighbor], pad_token_id=0
    )

    with torch.inference_mode():
        logits_b1 = model(
            input_ids=ids_b1,
            attention_mask=mask_b1,
            position_ids=pos_b1,
            use_cache=False,
            logits_to_keep=1,
        ).logits[0, -1]
        logits_b4 = model(
            input_ids=ids_b4,
            attention_mask=mask_b4,
            position_ids=pos_b4,
            use_cache=False,
            logits_to_keep=1,
        ).logits[0, -1]

    assert torch.allclose(logits_b1, logits_b4, atol=1e-5, rtol=1e-5)


def test_verify_model_attention_dispatch_eager_vs_sdpa() -> None:
    torch.manual_seed(0)
    cfg_eager = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    cfg_eager._attn_implementation = "eager"
    model_eager = Qwen2ForCausalLM(cfg_eager).eval()
    info_eager = verify_model_attention_dispatch(
        model_eager,
        verified_kernel="eager",
        sdp_backend=None,
        device=torch.device("cpu"),
    )
    assert info_eager["probe_sdpa_calls"] == 0

    with pytest.raises(RuntimeError, match="Expected SDPA dispatch"):
        verify_model_attention_dispatch(
            model_eager,
            verified_kernel="sdpa_math",
            sdp_backend=None,
            device=torch.device("cpu"),
        )

    cfg_sdpa = Qwen2Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    cfg_sdpa._attn_implementation = "sdpa"
    model_sdpa = Qwen2ForCausalLM(cfg_sdpa).eval()
    _, sdp_math_backend, _ = probe_sdpa_backend(
        "sdpa_math",
        strict_kernel=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    info_sdpa = verify_model_attention_dispatch(
        model_sdpa,
        verified_kernel="sdpa_math",
        sdp_backend=sdp_math_backend,
        device=torch.device("cpu"),
    )
    assert info_sdpa["probe_sdpa_calls"] >= 1


def test_strict_kernel_rejects_unavailable_cpu_flash() -> None:
    with pytest.raises(RuntimeError, match="requires CUDA"):
        probe_sdpa_backend(
            "sdpa_flash",
            strict_kernel=True,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


def test_topk_capture_logits_processor() -> None:
    proc = TopKCaptureLogitsProcessor(batch_size=2)
    input_ids = torch.zeros((2, 4), dtype=torch.long)
    scores_step0 = torch.arange(60, dtype=torch.float32).repeat(2, 1)
    scores_step1 = torch.arange(60, 0, -1, dtype=torch.float32).repeat(2, 1)

    out0 = proc(input_ids, scores_step0)
    out1 = proc(input_ids, scores_step1)

    assert torch.equal(out0, scores_step0)
    assert torch.equal(out1, scores_step1)
    assert proc.first_step_top20_ids is not None
    assert len(proc.first_step_top20_ids[0]) == 20
    assert proc.first_step_top20_ids[0][0] == 59
    assert len(proc.step_top5_ids[0]) == 2
    assert proc.step_top5_ids[0][1] == [0, 1, 2, 3, 4]


def test_parse_neighbor_length() -> None:
    assert parse_neighbor_length("none") == 0
    assert parse_neighbor_length("short_20") == 20
    assert parse_neighbor_length("long_400") == 400
    with pytest.raises(ValueError, match="Unknown neighbor_regime"):
        parse_neighbor_length("invalid_regime")
