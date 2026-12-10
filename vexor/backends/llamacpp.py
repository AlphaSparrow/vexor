"""llama.cpp CUDA F16 backend wrapper with graceful skip and logit capture."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from vexor.backends.base import Backend, BackendStatus, RunSpec
from vexor.datasets import DatasetItem, extract_gsm8k_answer
from vexor.schema import TraceRecord, compute_logit_margin

logger = logging.getLogger(__name__)


class LlamaCppUnavailableError(RuntimeError):
    """Raised when llama-server/llama-cli or F16 GGUF model artifacts are missing."""


def format_llamacpp_setup_instructions(model_id: str, gguf_path: str | None) -> str:
    """Return exact build and F16 GGUF conversion/download commands."""
    target_gguf = gguf_path or f"models/{model_id.split('/')[-1].lower()}-f16.gguf"
    return (
        "llama.cpp CUDA F16 prerequisites missing. To enable Axis C:\n"
        "  1) Build llama.cpp with CUDA:\n"
        "     git clone https://github.com/ggml-org/llama.cpp\n"
        "     cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release\n"
        "     cmake --build llama.cpp/build --config Release --target llama-server llama-cli -j\n"
        "     Add llama.cpp/build/bin/Release (or llama.cpp/build/bin) to PATH.\n"
        "  2) Obtain an F16 GGUF (no quantization):\n"
        f"     hf download {model_id} --local-dir models/hf_src\n"
        f"     python llama.cpp/convert_hf_to_gguf.py models/hf_src --outtype f16 --outfile {target_gguf}\n"
        f"  3) Set gguf_path: {target_gguf} in configs/runtime_diff.yaml."
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def _get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


class LlamaCppBackend(Backend):
    """Execution backend wrapping llama-server with CUDA offloading and F16 GGUF."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._base_url: str = ""
        self._status: BackendStatus | None = None
        self._gguf_path: Path | None = None

    @property
    def status(self) -> BackendStatus | None:
        """Return resolved llama.cpp backend status."""
        return self._status

    def prepare(self, spec: RunSpec) -> BackendStatus:
        self.close()
        server_bin = spec.extra.get("llama_server_bin") or os.environ.get("LLAMA_SERVER_BIN")
        if not server_bin:
            server_bin = shutil.which("llama-server") or shutil.which("llama-server.exe")

        cli_bin = shutil.which("llama-cli") or shutil.which("llama-cli.exe")
        raw_gguf = spec.extra.get("gguf_path") or os.environ.get("VEXOR_GGUF_PATH")
        gguf_file = Path(raw_gguf) if raw_gguf else None

        missing_parts: list[str] = []
        if not server_bin and not cli_bin:
            missing_parts.append("neither `llama-server` nor `llama-cli` found on PATH")
        elif not server_bin:
            missing_parts.append("`llama-server` not found on PATH (needed for batched/logit API)")
        if gguf_file is None or not gguf_file.exists():
            missing_parts.append(f"F16 GGUF model not found ({raw_gguf or 'unset'})")

        if missing_parts:
            instructions = format_llamacpp_setup_instructions(spec.model_id, raw_gguf)
            raise LlamaCppUnavailableError(
                f"Skipping llama.cpp run ({'; '.join(missing_parts)}).\n{instructions}"
            )

        assert server_bin is not None and gguf_file is not None
        self._gguf_path = gguf_file
        port = _find_free_port()
        self._base_url = f"http://127.0.0.1:{port}"
        n_parallel = max(1, int(spec.n_parallel))
        ctx_per_slot = spec.max_input_tokens + spec.max_new_tokens + 64
        total_ctx = ctx_per_slot * n_parallel

        cmd = [
            str(server_bin),
            "-m",
            str(gguf_file),
            "-ngl",
            str(spec.extra.get("n_gpu_layers", 99)),
            "-np",
            str(n_parallel),
            "-c",
            str(total_ctx),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        logger.info("Starting llama-server: %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + 60.0
        ready = False
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr_text = ""
                if self._proc.stderr is not None:
                    stderr_text = self._proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}: {stderr_text}"
                )
            try:
                health = _get_json(f"{self._base_url}/health", timeout=2.0)
                if health.get("status") in {"ok", "no slot available"}:
                    ready = True
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(0.5)

        if not ready:
            self.close()
            raise RuntimeError("Timed out waiting for llama-server /health readiness.")

        self._status = BackendStatus(
            resolved_model_id=str(gguf_file),
            requested_model_id=spec.model_id,
            verified_kernel=f"llama_cuda_f16_np{n_parallel}",
            extra={"llama_server_bin": str(server_bin), "n_parallel": n_parallel},
        )
        return self._status

    def _tokenize(self, text: str) -> list[int]:
        resp = _post_json(f"{self._base_url}/tokenize", {"content": text})
        return [int(t) for t in resp.get("tokens", [])]

    def _query_one(self, item: DatasetItem, spec: RunSpec) -> TraceRecord:
        assert self._status is not None
        is_mcq = item.choices is not None
        n_predict = 1 if is_mcq else spec.max_new_tokens
        prompt_tokens = self._tokenize(item.prompt)

        payload = {
            "prompt": item.prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "seed": spec.seed,
            "n_probs": 20,
            "cache_prompt": False,
        }
        t0 = time.perf_counter()
        resp = _post_json(f"{self._base_url}/completion", payload, timeout=180.0)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        content = str(resp.get("content", ""))
        probs_list = resp.get("completion_probabilities") or []
        top20_ids: list[int] = []
        top20_logits: list[float] = []
        if probs_list:
            first_step = probs_list[0]
            top_entries = first_step.get("top_logprobs") or first_step.get("probs") or []
            for entry in top_entries[:20]:
                if "id" in entry:
                    top20_ids.append(int(entry["id"]))
                else:
                    tok_str = str(entry.get("tok_str", ""))
                    enc = self._tokenize(tok_str)
                    top20_ids.append(enc[0] if enc else -1)

                if "logprob" in entry:
                    top20_logits.append(float(entry["logprob"]))
                else:
                    p = max(float(entry.get("prob", 1e-12)), 1e-12)
                    top20_logits.append(float(math.log(p)))

        if is_mcq:
            assert item.choices is not None
            # Map generated text or top probabilities to valid option labels.
            pred_label = ""
            stripped = content.strip().upper()
            if stripped and stripped[0] in item.choices:
                pred_label = stripped[0]
            gen_ids = None
        else:
            parsed = extract_gsm8k_answer(content)
            pred_label = parsed if parsed is not None else ""
            gen_ids = self._tokenize(content)

        return TraceRecord(
            run_id=spec.run_id,
            model_id=self._status.resolved_model_id,
            backend="llamacpp",
            kernel=self._status.verified_kernel,
            dtype="float16",
            batch_size=max(1, int(spec.n_parallel)),
            neighbor_regime=spec.neighbor_regime,
            dataset=item.dataset,
            item_id=item.item_id,
            prompt_sha256=item.prompt_sha256,
            prompt_len_tokens=len(prompt_tokens),
            pred_label=pred_label,
            gold_label=item.gold_label,
            is_correct=(pred_label == item.gold_label),
            top20_token_ids=top20_ids,
            top20_logits=top20_logits,
            logit_margin=compute_logit_margin(top20_logits),
            generated_token_ids=gen_ids,
            wall_ms=wall_ms,
            peak_vram_mb=0.0,
            raw_pred_label=content.strip() if is_mcq else None,
        )

    def run_items(
        self,
        items: Sequence[DatasetItem],
        spec: RunSpec,
        *,
        on_record: Callable[[TraceRecord], None] | None = None,
    ) -> list[TraceRecord]:
        if self._proc is None or self._status is None:
            raise RuntimeError("LlamaCppBackend.prepare(spec) must be called before run_items().")

        n_parallel = max(1, int(spec.n_parallel))
        records: list[TraceRecord] = []
        if n_parallel == 1:
            for item in items:
                rec = self._query_one(item, spec)
                records.append(rec)
                if on_record is not None:
                    on_record(rec)
            return records

        with ThreadPoolExecutor(max_workers=n_parallel) as pool:
            for rec in pool.map(lambda it: self._query_one(it, spec), items):
                records.append(rec)
                if on_record is not None:
                    on_record(rec)
        return records

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
        self._status = None
