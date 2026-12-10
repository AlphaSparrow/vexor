"""Trace schema, JSONL serialization, and hardware/run metadata utilities for Vexor."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class TraceRecord:
    """Single item execution trace produced by a Vexor inference run."""

    run_id: str
    model_id: str
    backend: str
    kernel: str
    dtype: str
    batch_size: int
    neighbor_regime: str
    dataset: str
    item_id: str
    prompt_sha256: str
    prompt_len_tokens: int
    pred_label: str
    gold_label: str
    is_correct: bool
    top20_token_ids: list[int]
    top20_logits: list[float]
    logit_margin: float
    generated_token_ids: list[int] | None
    wall_ms: float
    peak_vram_mb: float
    option_logits: dict[str, float] | None = None
    option_logit_margin: float | None = None
    raw_pred_label: str | None = None
    step_top5_token_ids: list[list[int]] | None = None
    step_top5_logits: list[list[float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceRecord:
        """Deserialize a dictionary into a TraceRecord."""
        return cls(
            run_id=str(data["run_id"]),
            model_id=str(data["model_id"]),
            backend=str(data["backend"]),
            kernel=str(data["kernel"]),
            dtype=str(data["dtype"]),
            batch_size=int(data["batch_size"]),
            neighbor_regime=str(data["neighbor_regime"]),
            dataset=str(data["dataset"]),
            item_id=str(data["item_id"]),
            prompt_sha256=str(data["prompt_sha256"]),
            prompt_len_tokens=int(data["prompt_len_tokens"]),
            pred_label=str(data["pred_label"]),
            gold_label=str(data["gold_label"]),
            is_correct=bool(data["is_correct"]),
            top20_token_ids=[int(x) for x in data["top20_token_ids"]],
            top20_logits=[float(x) for x in data["top20_logits"]],
            logit_margin=float(data["logit_margin"]),
            generated_token_ids=(
                [int(x) for x in data["generated_token_ids"]]
                if data.get("generated_token_ids") is not None
                else None
            ),
            wall_ms=float(data["wall_ms"]),
            peak_vram_mb=float(data["peak_vram_mb"]),
            option_logits=(
                {str(k): float(v) for k, v in data["option_logits"].items()}
                if data.get("option_logits") is not None
                else None
            ),
            option_logit_margin=(
                float(data["option_logit_margin"])
                if data.get("option_logit_margin") is not None
                else None
            ),
            raw_pred_label=(
                str(data["raw_pred_label"])
                if data.get("raw_pred_label") is not None
                else None
            ),
            step_top5_token_ids=(
                [[int(t) for t in step] for step in data["step_top5_token_ids"]]
                if data.get("step_top5_token_ids") is not None
                else None
            ),
            step_top5_logits=(
                [[float(v) for v in step] for step in data["step_top5_logits"]]
                if data.get("step_top5_logits") is not None
                else None
            ),
        )


@dataclass(slots=True)
class RunMetadata:
    """Hardware, software, git, and configuration metadata for a Vexor run."""

    run_id: str
    created_utc: str
    gpu_name: str
    cuda_version: str | None
    torch_version: str
    transformers_version: str
    python_version: str
    git_commit_sha: str
    config: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMetadata:
        """Deserialize a dictionary into RunMetadata."""
        return cls(
            run_id=str(data["run_id"]),
            created_utc=str(data["created_utc"]),
            gpu_name=str(data["gpu_name"]),
            cuda_version=(
                str(data["cuda_version"]) if data.get("cuda_version") is not None else None
            ),
            torch_version=str(data["torch_version"]),
            transformers_version=str(data["transformers_version"]),
            python_version=str(data["python_version"]),
            git_commit_sha=str(data["git_commit_sha"]),
            config=dict(data.get("config", {})),
            extra=dict(data.get("extra", {})),
        )


def compute_logit_margin(logits: list[float]) -> float:
    """Return top-1 minus top-2 logit margin from descending sorted logits."""
    if len(logits) < 2:
        return 0.0
    return float(logits[0] - logits[1])


def write_trace_records(
    path: str | Path,
    records: list[TraceRecord],
    *,
    append: bool = False,
) -> None:
    """Write or append TraceRecord items as JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=True) + "\n")


def append_trace_record(path: str | Path, record: TraceRecord) -> None:
    """Append a single TraceRecord to a JSONL file and flush immediately."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record.to_dict(), ensure_ascii=True) + "\n")


def read_trace_records(path: str | Path) -> list[TraceRecord]:
    """Read all TraceRecord entries from a JSONL file."""
    target = Path(path)
    records: list[TraceRecord] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {target}:{line_num}: {exc}") from exc
            records.append(TraceRecord.from_dict(payload))
    return records


def load_completed_item_ids(path: str | Path) -> set[str]:
    """Return the set of item_id values already written to a JSONL trace."""
    target = Path(path)
    if not target.exists():
        return set()
    return {record.item_id for record in read_trace_records(target)}


def write_run_meta(path: str | Path, meta: RunMetadata) -> None:
    """Write RunMetadata as formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta.to_dict(), handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def read_run_meta(path: str | Path) -> RunMetadata:
    """Read RunMetadata from JSON."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        return RunMetadata.from_dict(json.load(handle))


def get_git_commit_sha(cwd: str | Path | None = None) -> str:
    """Return current HEAD commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def collect_run_metadata(
    run_id: str,
    config: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
    repo_root: str | Path | None = None,
) -> RunMetadata:
    """Collect GPU, CUDA, PyTorch, Transformers, Python, and git metadata."""
    gpu_name = "cpu"
    cuda_version: str | None = None
    torch_version = "unavailable"
    transformers_version = "unavailable"

    try:
        import torch

        torch_version = str(torch.__version__)
        cuda_version = str(torch.version.cuda) if torch.version.cuda else None
        if torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    try:
        import transformers

        transformers_version = str(transformers.__version__)
    except Exception:
        pass

    return RunMetadata(
        run_id=run_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        gpu_name=gpu_name,
        cuda_version=cuda_version,
        torch_version=torch_version,
        transformers_version=transformers_version,
        python_version=platform.python_version(),
        git_commit_sha=get_git_commit_sha(repo_root),
        config=config,
        extra=dict(extra) if extra is not None else {},
    )
