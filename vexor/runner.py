"""Resumable, memory-safe CLI runner for Vexor execution-path experiments."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import yaml

from vexor.backends.base import Backend, RunSpec
from vexor.backends.hf import HFBackend
from vexor.backends.llamacpp import LlamaCppBackend, LlamaCppUnavailableError
from vexor.datasets import (
    DEFAULT_SEED,
    DatasetItem,
    load_benchmark_dataset,
    save_prompt_manifest,
    verify_prompt_manifest,
)
from vexor.schema import (
    append_trace_record,
    collect_run_metadata,
    load_completed_item_ids,
    write_run_meta,
)

logger = logging.getLogger("vexor.runner")

_ALLOWED_DTYPES = {"float16", "fp16", "bfloat16", "bf16"}


def slugify_model_id(model_id: str) -> str:
    """Convert a HuggingFace model identifier into a filesystem-safe slug."""
    tail = model_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "_", tail).strip("_")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load and validate an experiment YAML configuration."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {cfg_path} must be a YAML mapping.")
    validate_config(raw)
    return raw


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate required fields and enforce FP16/BF16-only constraints."""
    for req in ("experiment_name", "datasets", "runs"):
        if req not in cfg or not cfg[req]:
            raise ValueError(f"Config missing required non-empty key: {req!r}")

    if not isinstance(cfg["datasets"], list):
        raise ValueError("'datasets' must be a list of {name, limit} mappings.")
    if not isinstance(cfg["runs"], list):
        raise ValueError("'runs' must be a list of run specifications.")

    for ds_entry in cfg["datasets"]:
        if not isinstance(ds_entry, dict) or "name" not in ds_entry:
            raise ValueError(f"Invalid dataset entry: {ds_entry!r}")

    for run_entry in cfg["runs"]:
        if not isinstance(run_entry, dict):
            raise ValueError(f"Invalid run entry: {run_entry!r}")
        for key in ("run_id", "backend", "kernel"):
            if key not in run_entry:
                raise ValueError(f"Run entry missing required key {key!r}: {run_entry!r}")
        dtype = str(run_entry.get("dtype", "float16")).strip().lower()
        if dtype not in _ALLOWED_DTYPES:
            raise ValueError(
                f"Disallowed dtype {dtype!r} in run {run_entry['run_id']!r}; "
                "Vexor holds weights in FP16/BF16 only (no quantization)."
            )


def expand_run_specs(cfg: dict[str, Any]) -> list[tuple[RunSpec, dict[str, Any]]]:
    """Expand `models` x `runs` config entries into concrete RunSpec objects."""
    seed = int(cfg.get("seed", DEFAULT_SEED))
    max_input_tokens = int(cfg.get("max_input_tokens", 512))
    max_new_tokens = int(cfg.get("max_new_tokens", 256))
    default_models: list[str] = list(cfg.get("models", []))

    expanded: list[tuple[RunSpec, dict[str, Any]]] = []
    for raw_run in cfg["runs"]:
        run_models = (
            [str(raw_run["model_id"])]
            if "model_id" in raw_run
            else default_models
        )
        if not run_models:
            raise ValueError(
                f"No model_id specified in run {raw_run['run_id']!r} or top-level 'models'."
            )

        for model_id in run_models:
            slug = slugify_model_id(model_id)
            raw_id = str(raw_run["run_id"])
            run_id = raw_id.format(model_slug=slug) if "{model_slug}" in raw_id else (
                raw_id if len(run_models) == 1 else f"{raw_id}__{slug}"
            )
            extra = dict(raw_run.get("extra", {}))
            for passthrough in ("gguf_path", "llama_server_bin", "n_gpu_layers"):
                if passthrough in raw_run:
                    extra[passthrough] = raw_run[passthrough]

            spec = RunSpec(
                run_id=run_id,
                model_id=model_id,
                backend=str(raw_run["backend"]).strip().lower(),
                kernel=str(raw_run["kernel"]).strip().lower(),
                dtype=str(raw_run.get("dtype", "float16")).strip().lower(),
                batch_size=int(raw_run.get("batch_size", 1)),
                neighbor_regime=str(raw_run.get("neighbor_regime", "none")),
                max_input_tokens=int(raw_run.get("max_input_tokens", max_input_tokens)),
                max_new_tokens=int(raw_run.get("max_new_tokens", max_new_tokens)),
                seed=seed,
                strict_kernel=bool(raw_run.get("strict_kernel", False)),
                n_parallel=int(raw_run.get("n_parallel", 1)),
                extra=extra,
            )
            expanded.append((spec, raw_run))
    return expanded


def _make_backend(backend_name: str) -> Backend:
    if backend_name == "hf":
        return HFBackend()
    if backend_name == "llamacpp":
        return LlamaCppBackend()
    raise ValueError(f"Unsupported backend {backend_name!r}; expected 'hf' or 'llamacpp'.")


def _set_deterministic_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_items_for_run(
    datasets_by_name: dict[str, list[DatasetItem]],
    raw_run: dict[str, Any],
) -> list[DatasetItem]:
    allowed_datasets = raw_run.get("datasets")
    per_run_limit = raw_run.get("limit")
    selected: list[DatasetItem] = []

    for ds_name, items in datasets_by_name.items():
        if allowed_datasets is not None and ds_name not in allowed_datasets:
            continue
        subset = items[: int(per_run_limit)] if per_run_limit is not None else items
        selected.extend(subset)
    return selected


def run_experiment(
    cfg: dict[str, Any],
    *,
    limit_override: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    output_dir_override: str | Path | None = None,
    run_id_filter: set[str] | None = None,
) -> Path:
    """Execute or validate a configured Vexor sweep."""
    seed = int(cfg.get("seed", DEFAULT_SEED))
    _set_deterministic_seeds(seed)

    output_dir = Path(
        output_dir_override
        if output_dir_override is not None
        else cfg.get("output_dir", f"results/{cfg['experiment_name']}")
    )
    expanded = expand_run_specs(cfg)
    if run_id_filter:
        expanded = [(s, r) for s, r in expanded if s.run_id in run_id_filter]

    if dry_run:
        logger.info(
            "Dry run validated %d runs for experiment %r -> %s",
            len(expanded),
            cfg["experiment_name"],
            output_dir,
        )
        for spec, raw_run in expanded:
            ds_filter = raw_run.get("datasets", [d["name"] for d in cfg["datasets"]])
            logger.info(
                "  run_id=%s backend=%s kernel=%s model=%s dtype=%s B=%d neighbor=%s datasets=%s",
                spec.run_id,
                spec.backend,
                spec.kernel,
                spec.model_id,
                spec.dtype,
                spec.batch_size,
                spec.neighbor_regime,
                ds_filter,
            )
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    datasets_by_name: dict[str, list[DatasetItem]] = {}
    all_items: list[DatasetItem] = []
    for ds_entry in cfg["datasets"]:
        ds_name = str(ds_entry["name"]).strip().lower()
        ds_limit = limit_override if limit_override is not None else ds_entry.get("limit")
        items = load_benchmark_dataset(
            ds_name,
            limit=int(ds_limit) if ds_limit is not None else None,
            seed=seed,
        )
        datasets_by_name[ds_name] = items
        all_items.extend(items)

    manifest_path = output_dir / "prompt_manifest.json"
    if resume and manifest_path.exists() and limit_override is None:
        verify_prompt_manifest(all_items, manifest_path)
    else:
        save_prompt_manifest(all_items, manifest_path)

    for spec, raw_run in expanded:
        run_dir = output_dir / spec.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        trace_path = run_dir / "traces.jsonl"
        meta_path = run_dir / "run_meta.json"

        run_items = _select_items_for_run(datasets_by_name, raw_run)
        if resume and trace_path.exists():
            completed_ids = load_completed_item_ids(trace_path)
            pending_items = [it for it in run_items if it.item_id not in completed_ids]
            if not pending_items:
                logger.info(
                    "Skipping %s (all %d items already completed).",
                    spec.run_id,
                    len(run_items),
                )
                continue
            logger.info(
                "Resuming %s: %d completed, %d remaining.",
                spec.run_id,
                len(completed_ids),
                len(pending_items),
            )
        else:
            pending_items = run_items
            if trace_path.exists():
                trace_path.unlink()

        backend = _make_backend(spec.backend)
        try:
            try:
                status = backend.prepare(spec)
            except LlamaCppUnavailableError as exc:
                logger.warning("Skipping run %s: %s", spec.run_id, exc)
                meta = collect_run_metadata(
                    spec.run_id,
                    cfg,
                    extra={
                        "status": "skipped",
                        "skip_reason": str(exc),
                        "requested_model_id": spec.model_id,
                        "run_config": raw_run,
                    },
                )
                write_run_meta(meta_path, meta)
                continue

            meta = collect_run_metadata(
                spec.run_id,
                cfg,
                extra={
                    "status": "running",
                    "requested_model_id": status.requested_model_id,
                    "resolved_model_id": status.resolved_model_id,
                    "verified_kernel": status.verified_kernel,
                    "fallback_reason": status.fallback_reason,
                    "backend_extra": status.extra,
                    "run_config": raw_run,
                },
            )
            write_run_meta(meta_path, meta)

            records = backend.run_items(
                pending_items,
                spec,
                on_record=lambda rec, path=trace_path: append_trace_record(path, rec),
            )
            peak_vram = max((r.peak_vram_mb for r in records), default=0.0)
            avg_ms = (
                sum(r.wall_ms for r in records) / len(records) if records else 0.0
            )
            meta.extra["status"] = "completed"
            meta.extra["items_written"] = len(records)
            meta.extra["peak_vram_mb"] = round(peak_vram, 2)
            meta.extra["avg_wall_ms_per_item"] = round(avg_ms, 3)
            write_run_meta(meta_path, meta)
            logger.info(
                "Completed %s: items=%d verified_kernel=%s peak_vram=%.1f MB avg_ms=%.1f",
                spec.run_id,
                len(records),
                status.verified_kernel,
                peak_vram,
                avg_ms,
            )
        finally:
            backend.close()
            del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return output_dir


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `python -m vexor.runner`."""
    parser = argparse.ArgumentParser(
        prog="vexor.runner",
        description="Run deterministic execution-path differential sweeps for greedy LLM inference.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to experiment YAML configuration file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-dataset item cap overriding the YAML config.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run, skipping item_ids already present in traces.jsonl.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate YAML config and print expanded execution plan without running models.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory overriding config.output_dir.",
    )
    parser.add_argument(
        "--run-id",
        action="append",
        default=None,
        help="Optional run_id filter (repeatable) to execute a subset of runs.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    cfg = load_yaml_config(args.config)
    run_filter = set(args.run_id) if args.run_id else None
    run_experiment(
        cfg,
        limit_override=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
        output_dir_override=args.output_dir,
        run_id_filter=run_filter,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
