"""Abstract backend interface and execution specification for Vexor."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vexor.datasets import DatasetItem
from vexor.schema import TraceRecord


@dataclass(slots=True)
class RunSpec:
    """Normalized execution specification for a single backend run."""

    run_id: str
    model_id: str
    backend: str
    kernel: str
    dtype: str = "float16"
    batch_size: int = 1
    neighbor_regime: str = "none"
    max_input_tokens: int = 512
    max_new_tokens: int = 256
    seed: int = 42
    strict_kernel: bool = False
    n_parallel: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BackendStatus:
    """Resolved runtime facts captured after backend initialization."""

    resolved_model_id: str
    requested_model_id: str
    verified_kernel: str
    fallback_reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(ABC):
    """Abstract inference backend for execution-path differential evaluation."""

    @abstractmethod
    def prepare(self, spec: RunSpec) -> BackendStatus:
        """Load model/runtime resources and verify execution path."""

    @abstractmethod
    def run_items(
        self,
        items: Sequence[DatasetItem],
        spec: RunSpec,
        *,
        on_record: Callable[[TraceRecord], None] | None = None,
    ) -> list[TraceRecord]:
        """Run greedy inference on `items` and return TraceRecord objects."""

    @abstractmethod
    def close(self) -> None:
        """Release model weights and clear GPU/host caches."""
