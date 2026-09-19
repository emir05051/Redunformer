from __future__ import annotations

import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = 3

ALL_HARNESS_TASKS = [
    "hellaswag",
    "lambada",
    "piqa",
    "winogrande",
    "arc_easy",
    "arc_challenge",
]


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "--")


def ratio_seed_suffix(ratio: float, seed: int) -> str:
    return f"r{ratio:.4f}_seed{seed}"


def resolve_seeds(seed: int | None, seeds: list[int] | None) -> list[int]:
    if seed is not None and seeds:
        raise ValueError("Use either --seed or --seeds, not both")
    if seeds:
        return list(dict.fromkeys(seeds))
    return [42 if seed is None else seed]


def parse_float_values(values: Iterable[str | float] | None, default: list[float]) -> list[float]:
    if values is None:
        return list(default)
    parsed: list[float] = []
    for value in values:
        if isinstance(value, float):
            parsed.append(value)
            continue
        for part in str(value).split(","):
            part = part.strip()
            if part:
                parsed.append(float(part))
    return parsed


def resolve_harness_tasks(tasks: list[str] | None) -> list[str]:
    if not tasks:
        return list(ALL_HARNESS_TASKS)

    flattened: list[str] = []
    for item in tasks:
        flattened.extend(part.strip() for part in item.split(",") if part.strip())

    if "all" in flattened:
        return list(ALL_HARNESS_TASKS)

    unknown = sorted(set(flattened) - set(ALL_HARNESS_TASKS))
    if unknown:
        choices = ", ".join(ALL_HARNESS_TASKS)
        raise ValueError(f"Unknown lm-eval task(s): {unknown}. Available: {choices}, or 'all'.")

    return list(dict.fromkeys(flattened))


def ratio_selected(
    requested_ratio: float, selected_ratios: Iterable[float], tolerance: float = 1e-9
) -> bool:
    return any(abs(requested_ratio - candidate) <= tolerance for candidate in selected_ratios)


def current_command() -> str:
    return shlex.join([sys.executable, *sys.argv])


def current_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path: str | Path, value) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return destination


def evaluation_metrics(metrics: dict) -> dict:
    return {
        "loss": metrics.get("loss"),
        "perplexity": metrics.get("perplexity"),
        "tokens": metrics.get("tokens"),
        "lm_harness": metrics.get("lm_harness") or {},
    }


def build_experiment_result(
    *,
    result_type: str,
    model: str,
    model_revision: str | None,
    quantization: str,
    dataset: str,
    metrics: dict,
    plan=None,
    eligible_layers=(),
    harness_enabled: bool = False,
    harness_tasks=(),
    measurement: dict | None = None,
    recovery: dict | None = None,
    training: dict | None = None,
    training_dataset: dict | None = None,
    hardware_device: str | None = None,
) -> dict:
    if result_type not in {"baseline", "pruning", "recovery"}:
        raise ValueError(f"Unknown result type: {result_type}")
    if (plan is None) != (result_type == "baseline"):
        raise ValueError("Pruning and recovery require a plan; baseline must not have one")
    if (recovery is not None) != (result_type == "recovery"):
        raise ValueError("Only recovery results must include recovery comparisons")
    method = plan.method if plan is not None else "baseline"
    uses_measurement = method in {"similarity", "gradient"}
    measurement_config = None
    if uses_measurement:
        supplied = measurement or {}
        measurement_config = {
            "num_batches": supplied.get("num_batches"),
            "max_length": supplied.get("max_length"),
            "file": supplied.get("file"),
            "absolute_similarity": (
                supplied.get("absolute_similarity", True) if method == "similarity" else None
            ),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "result_type": result_type,
        "model": model,
        "model_revision": model_revision,
        "quantization": quantization,
        "dataset": dataset,
        "evaluation_split": "test",
        "calibration_split": "validation" if uses_measurement else None,
        "pruning_method": method,
        "requested_pruning_ratio": plan.requested_ratio if plan is not None else 0.0,
        "actual_pruning_ratio": plan.actual_ratio if plan is not None else 0.0,
        "seed": plan.seed if plan is not None else None,
        "eligible_layers": list(plan.eligible_layers if plan is not None else eligible_layers),
        "selected_heads": (
            {str(layer): heads for layer, heads in sorted(plan.selected_heads.items())}
            if plan is not None
            else {}
        ),
        "metrics": evaluation_metrics(metrics),
        "harness_enabled": harness_enabled,
        "harness_tasks": list(harness_tasks) if harness_enabled else [],
        "measurement": measurement_config,
        "recovery": (
            {
                "baseline": evaluation_metrics(recovery["baseline"]),
                "pruned": evaluation_metrics(recovery["pruned"]),
                "loss_recovered_percent": recovery.get("loss_recovered_percent"),
            }
            if recovery is not None
            else None
        ),
        "training": training,
        "training_dataset": training_dataset,
        "hardware_device": hardware_device,
        "command": current_command(),
        "git_commit": current_git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
