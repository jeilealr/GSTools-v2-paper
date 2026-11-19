#!/usr/bin/env python3
"""Minimal isolated pre-DS SG-trend hook for Roussillon INV1 v2.1.

Install on the original helper module BEFORE benchmark_case.run executes.
The helper's normal fill_nan_2d has already completed when simulate_layer
receives `trend`; changing it here guarantees inversion of exactly what the
unmodified RAW path would send to condition_grid_for_layer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


VARIANTS = ("RAW", "INV1")


def _digest(x: np.ndarray) -> str:
    a = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("ascii"))
    h.update(a.dtype.str.encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def install(h, *, variant: str, trace_path: str | Path, layer_start: int = 0):
    """Patch ONLY h.simulate_layer in memory; no repository source is changed.

    The original helper must be the frozen, SHA-verified H1/M2 helper.
    All newly authorized M2/H1/H2 and C1 runs use native active masking.
    An unmasked H0 run is intentionally rejected pending a separate contract.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown SG trend variant: {variant!r}")
    if hasattr(h, "_inv1_trend_hook_state"):
        raise RuntimeError("Trend hook already installed; refusing double inversion")
    path = Path(trace_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write("")  # reserve an empty, unique trace file before executing DS

    original = h.simulate_layer
    state = SimpleNamespace(variant=variant, calls=0, trace_path=str(path),
                            original_function=original)

    def wrapped(ti, args, trend, rotation, facies_condition, seed, active_mask=None):
        if active_mask is None:
            raise RuntimeError("INV1 hook requires explicit active mask; never run H0 with this hook")
        mask = np.asarray(active_mask, dtype=bool)
        raw = np.asarray(trend, dtype=np.float64)
        if raw.ndim != 2 or raw.shape != mask.shape:
            raise AssertionError(f"Trend/mask shape mismatch: {raw.shape} vs {mask.shape}")
        if not np.isfinite(raw[mask]).all():
            raise AssertionError("Historical fill_nan_2d did not produce finite active trend")

        if variant == "INV1":
            changed = raw.copy()
            changed[mask] = 1.0 - raw[mask]
            if not np.array_equal(changed[~mask], raw[~mask], equal_nan=True):
                raise AssertionError("Inactive trend cells changed")
            residual = np.max(np.abs(changed[mask] + raw[mask] - 1.0)) if mask.any() else 0.0
            if residual > 1e-12:
                raise AssertionError(f"SG complement failed: {residual}")
        else:
            changed = raw.copy()

        if not np.isfinite(changed[mask]).all():
            raise AssertionError("Nonfinite values reached active SG conditions")
        obs = raw[mask]
        new = changed[mask]
        check = {
            "variant": variant,
            "call_index": state.calls,
            "layer_index": int(layer_start + state.calls),
            "seed": int(seed),
            "shape_yx": list(raw.shape),
            "active_cells": int(mask.sum()),
            "source_postfill_sha256": _digest(raw),
            "kernel_input_sha256": _digest(changed),
            "active_raw_min": float(obs.min()) if obs.size else None,
            "active_raw_max": float(obs.max()) if obs.size else None,
            "active_kernel_min": float(new.min()) if new.size else None,
            "active_kernel_max": float(new.max()) if new.size else None,
            "active_raw_below_zero": int(np.count_nonzero(obs < 0)),
            "active_raw_above_one": int(np.count_nonzero(obs > 1)),
            "active_kernel_below_zero": int(np.count_nonzero(new < 0)),
            "active_kernel_above_one": int(np.count_nonzero(new > 1)),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(check, sort_keys=True, allow_nan=False) + "\n")
        state.calls += 1
        return original(ti, args, changed, rotation, facies_condition, seed,
                        active_mask=active_mask)

    h.simulate_layer = wrapped
    h._inv1_trend_hook_state = state
    return state
