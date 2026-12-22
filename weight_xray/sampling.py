"""Read share and rough uncertainty of a sampled scan."""

from __future__ import annotations

from typing import Any

import numpy as np

# Two-sided 95 % t quantiles for 1..30 degrees of freedom.
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def describe_sampling(
    per_layer: list[dict[str, Any]],
    layers_total: int,
    dead_pct: float | None,
    partly_read: int = 0,
) -> dict[str, Any]:
    """
    How much of the model was read, and a rough 95 % range for the dead share.

    The range is a plain t / normal interval from the spread of the values that
    were read, with a finite-population correction. It is not a guarantee:
    collapse concentrated in unread layers or experts is invisible to it.
    """
    n = len(per_layer)
    read = sum(int(x.get("sampled_experts", 1)) for x in per_layer)
    total_in_read_layers = sum(int(x.get("total_experts", 1)) for x in per_layer)
    total = total_in_read_layers * max(layers_total, n) / n if n else 0.0
    share = read / total if total else 0.0
    complete = bool(n and n >= layers_total and read >= total_in_read_layers and not partly_read)
    out: dict[str, Any] = {
        "complete": complete,
        "layers_read": n,
        "layers_total": layers_total,
        "matrices_read": read,
        "matrices_total_est": int(round(total)),
        "read_share_pct": round(100.0 * share, 4),
        "partly_read_matrices": partly_read,
        "dead_pct_range_95": None,
        "range_method": None,
    }
    if complete or dead_pct is None or n == 0:
        return out

    half = 0.0
    method: str | None = None
    every_layer_has_spread = n >= layers_total and all(
        int(x.get("sampled_experts", 1)) >= min(2, int(x.get("total_experts", 1))) for x in per_layer
    )
    if every_layer_has_spread:
        # All layers read: only the unread experts inside each layer are unknown.
        weights = [
            float(x["neurons"]) / max(1, int(x["sampled_experts"])) * int(x["total_experts"])
            for x in per_layer
        ]
        total_w = sum(weights)
        variance = 0.0
        if total_w > 0:
            for weight, layer in zip(weights, per_layer):
                m, big_m = int(layer["sampled_experts"]), int(layer["total_experts"])
                values = layer.get("expert_dead_pcts") or []
                if m < big_m and len(values) > 1:
                    variance += (weight / total_w) ** 2 * (1 - m / big_m) * float(np.var(values, ddof=1)) / m
        half = 1.96 * variance**0.5
        method = "spread between read experts inside each layer"
    elif n > 1:
        values = [float(x.get("effective_dead_neuron_pct") or 0.0) for x in per_layer]
        t = _T95[n - 2] if n - 2 < len(_T95) else 1.96
        half = t * (max(0.0, 1 - share) * float(np.var(values, ddof=1)) / n) ** 0.5
        method = "spread between read layers"
    if half > 0 and method is not None:
        out["dead_pct_range_95"] = [round(max(0.0, dead_pct - half), 2), round(min(100.0, dead_pct + half), 2)]
        out["range_method"] = method
    return out


def sampling_note(info: dict[str, Any], dead_pct: float | None) -> str:
    """One sentence for the report: what was read and how uncertain the number is."""
    text = (
        f"Sample, not a full count: {info['read_share_pct']:.3g}% of expert matrices read "
        f"({info['matrices_read']:,} of about {info['matrices_total_est']:,}; "
        f"{info['layers_read']}/{info['layers_total']} layers)."
    )
    if info["partly_read_matrices"]:
        text += f" {info['partly_read_matrices']:,} of them were only partly read."
    if dead_pct is None:
        return text
    span = info["dead_pct_range_95"]
    if span is None:
        return text + " No uncertainty range can be derived from this sample; the unread part is unknown."
    return text + (
        f" Dead share {dead_pct:.2f}%, rough 95% range {span[0]:.2f}-{span[1]:.2f}% from the "
        f"{info['range_method']}. Not a guarantee: collapse outside the sample is invisible."
    )
