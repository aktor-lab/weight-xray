"""
Model-to-model forensic diff for weight-xray.

Compares any pair of Hugging Face repo IDs (over HTTP Range with zero full shard
downloads) or local checkpoints (or mixed HF vs local) under a single shared
network byte budget (--max-gb).

Reports:
  - Exact dead %, effective dead %, near-zero (rms < 1e-4) %, and zero-element % deltas
    with strict NOT_MEASURABLE preservation (never reports 0.00% when either side is EXL3/FITQ).
  - Top layer-level regressions and improvements.
  - 7-scan health status transitions (PASS->WARN, PASS->FAIL, WARN->PASS, etc.) when enabled.
  - Header-only VRAM weight GiB and min-card 128K FP8 fit delta.
  - Shared network byte budget accounting across both sides.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

from . import __version__
from .formats import NOT_MEASURABLE, fmt_pct
from .health import compute_header_vram_fit, run_health_suite
from .hf_range import (
    BudgetExceededError,
    ByteTracker,
    GatedRepoError,
    RepoNotFoundError,
    gb_to_cap_bytes,
)
from .scanner import scan_target

HEALTH_CHECK_ORDER = (
    "outliers",
    "moe_routers",
    "quant_corruption",
    "norm_gammas",
    "effective_rank",
    "aux_modules",
    "vram_fit",
)


def _escape_md_text(val: Any) -> str:
    s = str(val if val is not None else "")
    s = s.replace("\r", " ").replace("\n", " ")
    s = s.replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")
    s = s.replace("<", "&lt;").replace(">", "&gt;")
    return s


def _round_or_none(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _delta_or_none(base_val: float | None, cand_val: float | None, digits: int = 6) -> float | None:
    if base_val is None or cand_val is None:
        return None
    return round(float(cand_val) - float(base_val), digits)


def _fmt_metric_val(val: float | None, *, not_measurable: bool = False, digits: int = 4) -> str:
    if val is None:
        return NOT_MEASURABLE if not_measurable else "n/a"
    return f"{float(val):.{digits}f}%"


def _fmt_delta_val(val: float | None, *, not_measurable: bool = False, digits: int = 4) -> str:
    if val is None:
        return NOT_MEASURABLE if not_measurable else "n/a"
    return f"{float(val):+.{digits}f} pp"


def _fmt_card_label(card_gb: int | None, kv_estimated: bool) -> str:
    if not kv_estimated:
        return "n/a"
    if card_gb is None:
        return "multi-GPU (>128GB)"
    return f"{int(card_gb)}GB"


def _extract_side_scan(rep: dict[str, Any]) -> dict[str, Any]:
    u = rep.get("unbiased") or {}
    s = rep.get("summary") or {}
    per_layer = rep.get("per_layer") or []
    exact_dead = _round_or_none(u.get("dead_neuron_pct"))
    eff_dead = _round_or_none(u.get("effective_dead_neuron_pct"))
    measurable = bool(rep.get("dead_neurons_measurable", True)) and exact_dead is not None and eff_dead is not None
    if not measurable:
        exact_dead = None
        eff_dead = None
    near_zero = _round_or_none(u.get("near_zero_rms_pct"))
    zero_elem = _round_or_none(s.get("zero_elem_pct", 0.0))
    return {
        "target": str(rep.get("target", "unknown")),
        "source": str(rep.get("source", "unknown")),
        "format": str(rep.get("format", rep.get("kind", "unknown"))),
        "weight_dtype": str(
            rep.get("weight_dtype") or (per_layer[0].get("dtype") if per_layer else "unknown")
        ),
        "arch_family": str(rep.get("arch_family", "unknown")),
        "kind": str(rep.get("kind", "unknown")),
        "layers_total": int(rep.get("layers_total", 0) or 0),
        "layers_scanned": int(rep.get("layers_scanned", 0) or 0),
        "dead_neurons_measurable": measurable,
        "exact_dead_pct": exact_dead,
        "effective_dead_pct": eff_dead,
        "near_zero_pct": near_zero,
        "zero_elem_pct": zero_elem,
    }


def _classify_health_transition(base_st: str, cand_st: str) -> str:
    if base_st == cand_st:
        return "unchanged"
    if (base_st == "PASS" and cand_st in ("WARN", "FAIL")) or (base_st == "WARN" and cand_st == "FAIL"):
        return "regressed"
    if (base_st == "FAIL" and cand_st in ("WARN", "PASS")) or (base_st == "WARN" and cand_st == "PASS"):
        return "improved"
    return "changed"


def _diff_layers(
    base_layers: list[dict[str, Any]],
    cand_layers: list[dict[str, Any]],
    both_measurable: bool,
) -> dict[str, Any]:
    b_map = {int(l["layer"]): l for l in base_layers if "layer" in l}
    c_map = {int(l["layer"]): l for l in cand_layers if "layer" in l}
    common = sorted(set(b_map) & set(c_map))

    deltas: list[dict[str, Any]] = []
    for lid in common:
        bl = b_map[lid]
        cl = c_map[lid]
        b_exact = _round_or_none(bl.get("dead_neuron_pct")) if both_measurable else None
        c_exact = _round_or_none(cl.get("dead_neuron_pct")) if both_measurable else None
        b_eff = _round_or_none(bl.get("effective_dead_neuron_pct")) if both_measurable else None
        c_eff = _round_or_none(cl.get("effective_dead_neuron_pct")) if both_measurable else None
        b_nz = _round_or_none((bl.get("near_zero") or {}).get("rms_lt_thresh_pct"))
        c_nz = _round_or_none((cl.get("near_zero") or {}).get("rms_lt_thresh_pct"))
        b_ze = _round_or_none(bl.get("zero_elem_pct"))
        c_ze = _round_or_none(cl.get("zero_elem_pct"))

        d_exact = _delta_or_none(b_exact, c_exact)
        d_eff = _delta_or_none(b_eff, c_eff)
        d_nz = _delta_or_none(b_nz, c_nz)
        d_ze = _delta_or_none(b_ze, c_ze)

        # Pick the primary forensic delta for ranking this layer
        primary_metric = "effective_dead_pct"
        p_base: float | None = b_eff
        p_cand: float | None = c_eff
        p_delta: float | None = d_eff

        if d_eff is not None and abs(d_eff) > 1e-9:
            primary_metric, p_base, p_cand, p_delta = "effective_dead_pct", b_eff, c_eff, d_eff
        elif d_exact is not None and abs(d_exact) > 1e-9:
            primary_metric, p_base, p_cand, p_delta = "exact_dead_pct", b_exact, c_exact, d_exact
        elif d_nz is not None and abs(d_nz) > 1e-9:
            primary_metric, p_base, p_cand, p_delta = "near_zero_pct", b_nz, c_nz, d_nz
        elif d_ze is not None and abs(d_ze) > 1e-9:
            primary_metric, p_base, p_cand, p_delta = "zero_elem_pct", b_ze, c_ze, d_ze
        elif d_eff is None and d_nz is not None:
            primary_metric, p_base, p_cand, p_delta = "near_zero_pct", b_nz, c_nz, d_nz
        elif d_eff is None and d_ze is not None:
            primary_metric, p_base, p_cand, p_delta = "zero_elem_pct", b_ze, c_ze, d_ze

        deltas.append(
            {
                "layer": lid,
                "metric": primary_metric,
                "base": p_base,
                "candidate": p_cand,
                "delta": p_delta,
                "exact_dead_delta": d_exact,
                "effective_dead_delta": d_eff,
                "near_zero_delta": d_nz,
                "zero_elem_delta": d_ze,
            }
        )

    regressions = sorted(
        [d for d in deltas if d["delta"] is not None and d["delta"] > 0.0],
        key=lambda d: float(d["delta"]),
        reverse=True,
    )[:5]
    improvements = sorted(
        [d for d in deltas if d["delta"] is not None and d["delta"] < 0.0],
        key=lambda d: float(d["delta"]),
    )[:5]

    return {
        "compared": len(common),
        "top_regressions": regressions,
        "top_improvements": improvements,
    }


def _diff_health(
    base_health: dict[str, Any] | None,
    cand_health: dict[str, Any] | None,
) -> dict[str, Any]:
    if base_health is None or cand_health is None:
        return {
            "ran": False,
            "overall_transition": None,
            "regressed": False,
            "regressions": [],
            "improvements": [],
            "checks": {},
        }

    b_overall = str(base_health.get("overall_status", "SKIP"))
    c_overall = str(cand_health.get("overall_status", "SKIP"))
    b_checks = base_health.get("checks") or {}
    c_checks = cand_health.get("checks") or {}

    checks_diff: dict[str, Any] = {}
    regressions: list[str] = []
    improvements: list[str] = []
    for name in HEALTH_CHECK_ORDER:
        bc = b_checks.get(name) or {}
        cc = c_checks.get(name) or {}
        bst = str(bc.get("status", "SKIP"))
        cst = str(cc.get("status", "SKIP"))
        direction = _classify_health_transition(bst, cst)
        trans = f"{bst}->{cst}"
        if direction == "regressed":
            regressions.append(f"{name}: {trans}")
        elif direction == "improved":
            improvements.append(f"{name}: {trans}")
        checks_diff[name] = {
            "base": bst,
            "candidate": cst,
            "transition": trans,
            "direction": direction,
            "base_reason": str(bc.get("reason", "")),
            "candidate_reason": str(cc.get("reason", "")),
        }

    return {
        "ran": True,
        "overall_transition": f"{b_overall}->{c_overall}",
        "regressed": bool(regressions),
        "regressions": regressions,
        "improvements": improvements,
        "checks": checks_diff,
    }


def _diff_vram(
    base_vram: dict[str, Any] | None,
    cand_vram: dict[str, Any] | None,
) -> dict[str, Any]:
    bm = (base_vram or {}).get("metrics") or {}
    cm = (cand_vram or {}).get("metrics") or {}
    gib_div = float(1024 ** 3)
    b_bytes = int(bm["weight_bytes"]) if bm.get("weight_bytes") is not None else None
    c_bytes = int(cm["weight_bytes"]) if cm.get("weight_bytes") is not None else None
    b_gib_raw = (b_bytes / gib_div) if b_bytes is not None else bm.get("weight_gib")
    c_gib_raw = (c_bytes / gib_div) if c_bytes is not None else cm.get("weight_gib")
    b_gib = _round_or_none(b_gib_raw, 6)
    c_gib = _round_or_none(c_gib_raw, 6)
    d_gib = _delta_or_none(b_gib_raw, c_gib_raw, 6)
    d_bytes = (c_bytes - b_bytes) if (b_bytes is not None and c_bytes is not None) else None
    d_pct: float | None = None
    if b_gib_raw is not None and c_gib_raw is not None and float(b_gib_raw) > 0:
        d_pct = round(100.0 * (float(c_gib_raw) - float(b_gib_raw)) / float(b_gib_raw), 2)

    b_kv = bool(bm.get("kv_estimated"))
    c_kv = bool(cm.get("kv_estimated"))
    b_card = int(bm["min_card_128k_fp8_gb"]) if (b_kv and bm.get("min_card_128k_fp8_gb") is not None) else None
    c_card = int(cm["min_card_128k_fp8_gb"]) if (c_kv and cm.get("min_card_128k_fp8_gb") is not None) else None
    card_delta = (c_card - b_card) if (b_card is not None and c_card is not None) else None

    b_lbl = _fmt_card_label(b_card, b_kv)
    c_lbl = _fmt_card_label(c_card, c_kv)
    trans = f"{b_lbl} -> {c_lbl}" if (b_kv or c_kv) else "n/a"

    return {
        "base_weight_bytes": b_bytes,
        "candidate_weight_bytes": c_bytes,
        "weight_bytes_delta": d_bytes,
        "base_weight_gib": b_gib,
        "candidate_weight_gib": c_gib,
        "weight_gib_delta": d_gib,
        "weight_pct_delta": d_pct,
        "base_kv_estimated": b_kv,
        "candidate_kv_estimated": c_kv,
        "base_min_card_128k_fp8_gb": b_card,
        "candidate_min_card_128k_fp8_gb": c_card,
        "min_card_delta_gb": card_delta,
        "min_card_transition": trans,
    }


def _unavailable_diff_report(
    base: str,
    candidate: str,
    mode: str,
    skip_health: bool,
    max_gb: float,
    cap_bytes: int,
    status: str,
    error: str,
    base_bytes: int,
    cand_bytes: int,
    t0: float,
) -> dict[str, Any]:
    total_b = int(base_bytes) + int(cand_bytes)
    empty_side = lambda tgt, nb: {
        "target": tgt,
        "source": "unknown",
        "format": status,
        "weight_dtype": "unknown",
        "arch_family": "unknown",
        "kind": status,
        "layers_total": 0,
        "layers_scanned": 0,
        "dead_neurons_measurable": False,
        "exact_dead_pct": None,
        "effective_dead_pct": None,
        "near_zero_pct": None,
        "zero_elem_pct": None,
        "overall_health": None,
        "weight_gib": None,
        "min_card_128k_fp8_gb": None,
        "network_bytes_downloaded": int(nb),
        "network_mb_downloaded": round(int(nb) / 1e6, 2),
    }
    return {
        "schema_version": "weight-xray-diff/v0.1",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "error": error,
        "mode": mode,
        "skip_health": bool(skip_health),
        "base": empty_side(base, base_bytes),
        "candidate": empty_side(candidate, cand_bytes),
        "metrics": {
            "dead_neurons_measurable": False,
            "exact_dead_pct": {"base": None, "candidate": None, "delta": None},
            "effective_dead_pct": {"base": None, "candidate": None, "delta": None},
            "near_zero_pct": {"base": None, "candidate": None, "delta": None},
            "zero_elem_pct": {"base": None, "candidate": None, "delta": None},
        },
        "layers": {"compared": 0, "top_regressions": [], "top_improvements": []},
        "health": {
            "ran": False,
            "overall_transition": None,
            "regressed": False,
            "regressions": [],
            "improvements": [],
            "checks": {},
        },
        "vram": {
            "base_weight_gib": None,
            "candidate_weight_gib": None,
            "weight_gib_delta": None,
            "weight_pct_delta": None,
            "base_kv_estimated": False,
            "candidate_kv_estimated": False,
            "base_min_card_128k_fp8_gb": None,
            "candidate_min_card_128k_fp8_gb": None,
            "min_card_delta_gb": None,
            "min_card_transition": "n/a",
        },
        "network": {
            "max_gb": float(max_gb),
            "cap_bytes": int(cap_bytes),
            "base_bytes": int(base_bytes),
            "candidate_bytes": int(cand_bytes),
            "total_bytes": total_b,
            "total_mb": round(total_b / 1e6, 2),
        },
        "elapsed_sec": round(time.time() - t0, 3),
        "honest_catches": [error],
    }


def diff_targets(
    base: str | Path,
    candidate: str | Path,
    mode: str = "quick",
    max_gb: float = 0.5,
    workers: int = 8,
    skip_health: bool = False,
    rms_thresh: float = 1e-4,
    dtype: str = "auto",
    base_revision: str = "main",
    candidate_revision: str = "main",
) -> dict[str, Any]:
    """Compare a base model and a candidate model under one shared network byte cap."""
    if mode not in ("quick", "deep"):
        raise ValueError(f"Unsupported diff mode: {mode} (expected quick or deep)")
    cap_bytes = gb_to_cap_bytes(max_gb)
    t0 = time.time()
    base_str = str(base).strip()
    cand_str = str(candidate).strip()

    tracker = ByteTracker(cap_bytes)
    base_bytes = 0
    cand_bytes = 0

    def _check_shared_budget() -> None:
        total = max(tracker.get(), base_bytes + cand_bytes)
        if total > cap_bytes:
            raise BudgetExceededError(cap_bytes, total)

    try:
        # 1. Dead-neuron scans (base then candidate, sharing ByteTracker)
        t_mark = tracker.get()
        base_scan = scan_target(
            target=base_str,
            mode=mode,
            dtype=dtype,
            rms_thresh=rms_thresh,
            max_gb=max_gb,
            workers=workers,
            revision=base_revision,
            shared_tracker=tracker,
        )
        base_bytes += max(tracker.get() - t_mark, int(base_scan.get("network_bytes_downloaded", 0) or 0))
        _check_shared_budget()
        if int(base_scan.get("layers_scanned", 0) or 0) == 0:
            return _unavailable_diff_report(
                base_str,
                cand_str,
                mode,
                skip_health,
                max_gb,
                cap_bytes,
                "no_layers_scanned",
                f"No layers were scanned for base '{base_str}' (layers_scanned=0).",
                base_bytes,
                cand_bytes,
                t0,
            )

        t_mark = tracker.get()
        cand_scan = scan_target(
            target=cand_str,
            mode=mode,
            dtype=dtype,
            rms_thresh=rms_thresh,
            max_gb=max_gb,
            workers=workers,
            revision=candidate_revision,
            shared_tracker=tracker,
        )
        cand_bytes += max(tracker.get() - t_mark, int(cand_scan.get("network_bytes_downloaded", 0) or 0))
        _check_shared_budget()
        if int(cand_scan.get("layers_scanned", 0) or 0) == 0:
            return _unavailable_diff_report(
                base_str,
                cand_str,
                mode,
                skip_health,
                max_gb,
                cap_bytes,
                "no_layers_scanned",
                f"No layers were scanned for candidate '{cand_str}' (layers_scanned=0).",
                base_bytes,
                cand_bytes,
                t0,
            )

        # 2. 7-scan health suite OR header-only VRAM fit
        base_health: dict[str, Any] | None = None
        cand_health: dict[str, Any] | None = None
        base_vram_chk: dict[str, Any] | None = None
        cand_vram_chk: dict[str, Any] | None = None

        if not skip_health:
            t_mark = tracker.get()
            base_health = run_health_suite(
                target=base_str,
                mode=mode,
                max_gb=max_gb,
                workers=workers,
                revision=base_revision,
                shared_tracker=tracker,
            )
            base_bytes += max(tracker.get() - t_mark, int(base_health.get("network_bytes_downloaded", 0) or 0))
            if base_health.get("status") == "budget_exceeded":
                raise BudgetExceededError(cap_bytes)
            if base_health.get("status") == "gated":
                raise GatedRepoError(base_str, 403, str(base_health.get("error") or ""))
            if base_health.get("status") == "not_found":
                raise RepoNotFoundError(base_str, str(base_health.get("error") or ""))
            _check_shared_budget()

            t_mark = tracker.get()
            cand_health = run_health_suite(
                target=cand_str,
                mode=mode,
                max_gb=max_gb,
                workers=workers,
                revision=candidate_revision,
                shared_tracker=tracker,
            )
            cand_bytes += max(tracker.get() - t_mark, int(cand_health.get("network_bytes_downloaded", 0) or 0))
            if cand_health.get("status") == "budget_exceeded":
                raise BudgetExceededError(cap_bytes)
            if cand_health.get("status") == "gated":
                raise GatedRepoError(cand_str, 403, str(cand_health.get("error") or ""))
            if cand_health.get("status") == "not_found":
                raise RepoNotFoundError(cand_str, str(cand_health.get("error") or ""))
            _check_shared_budget()

            base_vram_chk = (base_health.get("checks") or {}).get("vram_fit")
            cand_vram_chk = (cand_health.get("checks") or {}).get("vram_fit")
        else:
            t_mark = tracker.get()
            base_vram_chk = compute_header_vram_fit(
                target=base_str,
                max_gb=max_gb,
                workers=workers,
                revision=base_revision,
                shared_tracker=tracker,
            )
            base_bytes += tracker.get() - t_mark
            _check_shared_budget()

            t_mark = tracker.get()
            cand_vram_chk = compute_header_vram_fit(
                target=cand_str,
                max_gb=max_gb,
                workers=workers,
                revision=candidate_revision,
                shared_tracker=tracker,
            )
            cand_bytes += tracker.get() - t_mark
            _check_shared_budget()

    except BudgetExceededError as exc:
        return _unavailable_diff_report(
            base_str, cand_str, mode, skip_health, max_gb, cap_bytes,
            "budget_exceeded", str(exc), base_bytes, cand_bytes, t0,
        )
    except GatedRepoError as exc:
        return _unavailable_diff_report(
            base_str, cand_str, mode, skip_health, max_gb, cap_bytes,
            "gated", exc.hint, base_bytes, cand_bytes, t0,
        )
    except RepoNotFoundError as exc:
        return _unavailable_diff_report(
            base_str, cand_str, mode, skip_health, max_gb, cap_bytes,
            "not_found", exc.hint, base_bytes, cand_bytes, t0,
        )

    b_info = _extract_side_scan(base_scan)
    c_info = _extract_side_scan(cand_scan)
    both_measurable = bool(b_info["dead_neurons_measurable"] and c_info["dead_neurons_measurable"])

    vram_diff = _diff_vram(base_vram_chk, cand_vram_chk)
    health_diff = _diff_health(base_health, cand_health)
    layers_diff = _diff_layers(
        base_scan.get("per_layer") or [],
        cand_scan.get("per_layer") or [],
        both_measurable=both_measurable,
    )

    b_info["overall_health"] = str(base_health["overall_status"]) if base_health is not None else None
    c_info["overall_health"] = str(cand_health["overall_status"]) if cand_health is not None else None
    b_info["weight_gib"] = vram_diff["base_weight_gib"]
    c_info["weight_gib"] = vram_diff["candidate_weight_gib"]
    b_info["min_card_128k_fp8_gb"] = vram_diff["base_min_card_128k_fp8_gb"]
    c_info["min_card_128k_fp8_gb"] = vram_diff["candidate_min_card_128k_fp8_gb"]
    b_info["network_bytes_downloaded"] = int(base_bytes)
    c_info["network_bytes_downloaded"] = int(cand_bytes)
    b_info["network_mb_downloaded"] = round(int(base_bytes) / 1e6, 2)
    c_info["network_mb_downloaded"] = round(int(cand_bytes) / 1e6, 2)

    exact_delta = _delta_or_none(b_info["exact_dead_pct"], c_info["exact_dead_pct"]) if both_measurable else None
    eff_delta = _delta_or_none(b_info["effective_dead_pct"], c_info["effective_dead_pct"]) if both_measurable else None
    nz_delta = _delta_or_none(b_info["near_zero_pct"], c_info["near_zero_pct"])
    ze_delta = _delta_or_none(b_info["zero_elem_pct"], c_info["zero_elem_pct"])

    catches: list[str] = []
    if not both_measurable:
        unm_sides = []
        if not b_info["dead_neurons_measurable"]:
            unm_sides.append(f"base ({b_info['format']})")
        if not c_info["dead_neurons_measurable"]:
            unm_sides.append(f"candidate ({c_info['format']})")
        catches.append(
            f"Dead-neuron delta is {NOT_MEASURABLE}: {', '.join(unm_sides)} does not expose measurable neuron columns. "
            "Delta is reported as null / not measurable, never 0.00%."
        )
    if health_diff["regressions"]:
        catches.append(f"Health regressions detected: {', '.join(health_diff['regressions'])}.")
    b_scan_n, b_tot_n = b_info["layers_scanned"], b_info["layers_total"]
    c_scan_n, c_tot_n = c_info["layers_scanned"], c_info["layers_total"]
    compared_n = layers_diff["compared"]
    b_partial = (b_tot_n > 0 and b_scan_n < b_tot_n) or (
        (base_scan.get("sampling") or {}).get("complete") is False
    )
    c_partial = (c_tot_n > 0 and c_scan_n < c_tot_n) or (
        (cand_scan.get("sampling") or {}).get("complete") is False
    )
    if b_scan_n != c_scan_n:
        catches.append(
            f"Asymmetric layer coverage: base scanned {b_scan_n}/{b_tot_n} layers while "
            f"candidate scanned {c_scan_n}/{c_tot_n} layers ({compared_n} overlapping layers compared). "
            "Aggregate deltas compare mismatched layer subsets; increase --max-gb or use --mode deep."
        )
    if b_partial or c_partial:
        catches.append(
            f"Partial layer sampling: base scanned {b_scan_n}/{b_tot_n} layers, "
            f"candidate scanned {c_scan_n}/{c_tot_n} layers ({compared_n} overlapping layers compared). "
            "Deltas reflect sampled subsets rather than full checkpoints."
        )
    if compared_n == 0 and (b_scan_n > 0 or c_scan_n > 0):
        catches.append("No overlapping sampled layer indices between base and candidate; layer-level diff is empty.")

    total_bytes = int(base_bytes) + int(cand_bytes)
    return {
        "schema_version": "weight-xray-diff/v0.1",
        "tool_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "error": None,
        "mode": mode,
        "skip_health": bool(skip_health),
        "base": b_info,
        "candidate": c_info,
        "metrics": {
            "dead_neurons_measurable": both_measurable,
            "exact_dead_pct": {
                "base": b_info["exact_dead_pct"],
                "candidate": c_info["exact_dead_pct"],
                "delta": exact_delta,
            },
            "effective_dead_pct": {
                "base": b_info["effective_dead_pct"],
                "candidate": c_info["effective_dead_pct"],
                "delta": eff_delta,
            },
            "near_zero_pct": {
                "base": b_info["near_zero_pct"],
                "candidate": c_info["near_zero_pct"],
                "delta": nz_delta,
            },
            "zero_elem_pct": {
                "base": b_info["zero_elem_pct"],
                "candidate": c_info["zero_elem_pct"],
                "delta": ze_delta,
            },
        },
        "layers": layers_diff,
        "health": health_diff,
        "vram": vram_diff,
        "network": {
            "max_gb": float(max_gb),
            "cap_bytes": int(cap_bytes),
            "base_bytes": int(base_bytes),
            "candidate_bytes": int(cand_bytes),
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / 1e6, 2),
        },
        "elapsed_sec": round(time.time() - t0, 3),
        "honest_catches": catches,
    }


def evaluate_diff_regression(
    diff_rep: dict[str, Any],
    max_dead_delta: float = 0.0,
) -> tuple[bool, list[str]]:
    """
    Evaluate --fail-on regression against a completed diff report.
    Returns (passed, reasons).
    """
    try:
        threshold = float(max_dead_delta)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"max_dead_delta must be a non-negative finite number, got {max_dead_delta!r}"
        ) from exc
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(
            f"max_dead_delta must be a non-negative finite number, got {max_dead_delta!r}"
        )

    reasons: list[str] = []
    health = diff_rep.get("health") or {}
    if health.get("ran"):
        for reg in health.get("regressions") or []:
            reasons.append(f"health regression ({reg})")

    metrics = diff_rep.get("metrics") or {}
    for key, label in (
        ("exact_dead_pct", "exact dead"),
        ("effective_dead_pct", "effective dead"),
        ("near_zero_pct", "near-zero"),
    ):
        delta = (metrics.get(key) or {}).get("delta")
        if delta is not None and float(delta) > threshold:
            reasons.append(f"{label} delta {float(delta):+.4f} pp > {threshold:.4f} pp")

    return (len(reasons) == 0), reasons


def render_diff_markdown(diff_rep: dict[str, Any]) -> str:
    """Render deterministic DIFF_REPORT.md (zero em/en dashes, XSS-safe)."""
    b = diff_rep.get("base") or {}
    c = diff_rep.get("candidate") or {}
    net = diff_rep.get("network") or {}
    layers_meta = diff_rep.get("layers") or {}
    status = str(diff_rep.get("status", "ok"))

    lines = [
        f"# weight-xray Diff: {_escape_md_text(b.get('target'))} vs {_escape_md_text(c.get('target'))}",
        "",
        "- **Authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`), Aktor Lab",
        f"- **Status:** `{status}` | **Mode:** `{diff_rep.get('mode')}` | **Health Suite:** `{'skipped' if diff_rep.get('skip_health') else 'enabled'}`",
        f"- **Base:** `{_escape_md_text(b.get('target'))}` (`{_escape_md_text(b.get('format'))}`, `{_escape_md_text(b.get('arch_family'))}`)",
        f"- **Candidate:** `{_escape_md_text(c.get('target'))}` (`{_escape_md_text(c.get('format'))}`, `{_escape_md_text(c.get('arch_family'))}`)",
        f"- **Layer Coverage:** base `{int(b.get('layers_scanned', 0) or 0)}/{int(b.get('layers_total', 0) or 0)}` layers | "
        f"candidate `{int(c.get('layers_scanned', 0) or 0)}/{int(c.get('layers_total', 0) or 0)}` layers | "
        f"`{int(layers_meta.get('compared', 0) or 0)}` overlapping layers compared",
        f"- **HTTP Range Streamed:** {float(net.get('total_mb', 0.0)):.2f} MB total "
        f"(base {float(b.get('network_mb_downloaded', 0.0)):.2f} MB + candidate {float(c.get('network_mb_downloaded', 0.0)):.2f} MB; "
        f"cap {float(net.get('max_gb', 0.0)):.2f} GB) | **Elapsed:** {float(diff_rep.get('elapsed_sec', 0.0)):.2f}s",
        "",
    ]

    if status != "ok":
        lines.append("## Error")
        lines.append(f"- {_escape_md_text(diff_rep.get('error') or 'Diff failed.')}")
        lines.append("")
        return "\n".join(lines) + "\n"

    m = diff_rep.get("metrics") or {}
    both_m = bool(m.get("dead_neurons_measurable"))
    b_m = bool(b.get("dead_neurons_measurable"))
    c_m = bool(c.get("dead_neurons_measurable"))

    ex = m.get("exact_dead_pct") or {}
    ef = m.get("effective_dead_pct") or {}
    nz = m.get("near_zero_pct") or {}
    ze = m.get("zero_elem_pct") or {}

    lines.extend(
        [
            "## Dead-Weight Metric Deltas",
            "",
            "| Metric | Base | Candidate | Delta |",
            "|---|---:|---:|---:|",
            f"| Exact Dead Neurons | {_fmt_metric_val(ex.get('base'), not_measurable=not b_m)} | {_fmt_metric_val(ex.get('candidate'), not_measurable=not c_m)} | {_fmt_delta_val(ex.get('delta'), not_measurable=not both_m)} |",
            f"| Effective Dead (incl. zero scales) | {_fmt_metric_val(ef.get('base'), not_measurable=not b_m)} | {_fmt_metric_val(ef.get('candidate'), not_measurable=not c_m)} | {_fmt_delta_val(ef.get('delta'), not_measurable=not both_m)} |",
            f"| Near-Zero (rms < 1e-4) | {_fmt_metric_val(nz.get('base'))} | {_fmt_metric_val(nz.get('candidate'))} | {_fmt_delta_val(nz.get('delta'))} |",
            f"| Zero Elements (+0/-0) | {_fmt_metric_val(ze.get('base'))} | {_fmt_metric_val(ze.get('candidate'))} | {_fmt_delta_val(ze.get('delta'))} |",
            "",
        ]
    )

    v = diff_rep.get("vram") or {}
    bw = f"{float(v['base_weight_gib']):.4f} GiB" if v.get("base_weight_gib") is not None else "n/a"
    cw = f"{float(v['candidate_weight_gib']):.4f} GiB" if v.get("candidate_weight_gib") is not None else "n/a"
    dw = (
        f"{float(v['weight_gib_delta']):+.4f} GiB ({float(v['weight_pct_delta']):+.2f}%)"
        if v.get("weight_gib_delta") is not None and v.get("weight_pct_delta") is not None
        else (f"{float(v['weight_gib_delta']):+.4f} GiB" if v.get("weight_gib_delta") is not None else "n/a")
    )
    b_card_lbl = _fmt_card_label(v.get("base_min_card_128k_fp8_gb"), bool(v.get("base_kv_estimated")))
    c_card_lbl = _fmt_card_label(v.get("candidate_min_card_128k_fp8_gb"), bool(v.get("candidate_kv_estimated")))
    card_delta_txt = (
        f"{int(v['min_card_delta_gb']):+d} GB"
        if v.get("min_card_delta_gb") is not None
        else str(v.get("min_card_transition", "n/a"))
    )

    lines.extend(
        [
            "## VRAM & 128K FP8 Card Fit Delta",
            "",
            "| Metric | Base | Candidate | Delta |",
            "|---|---:|---:|---:|",
            f"| Header-Only Weight Size | {bw} | {cw} | {dw} |",
            f"| Min Card @ 128K FP8 KV | {b_card_lbl} | {c_card_lbl} | {card_delta_txt} |",
            "",
        ]
    )

    h = diff_rep.get("health") or {}
    if h.get("ran"):
        lines.extend(
            [
                f"## 7-Scan Health Transitions (`{h.get('overall_transition')}`)",
                "",
                "| Check | Base | Candidate | Transition | Direction |",
                "|---|---|---|---|---|",
            ]
        )
        for name in HEALTH_CHECK_ORDER:
            chk = (h.get("checks") or {}).get(name) or {}
            lines.append(
                f"| `{name}` | `{chk.get('base', 'SKIP')}` | `{chk.get('candidate', 'SKIP')}` | "
                f"`{chk.get('transition', 'SKIP->SKIP')}` | `{chk.get('direction', 'unchanged')}` |"
            )
        lines.append("")

    layers = diff_rep.get("layers") or {}
    top_reg = layers.get("top_regressions") or []
    top_imp = layers.get("top_improvements") or []
    if top_reg:
        lines.extend(
            [
                "## Top Layer Regressions",
                "",
                "| Layer | Metric | Base | Candidate | Delta |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in top_reg:
            lines.append(
                f"| L{int(row['layer']):02d} | `{row['metric']}` | {_fmt_metric_val(row['base'])} | "
                f"{_fmt_metric_val(row['candidate'])} | {_fmt_delta_val(row['delta'])} |"
            )
        lines.append("")
    if top_imp:
        lines.extend(
            [
                "## Top Layer Improvements",
                "",
                "| Layer | Metric | Base | Candidate | Delta |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in top_imp:
            lines.append(
                f"| L{int(row['layer']):02d} | `{row['metric']}` | {_fmt_metric_val(row['base'])} | "
                f"{_fmt_metric_val(row['candidate'])} | {_fmt_delta_val(row['delta'])} |"
            )
        lines.append("")

    catches = diff_rep.get("honest_catches") or []
    if catches:
        lines.append("## Honest Catches")
        lines.append("")
        for c_txt in catches:
            lines.append(f"- {_escape_md_text(c_txt)}")
        lines.append("")

    return "\n".join(lines) + "\n"


def format_diff_terminal(diff_rep: dict[str, Any], out_dir: Path | None = None) -> str:
    """Format a crisp, Polar-clean plain-text terminal table for `weight-xray diff`."""
    status = str(diff_rep.get("status", "ok"))
    b = diff_rep.get("base") or {}
    c = diff_rep.get("candidate") or {}
    net = diff_rep.get("network") or {}
    elapsed = float(diff_rep.get("elapsed_sec", 0.0))

    lines: list[str] = [
        f"weight-xray diff [{status.upper()}] {b.get('target')} -> {c.get('target')}"
    ]
    if status != "ok":
        lines.append(
            f"  status:  {status} | net {float(net.get('total_mb', 0.0)):.2f} MB "
            f"(cap {float(net.get('max_gb', 0.0)):.2f} GB) in {elapsed:.2f}s"
        )
        if diff_rep.get("error"):
            lines.append(f"  error:   {diff_rep['error']}")
        if out_dir is not None:
            lines.append(f"  saved:   {out_dir / 'DIFF_REPORT.md'}, {out_dir / 'diff_summary.json'}")
        return "\n".join(lines)

    lines.append(
        f"  models:  {b.get('format')} ({b.get('arch_family')}) -> {c.get('format')} ({c.get('arch_family')}) | "
        f"mode: {diff_rep.get('mode')} | net {float(net.get('total_mb', 0.0)):.2f} MB in {elapsed:.2f}s"
    )
    layers = diff_rep.get("layers") or {}
    lines.append(
        f"  layers:  base {int(b.get('layers_scanned', 0) or 0)}/{int(b.get('layers_total', 0) or 0)} | "
        f"candidate {int(c.get('layers_scanned', 0) or 0)}/{int(c.get('layers_total', 0) or 0)} | "
        f"compared {int(layers.get('compared', 0) or 0)}"
    )

    m = diff_rep.get("metrics") or {}
    both_m = bool(m.get("dead_neurons_measurable"))
    b_m = bool(b.get("dead_neurons_measurable"))
    c_m = bool(c.get("dead_neurons_measurable"))

    rows = [
        ("exact_dead_pct", "Exact dead %", not b_m, not c_m, not both_m),
        ("effective_dead_pct", "Effective dead %", not b_m, not c_m, not both_m),
        ("near_zero_pct", "Near-zero (1e-4)", False, False, False),
        ("zero_elem_pct", "Zero elements %", False, False, False),
    ]
    lines.append(f"  {'Metric':18s} {'Base':>14s} {'Candidate':>14s} {'Delta':>16s}")
    lines.append(f"  {'-' * 18} {'-' * 14} {'-' * 14} {'-' * 16}")
    for key, label, b_nm, c_nm, d_nm in rows:
        item = m.get(key) or {}
        b_s = _fmt_metric_val(item.get("base"), not_measurable=b_nm)
        c_s = _fmt_metric_val(item.get("candidate"), not_measurable=c_nm)
        d_s = _fmt_delta_val(item.get("delta"), not_measurable=d_nm)
        lines.append(f"  {label:18s} {b_s:>14s} {c_s:>14s} {d_s:>16s}")

    v = diff_rep.get("vram") or {}
    if v.get("base_weight_gib") is not None or v.get("candidate_weight_gib") is not None:
        bw = f"{float(v['base_weight_gib']):.2f} GiB" if v.get("base_weight_gib") is not None else "n/a"
        cw = f"{float(v['candidate_weight_gib']):.2f} GiB" if v.get("candidate_weight_gib") is not None else "n/a"
        dw = (
            f"{float(v['weight_gib_delta']):+.2f} GiB ({float(v['weight_pct_delta']):+.1f}%)"
            if v.get("weight_gib_delta") is not None and v.get("weight_pct_delta") is not None
            else (f"{float(v['weight_gib_delta']):+.2f} GiB" if v.get("weight_gib_delta") is not None else "n/a")
        )
        lines.append(
            f"  vram:    weights {bw} -> {cw} ({dw}) | 128K FP8 card: {v.get('min_card_transition', 'n/a')}"
        )

    h = diff_rep.get("health") or {}
    if h.get("ran"):
        changed = [
            f"{name} {chk['transition']}"
            for name in HEALTH_CHECK_ORDER
            for chk in [(h.get("checks") or {}).get(name) or {}]
            if chk.get("direction") != "unchanged"
        ]
        ch_txt = ", ".join(changed) if changed else "all checks unchanged"
        lines.append(f"  health:  {h.get('overall_transition')} ({ch_txt})")

    layers = diff_rep.get("layers") or {}
    top_reg = (layers.get("top_regressions") or [])[:3]
    top_imp = (layers.get("top_improvements") or [])[:3]
    if top_reg:
        reg_s = ", ".join(
            f"L{int(r['layer']):02d} {r['metric']} {_fmt_delta_val(r['delta'], digits=2)}"
            for r in top_reg
        )
        lines.append(f"  worse:   {reg_s}")
    if top_imp:
        imp_s = ", ".join(
            f"L{int(r['layer']):02d} {r['metric']} {_fmt_delta_val(r['delta'], digits=2)}"
            for r in top_imp
        )
        lines.append(f"  better:  {imp_s}")

    catches = diff_rep.get("honest_catches") or []
    for c_txt in catches:
        lines.append(f"  catch:   {c_txt}")
    if out_dir is not None:
        lines.append(f"  saved:   {out_dir / 'DIFF_REPORT.md'}, {out_dir / 'diff_summary.json'}")
    return "\n".join(lines)
