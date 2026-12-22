"""Comprehensive CPU-only tests for weight-xray v0.5.0: diff, --fail-on CI gates, relu2 2-proj prune, and release prep."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import weight_xray
from weight_xray.cli import main as cli_main
from weight_xray.diff import diff_targets, evaluate_diff_regression, render_diff_markdown
from weight_xray.formats import NOT_MEASURABLE, f32_to_bf16_u16
from weight_xray.hf_range import BudgetExceededError, GatedRepoError
from weight_xray.pruner import prune_model
from weight_xray.safetensors_io import write_safetensors_file
from weight_xray.verifier import verify_pruned_model


def _make_dense_bf16_ckpt(
    root: Path,
    *,
    num_layers: int = 2,
    hidden: int = 64,
    inter: int = 128,
    dead_cols_by_layer: dict[int, int] | None = None,
    near_zero_cols_by_layer: dict[int, int] | None = None,
    inject_outlier: bool = False,
    inject_norm_warn: bool = False,
    inject_norm_fail: bool = False,
    nemotron_h_relu2: bool = False,
    seed: int = 42,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dead_cols_by_layer = dead_cols_by_layer or {}
    near_zero_cols_by_layer = near_zero_cols_by_layer or {}

    if nemotron_h_relu2:
        cfg = {
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "hidden_size": hidden,
            "intermediate_size": inter,
            "mlp_hidden_act": "relu2",
            "num_hidden_layers": num_layers * 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": hidden // 8,
        }
    else:
        cfg = {
            "model_type": "llama",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "hidden_act": "silu",
            "num_hidden_layers": num_layers,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": hidden // 8,
        }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = np.random.default_rng(seed)
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    tensors["model.embed_tokens.weight"] = (
        f32_to_bf16_u16(rng.standard_normal((256, hidden)).astype(np.float32) * 0.05),
        "BF16",
    )
    tensors["lm_head.weight"] = (
        f32_to_bf16_u16(rng.standard_normal((256, hidden)).astype(np.float32) * 0.05),
        "BF16",
    )
    norm_vec = np.ones((hidden,), dtype=np.float32)
    if inject_norm_fail:
        norm_vec[0] = 75.0  # > 50 triggers norm_gammas FAIL
    elif inject_norm_warn:
        norm_vec[0] = 25.0  # > 15 triggers norm_gammas WARN
    tensors["model.norm.weight"] = (f32_to_bf16_u16(norm_vec), "BF16")

    for lid in range(num_layers):
        layer_idx = lid * 2 + 1 if nemotron_h_relu2 else lid
        if nemotron_h_relu2:
            ln_key = f"backbone.layers.{layer_idx}.norm.weight"
            dn_key = f"backbone.layers.{layer_idx}.mixer.down_proj.weight"
            up_key = f"backbone.layers.{layer_idx}.mixer.up_proj.weight"
            gt_key = None
        else:
            ln_key = f"model.layers.{layer_idx}.input_layernorm.weight"
            dn_key = f"model.layers.{layer_idx}.mlp.down_proj.weight"
            up_key = f"model.layers.{layer_idx}.mlp.up_proj.weight"
            gt_key = f"model.layers.{layer_idx}.mlp.gate_proj.weight"

        tensors[ln_key] = (
            f32_to_bf16_u16(np.ones((hidden,), dtype=np.float32) + rng.standard_normal(hidden).astype(np.float32) * 0.03),
            "BF16",
        )
        q_w = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.1
        if inject_outlier and lid == 0:
            q_w[2, 3] = 20.0
        tensors[f"model.layers.{layer_idx}.self_attn.q_proj.weight"] = (f32_to_bf16_u16(q_w), "BF16")

        down = rng.standard_normal((hidden, inter)).astype(np.float32) * 0.1
        up = rng.standard_normal((inter, hidden)).astype(np.float32) * 0.1
        n_dead = dead_cols_by_layer.get(layer_idx, 0)
        n_nz = near_zero_cols_by_layer.get(layer_idx, 0)
        if n_dead > 0:
            down[:, :n_dead] = 0.0
            up[:n_dead, :] = 0.0
        if n_nz > 0:
            down[:, n_dead : n_dead + n_nz] = 1e-6
            up[n_dead : n_dead + n_nz, :] = 1e-6

        tensors[dn_key] = (f32_to_bf16_u16(down), "BF16")
        tensors[up_key] = (f32_to_bf16_u16(up), "BF16")
        if gt_key is not None:
            gate = rng.standard_normal((inter, hidden)).astype(np.float32) * 0.1
            if n_dead > 0:
                gate[:n_dead, :] = 0.0
            if n_nz > 0:
                gate[n_dead : n_dead + n_nz, :] = 1e-6
            tensors[gt_key] = (f32_to_bf16_u16(gate), "BF16")

    write_safetensors_file(root / "model.safetensors", tensors)


def _make_exl3_trellis_ckpt(root: Path, *, num_layers: int = 2, hidden: int = 64, inter: int = 128) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": hidden // 8,
        "quantization_config": {"quant_method": "exl3"},
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(77)
    tensors: dict[str, tuple[np.ndarray, str]] = {}
    for lid in range(num_layers):
        prefix = f"model.layers.{lid}.mlp.down_proj"
        tensors[f"{prefix}.trellis"] = (rng.integers(1, 255, size=(hidden, inter // 2), dtype=np.uint8), "U8")
        tensors[f"{prefix}.svh"] = (f32_to_bf16_u16(np.ones((inter,), dtype=np.float32)), "BF16")
        tensors[f"{prefix}.suh"] = (f32_to_bf16_u16(np.ones((hidden,), dtype=np.float32)), "BF16")
    write_safetensors_file(root / "model.safetensors", tensors)


def test_version_and_release_workflow_hygiene():
    assert weight_xray.__version__ == "0.5.0"
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_txt = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.5.0"' in pyproject_txt

    rel_wf = (repo_root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "release:" in rel_wf
    assert "workflow_dispatch:" in rel_wf
    assert "id-token: write" in rel_wf
    assert "environment: pypi" in rel_wf
    assert "pypa/gh-action-pypi-publish@release/v1" in rel_wf
    assert "\u2014" not in rel_wf and "\u2013" not in rel_wf


def test_diff_dead_near_zero_health_transitions_and_vram_delta(tmp_path: Path, capsys):
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    _make_dense_bf16_ckpt(base_dir, inter=128, dead_cols_by_layer={0: 0, 1: 0})
    _make_dense_bf16_ckpt(
        cand_dir,
        inter=192,
        dead_cols_by_layer={0: 32, 1: 0},
        near_zero_cols_by_layer={1: 24},
        inject_norm_fail=True,
    )

    out_dir = tmp_path / "diff_out"
    rc = cli_main(["diff", str(base_dir), str(cand_dir), "--out", str(out_dir), "--mode", "quick"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "weight-xray diff [OK]" in stdout
    assert "\u2014" not in stdout and "\u2013" not in stdout

    summary = json.loads((out_dir / "diff_summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "DIFF_REPORT.md").read_text(encoding="utf-8")
    assert "\u2014" not in md and "\u2013" not in md

    assert summary["status"] == "ok"
    assert summary["metrics"]["dead_neurons_measurable"] is True
    assert summary["metrics"]["exact_dead_pct"]["base"] == 0.0
    assert summary["metrics"]["exact_dead_pct"]["candidate"] > 5.0
    assert summary["metrics"]["exact_dead_pct"]["delta"] > 5.0
    assert summary["metrics"]["near_zero_pct"]["delta"] > 10.0

    # Layer regressions detected on both L00 (dead) and L01 (near-zero)
    reg_layers = {r["layer"] for r in summary["layers"]["top_regressions"]}
    assert 0 in reg_layers and 1 in reg_layers

    # Health transition PASS->FAIL on norm_gammas
    assert summary["health"]["ran"] is True
    assert summary["health"]["regressed"] is True
    assert summary["health"]["checks"]["norm_gammas"]["transition"] == "PASS->FAIL"
    assert summary["health"]["checks"]["norm_gammas"]["direction"] == "regressed"

    # VRAM weight GiB increased because candidate inter=192 > base inter=128
    assert summary["vram"]["weight_gib_delta"] > 0.0
    assert summary["vram"]["base_min_card_128k_fp8_gb"] is not None
    assert summary["vram"]["candidate_min_card_128k_fp8_gb"] is not None

    # Reverse direction (cand -> base) detects improvement (FAIL->PASS, negative dead delta)
    rev = diff_targets(cand_dir, base_dir, mode="quick")
    assert rev["metrics"]["exact_dead_pct"]["delta"] < -5.0
    assert rev["health"]["regressed"] is False
    assert rev["health"]["checks"]["norm_gammas"]["transition"] == "FAIL->PASS"
    assert rev["health"]["checks"]["norm_gammas"]["direction"] == "improved"
    assert len(rev["layers"]["top_improvements"]) >= 1
    assert rev["vram"]["weight_gib_delta"] < 0.0


def test_diff_preserves_not_measurable_for_exl3(tmp_path: Path, capsys):
    bf16_dir = tmp_path / "bf16"
    exl3_dir = tmp_path / "exl3"
    _make_dense_bf16_ckpt(bf16_dir)
    _make_exl3_trellis_ckpt(exl3_dir)

    out_dir = tmp_path / "diff_exl3"
    rc = cli_main(["diff", str(bf16_dir), str(exl3_dir), "--out", str(out_dir), "--skip-health"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert NOT_MEASURABLE in stdout

    summary = json.loads((out_dir / "diff_summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "DIFF_REPORT.md").read_text(encoding="utf-8")

    assert summary["health"]["ran"] is False
    assert summary["metrics"]["dead_neurons_measurable"] is False
    assert summary["metrics"]["exact_dead_pct"]["candidate"] is None
    assert summary["metrics"]["exact_dead_pct"]["delta"] is None
    assert summary["metrics"]["effective_dead_pct"]["candidate"] is None
    assert summary["metrics"]["effective_dead_pct"]["delta"] is None
    # Header-only VRAM still computed even with --skip-health
    assert summary["vram"]["base_weight_gib"] is not None
    assert summary["vram"]["candidate_weight_gib"] is not None
    assert NOT_MEASURABLE in md
    assert "| Exact Dead Neurons | 0.0000% | not measurable | not measurable |" in md


def test_diff_shared_budget_exceeded_returns_exit_1(tmp_path: Path, monkeypatch, capsys):
    import weight_xray.diff as diff_mod

    # Simulate candidate side exhausting shared --max-gb cap
    call_n = {"n": 0}

    def _fake_scan(**kwargs):
        call_n["n"] += 1
        tracker = kwargs.get("shared_tracker")
        if call_n["n"] == 1:
            if tracker is not None:
                tracker.add(800_000)
            return {
                "target": kwargs["target"],
                "source": "hf_http_range",
                "format": "bf16",
                "arch_family": "llama",
                "kind": "dense",
                "layers_total": 2,
                "layers_scanned": 2,
                "dead_neurons_measurable": True,
                "network_bytes_downloaded": 800_000,
                "unbiased": {"dead_neuron_pct": 0.0, "effective_dead_neuron_pct": 0.0, "near_zero_rms_pct": 0.0},
                "summary": {"zero_elem_pct": 0.0},
                "per_layer": [],
            }
        raise BudgetExceededError(cap_bytes=1_000_000, requested=400_000)

    monkeypatch.setattr(diff_mod, "scan_target", _fake_scan)
    out_dir = tmp_path / "diff_budget"
    rc = cli_main(["diff", "org/base", "org/cand", "--out", str(out_dir), "--max-gb", "0.001"])
    assert rc == 1
    stdout = capsys.readouterr().out
    assert "BUDGET_EXCEEDED" in stdout
    summary = json.loads((out_dir / "diff_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "budget_exceeded"
    assert (out_dir / "DIFF_REPORT.md").exists()


def test_fail_on_ci_exit_codes_health_audit_scan_diff(tmp_path: Path, monkeypatch, capsys):
    clean_dir = tmp_path / "clean"
    warn_dir = tmp_path / "warn"
    fail_dir = tmp_path / "fail"
    dead_dir = tmp_path / "dead"
    exl3_dir = tmp_path / "exl3"

    _make_dense_bf16_ckpt(clean_dir)
    _make_dense_bf16_ckpt(warn_dir, inject_norm_warn=True)
    _make_dense_bf16_ckpt(fail_dir, inject_norm_fail=True)
    _make_dense_bf16_ckpt(dead_dir, dead_cols_by_layer={0: 16, 1: 0}, near_zero_cols_by_layer={1: 32})
    _make_exl3_trellis_ckpt(exl3_dir)

    # --- health --fail-on {fail,warn} ---
    assert cli_main(["health", str(clean_dir), "--out", str(tmp_path / "h1"), "--fail-on", "warn"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    assert cli_main(["health", str(warn_dir), "--out", str(tmp_path / "h2"), "--fail-on", "fail"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    assert cli_main(["health", str(warn_dir), "--out", str(tmp_path / "h3"), "--fail-on", "warn"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["health", str(fail_dir), "--out", str(tmp_path / "h4"), "--fail-on", "fail"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    # --- audit --fail-on-dead / --fail-on-near-zero / --strict-measurable ---
    assert cli_main(["audit", str(clean_dir), "--out", str(tmp_path / "a1"), "--fail-on-dead", "0.0", "--strict-measurable"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    assert cli_main(["audit", str(dead_dir), "--out", str(tmp_path / "a2"), "--fail-on-dead", "1.0"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["audit", str(dead_dir), "--out", str(tmp_path / "a3"), "--fail-on-near-zero", "5.0"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["audit", str(exl3_dir), "--out", str(tmp_path / "a4"), "--strict-measurable"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    # Invalid negative / NaN thresholds exit 1
    assert cli_main(["audit", str(clean_dir), "--out", str(tmp_path / "a_bad"), "--fail-on-dead", "-0.5"]) == 1
    assert "non-negative finite" in capsys.readouterr().err

    # --- scan --fail-on-dead / --fail-on-near-zero / --strict-measurable ---
    assert cli_main(["scan", str(clean_dir), "--fail-on-dead", "0.0", "--strict-measurable"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    assert cli_main(["scan", str(dead_dir), "--fail-on-dead", "1.0"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["scan", str(dead_dir), "--fail-on-near-zero", "5.0"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["scan", str(exl3_dir), "--strict-measurable"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["scan", str(clean_dir), "--fail-on-near-zero", "nan"]) == 1
    assert "non-negative finite" in capsys.readouterr().err

    # --- diff --fail-on regression + --max-dead-delta ---
    assert cli_main(["diff", str(clean_dir), str(clean_dir), "--fail-on", "regression"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    # Health regression (PASS->WARN) triggers exit 2
    assert cli_main(["diff", str(clean_dir), str(warn_dir), "--fail-on", "regression"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    # Dead/near-zero increase triggers exit 2 when > --max-dead-delta, passes when <= --max-dead-delta
    assert cli_main(["diff", str(clean_dir), str(dead_dir), "--skip-health", "--fail-on", "regression", "--max-dead-delta", "1.0"]) == 2
    assert "gate: FAIL" in capsys.readouterr().out

    assert cli_main(["diff", str(clean_dir), str(dead_dir), "--skip-health", "--fail-on", "regression", "--max-dead-delta", "50.0"]) == 0
    assert "gate: PASS" in capsys.readouterr().out

    # Invalid negative --max-dead-delta exits 1
    assert cli_main(["diff", str(clean_dir), str(clean_dir), "--fail-on", "regression", "--max-dead-delta", "-1"]) == 1
    assert "non-negative finite" in capsys.readouterr().err

    # Gated error with policy gate on audit exits 1
    import weight_xray.cli as cli_mod

    monkeypatch.setattr(cli_mod, "scan_target", lambda **kw: (_ for _ in ()).throw(GatedRepoError("org/priv", 403)))
    assert cli_main(["audit", "org/priv", "--out", str(tmp_path / "a_gated"), "--fail-on-dead", "1.0"]) == 1
    assert "gate: ERROR" in capsys.readouterr().out


def test_nemotron_h_relu2_2proj_prune_verify_and_diff(tmp_path: Path):
    src = tmp_path / "nemotron_h_src"
    pruned = tmp_path / "nemotron_h_pruned"
    # L1 has 32 near-zero neurons, L3 has 64 near-zero neurons (2-proj relu2 MLP, no gate_proj)
    _make_dense_bf16_ckpt(
        src,
        num_layers=2,
        hidden=64,
        inter=128,
        near_zero_cols_by_layer={1: 32, 3: 64},
        nemotron_h_relu2=True,
    )

    # Dry-run uniform vs real per-layer prune
    dry = prune_model(
        src,
        tmp_path / "dry_u",
        mode="near-zero",
        rms_thresh=1e-4,
        layout="uniform",
        align=32,
        dry_run=True,
    )
    assert dry["kind"] == "dense"
    assert dry["global_uniform_width"] == 96
    assert dry["per_layer_saved_gib"] > dry["uniform_saved_gib"]

    receipt = prune_model(
        src,
        pruned,
        mode="near-zero",
        rms_thresh=1e-4,
        layout="per-layer",
        align=32,
        max_shard_gb=5.0,
    )
    assert receipt["layout"] == "per-layer"
    assert receipt["layers"][0]["uniform_width"] == 96
    assert receipt["layers"][1]["uniform_width"] == 64

    ver = verify_pruned_model(src, pruned, samples=32)
    assert ver["passed"] is True
    assert ver["structure_check"]["passed"] is True
    assert ver["min_cosine_sim"] >= 0.999999
    assert ver["max_rel_l2"] <= 1e-5

    # Diff src -> pruned shows near-zero drop and weight reduction with zero regression
    d = diff_targets(src, pruned, mode="quick")
    assert d["status"] == "ok"
    assert d["metrics"]["near_zero_pct"]["base"] > 30.0
    assert d["metrics"]["near_zero_pct"]["candidate"] == 0.0
    assert d["metrics"]["near_zero_pct"]["delta"] < -30.0
    assert d["vram"]["weight_gib_delta"] < 0.0
    passed, reasons = evaluate_diff_regression(d, max_dead_delta=0.0)
    assert passed is True, reasons
    md = render_diff_markdown(d)
    assert "\u2014" not in md and "\u2013" not in md


def test_diff_quiet_terminal_only_and_warn_to_fail_regression(tmp_path: Path, monkeypatch, capsys):
    warn_dir = tmp_path / "warn"
    fail_dir = tmp_path / "fail"
    exl3_dir = tmp_path / "exl3"
    _make_dense_bf16_ckpt(warn_dir, inject_norm_warn=True)
    _make_dense_bf16_ckpt(fail_dir, inject_norm_fail=True)
    _make_exl3_trellis_ckpt(exl3_dir)

    # WARN -> FAIL triggers --fail-on regression (exit 2) without --out
    rc = cli_main(["diff", str(warn_dir), str(fail_dir), "--quiet", "--fail-on", "regression"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "weight-xray diff [OK]" in out
    assert "gate: FAIL" in out
    assert "WARN->FAIL" in out

    # --quiet with EXL3 preserves NOT_MEASURABLE
    rc2 = cli_main(["diff", str(warn_dir), str(exl3_dir), "--skip-health", "--quiet"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert NOT_MEASURABLE in out2

    # scan --fail-on-dead on EXL3 without --strict-measurable passes (0) without crashing
    rc3 = cli_main(["scan", str(exl3_dir), "--fail-on-dead", "1.0"])
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "gate: PASS" in out3

    # health --fail-on fail on unavailable (budget_exceeded) exits 1
    import weight_xray.cli as cli_mod

    monkeypatch.setattr(
        cli_mod,
        "run_health_suite",
        lambda **kw: {
            "status": "budget_exceeded",
            "error": "budget exceeded",
            "overall_status": "SKIP",
            "format": "budget_exceeded",
            "network_mb_downloaded": 0.0,
            "elapsed_sec": 0.01,
            "checks": {},
        },
    )
    rc4 = cli_main(["health", "org/huge", "--out", str(tmp_path / "h_b"), "--fail-on", "fail"])
    assert rc4 == 1
    assert "gate: ERROR" in capsys.readouterr().out

