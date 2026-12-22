"""
Architecture auto-detection for Dense MLPs and MoE experts.

Recognizes naming conventions across:
  - Nemotron (layers.{L}.mixer.experts.{E}.{down_proj,up_proj}.weight)
  - Mistral / NemoChonk (layers.{L}.*experts.{E}.{w1,w2,w3}.weight or .qweight)
  - DeepSeek (layers.{L}.ffn.experts.{E}.{w1,w2,w3}.weight)
  - Qwen fused 3D (layers.{L}.mlp.experts.{down_proj,up_proj,gate_proj}[.weight])
  - Llama / Meta Dense MLPs (layers.{L}.mlp.{down_proj,up_proj,gate_proj}.weight)
  - Generic MoE expert patterns with end-anchored matching so .weight_scale
    is never conflated with .weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

# End-anchored regexes to prevent conflating .weight with .weight_scale / .weight_scale_2 / .qscale_weight
_ROUTED_2D_DOWN_PATTERNS = [
    re.compile(r"layers\.(\d+)\.mixer\.experts\.(\d+)\.down_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w2\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.down_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w2\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.w2\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.down_proj\.(?:weight|qweight|weight_packed)$"),
]

_ROUTED_2D_UP_PATTERNS = [
    re.compile(r"layers\.(\d+)\.mixer\.experts\.(\d+)\.up_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.up_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w1\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.up_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w1\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.w1\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.up_proj\.(?:weight|qweight|weight_packed)$"),
]

_ROUTED_2D_GATE_PATTERNS = [
    re.compile(r"layers\.(\d+)\.mixer\.experts\.(\d+)\.gate_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.w3\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.gate_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w3\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.w3\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.gate_proj\.(?:weight|qweight|weight_packed)$"),
]

_ROUTED_2D_GATE_UP_PATTERNS = [
    re.compile(r"layers\.(\d+)\.mixer\.experts\.(\d+)\.gate_up_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_up_proj\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(?:gate_up_proj|w13)\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(?:gate_up_proj|w13)\.(?:weight|qweight|weight_packed)$"),
    re.compile(r"layers\.(\d+)\..*?experts\.(\d+)\.(?:gate_up_proj|w13)\.(?:weight|qweight|weight_packed)$"),
]

_FUSED_3D_DOWN_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|block_sparse_moe|feed_forward)\.experts\.(?:down_proj|w2)(?:\.(?:weight|weight_packed))?$")
_FUSED_3D_GATE_UP_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|block_sparse_moe|feed_forward)\.experts\.(?:gate_up_proj|w13)(?:\.(?:weight|weight_packed))?$")
_FUSED_3D_UP_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|block_sparse_moe|feed_forward)\.experts\.(?:up_proj|w1)(?:\.(?:weight|weight_packed))?$")
_FUSED_3D_GATE_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|block_sparse_moe|feed_forward)\.experts\.(?:gate_proj|w3)(?:\.(?:weight|weight_packed))?$")

_SHARED_DOWN_RE = re.compile(r"layers\.(\d+)\.(?:mixer|mlp|ffn|block_sparse_moe|feed_forward)\.shared_experts?\.(?:down_proj|w2)\.(?:weight|qweight|weight_packed)$")
_SHARED_GATE_UP_RE = re.compile(r"layers\.(\d+)\.(?:mixer|mlp|ffn|block_sparse_moe|feed_forward)\.shared_experts?\.(?:gate_up_proj|w13)\.(?:weight|qweight|weight_packed)$")
_SHARED_UP_RE = re.compile(r"layers\.(\d+)\.(?:mixer|mlp|ffn|block_sparse_moe|feed_forward)\.shared_experts?\.(?:up_proj|w1)\.(?:weight|qweight|weight_packed)$")
_SHARED_GATE_RE = re.compile(r"layers\.(\d+)\.(?:mixer|mlp|ffn|block_sparse_moe|feed_forward)\.shared_experts?\.(?:gate_proj|w3)\.(?:weight|qweight|weight_packed)$")
_DENSE_DOWN_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|ffn\.ffn|feed_forward)\.(?:down_proj|w2)\.(?:weight|qweight|weight_packed)$")
_DENSE_GATE_UP_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|ffn\.ffn|feed_forward)\.(?:gate_up_proj|w13)\.(?:weight|qweight|weight_packed)$")
_DENSE_UP_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|ffn\.ffn|feed_forward)\.(?:up_proj|w1)\.(?:weight|qweight|weight_packed)$")
_DENSE_GATE_RE = re.compile(r"layers\.(\d+)\.(?:mlp|mixer|ffn|ffn\.ffn|feed_forward)\.(?:gate_proj|w3)\.(?:weight|qweight|weight_packed)$")

# EXL3 / FITQ trellis layouts (e.g. model.layers.{L}.mlp.down_proj.trellis, layers.{L}.experts.{E}.w2.trellis)
_TRELLIS_DOWN_RE = re.compile(
    r"layers\.(\d+)\.(?:(?:mlp|mixer|ffn|ffn\.ffn|block_sparse_moe|feed_forward)\.)?(?:experts\.(\d+)\.)?(?:down_proj|w2)\.trellis$"
)
_TRELLIS_ANY_RE = re.compile(r"layers\.(\d+)\.(?:.*?\.)?(?:trellis|svh|suh)$")


@dataclass
class ModelPlan:
    kind: str  # "moe_2d", "moe_3d", "dense", "trellis", "unknown"
    arch_family: str
    hidden_size: int | None = None
    intermediate_size: int | None = None
    activation: str = "unknown"
    quant_format: str = "safetensors"
    # moe_2d: layer_id -> {expert_id: down_key}
    routed_down: dict[int, dict[int, str]] = field(default_factory=dict)
    routed_up: dict[tuple[int, int], str] = field(default_factory=dict)
    routed_gate: dict[tuple[int, int], str] = field(default_factory=dict)
    routed_gate_up: dict[tuple[int, int], str] = field(default_factory=dict)
    # moe_3d: layer_id -> fused tensor key
    fused_down: dict[int, str] = field(default_factory=dict)
    fused_up: dict[int, str] = field(default_factory=dict)
    fused_gate: dict[int, str] = field(default_factory=dict)
    fused_gate_up: dict[int, str] = field(default_factory=dict)
    # dense: layer_id -> key
    dense_down: dict[int, str] = field(default_factory=dict)
    dense_up: dict[int, str] = field(default_factory=dict)
    dense_gate: dict[int, str] = field(default_factory=dict)
    dense_gate_up: dict[int, str] = field(default_factory=dict)
    # shared experts: layer_id -> key
    shared_down: dict[int, str] = field(default_factory=dict)
    shared_up: dict[int, str] = field(default_factory=dict)
    shared_gate: dict[int, str] = field(default_factory=dict)
    shared_gate_up: dict[int, str] = field(default_factory=dict)
    # exl3 / fitq trellis: layer_id -> {expert_id_or_neg1: base_prefix}
    trellis_down: dict[int, dict[int, str]] = field(default_factory=dict)

    @property
    def layer_ids(self) -> list[int]:
        if self.kind == "moe_2d":
            return sorted(self.routed_down)
        if self.kind == "moe_3d":
            return sorted(self.fused_down)
        if self.kind == "dense":
            return sorted(self.dense_down)
        if self.kind == "trellis":
            return sorted(self.trellis_down)
        return []


def _match_any(patterns: list[re.Pattern[str]], key: str) -> re.Match[str] | None:
    for pat in patterns:
        m = pat.search(key)
        if m:
            return m
    return None


def _is_scale_key(key: str) -> bool:
    return key.endswith(
        (
            ".weight_scale",
            ".weight_scale_2",
            ".weight_scale_inv",
            ".weight_global_scale",
            ".input_global_scale",
            ".activation_scale",
            "_activation_scale",
            "_scale_inv",
            ".qscale_weight",
            ".scale",
            ".scale_weight",
            ".input_scale",
            ".qscale",
        )
    )


def _is_non_backbone_key(key: str) -> bool:
    kl = key.lower()
    return (
        kl.startswith(("vision_tower.", "vision_encoder.", "visual.", "mtp_layers.", "multi_modal_projector."))
        or ".vision_tower." in kl
        or ".vision_encoder." in kl
        or ".mtp_layers." in kl
    )


def detect_model_plan(weight_map: dict[str, str], cfg: dict[str, Any] | None = None) -> ModelPlan:
    """Detect model architecture and collect target tensor maps from weight_map."""
    cfg = cfg or {}
    lc = cfg.get("llm_config") or cfg.get("text_config") or cfg
    hidden = lc.get("hidden_size") or lc.get("dim")
    inter = lc.get("moe_intermediate_size") or lc.get("intermediate_size")
    act = str(lc.get("mlp_hidden_act") or lc.get("hidden_act") or lc.get("ffn_type") or "unknown")
    model_type = str(lc.get("model_type") or cfg.get("model_type") or "").lower()

    routed_down: dict[int, dict[int, str]] = {}
    routed_up: dict[tuple[int, int], str] = {}
    routed_gate: dict[tuple[int, int], str] = {}
    routed_gate_up: dict[tuple[int, int], str] = {}

    fused_down: dict[int, str] = {}
    fused_up: dict[int, str] = {}
    fused_gate: dict[int, str] = {}
    fused_gate_up: dict[int, str] = {}

    dense_down: dict[int, str] = {}
    dense_up: dict[int, str] = {}
    dense_gate: dict[int, str] = {}
    dense_gate_up: dict[int, str] = {}
    shared_down: dict[int, str] = {}
    shared_up: dict[int, str] = {}
    shared_gate: dict[int, str] = {}
    shared_gate_up: dict[int, str] = {}
    trellis_down: dict[int, dict[int, str]] = {}
    has_trellis = False
    has_fitq_hint = False

    for k in weight_map:
        if _is_non_backbone_key(k):
            continue
        if k.endswith(".trellis") or k.endswith(".suh") or k.endswith(".svh"):
            has_trellis = True
        if "fitq" in k.lower() or k.endswith(".trellis_scale"):
            has_fitq_hint = True

        mt = _TRELLIS_DOWN_RE.search(k)
        if mt:
            layer_id = int(mt.group(1))
            exp_id = int(mt.group(2)) if mt.group(2) is not None else -1
            prefix = k[: -len(".trellis")]
            trellis_down.setdefault(layer_id, {})[exp_id] = prefix
            continue

        if _is_scale_key(k):
            continue

        md = _match_any(_ROUTED_2D_DOWN_PATTERNS, k)
        if md:
            routed_down.setdefault(int(md.group(1)), {})[int(md.group(2))] = k
            continue
        mgu = _match_any(_ROUTED_2D_GATE_UP_PATTERNS, k)
        if mgu:
            routed_gate_up[(int(mgu.group(1)), int(mgu.group(2)))] = k
            continue
        mu = _match_any(_ROUTED_2D_UP_PATTERNS, k)
        if mu:
            routed_up[(int(mu.group(1)), int(mu.group(2)))] = k
            continue
        mg = _match_any(_ROUTED_2D_GATE_PATTERNS, k)
        if mg:
            routed_gate[(int(mg.group(1)), int(mg.group(2)))] = k
            continue

        ms = _SHARED_DOWN_RE.search(k)
        if ms:
            shared_down[int(ms.group(1))] = k
            continue
        msgu = _SHARED_GATE_UP_RE.search(k)
        if msgu:
            shared_gate_up[int(msgu.group(1))] = k
            continue
        msu = _SHARED_UP_RE.search(k)
        if msu:
            shared_up[int(msu.group(1))] = k
            continue
        msg = _SHARED_GATE_RE.search(k)
        if msg:
            shared_gate[int(msg.group(1))] = k
            continue

        if "experts." in k:
            mfd = _FUSED_3D_DOWN_RE.search(k)
            if mfd:
                fused_down[int(mfd.group(1))] = k
                continue
            mfgu = _FUSED_3D_GATE_UP_RE.search(k)
            if mfgu:
                fused_gate_up[int(mfgu.group(1))] = k
                continue
            mfu = _FUSED_3D_UP_RE.search(k)
            if mfu:
                fused_up[int(mfu.group(1))] = k
                continue
            mfg = _FUSED_3D_GATE_RE.search(k)
            if mfg:
                fused_gate[int(mfg.group(1))] = k
                continue
            continue

        mdd = _DENSE_DOWN_RE.search(k)
        if mdd:
            dense_down[int(mdd.group(1))] = k
            continue
        mdgu = _DENSE_GATE_UP_RE.search(k)
        if mdgu:
            dense_gate_up[int(mdgu.group(1))] = k
            continue
        mdu = _DENSE_UP_RE.search(k)
        if mdu:
            dense_up[int(mdu.group(1))] = k
            continue
        mdg = _DENSE_GATE_RE.search(k)
        if mdg:
            dense_gate[int(mdg.group(1))] = k
            continue

    if trellis_down:
        kind = "trellis"
        sample_p = next(iter(next(iter(trellis_down.values())).values()))
        family = _infer_family(model_type, sample_p)
    elif routed_down:
        kind = "moe_2d"
        family = _infer_family(model_type, next(iter(next(iter(routed_down.values())).values())))
    elif fused_down:
        kind = "moe_3d"
        family = _infer_family(model_type, next(iter(fused_down.values())))
    elif dense_down:
        kind = "dense"
        family = _infer_family(model_type, next(iter(dense_down.values())))
    else:
        kind = "unknown"
        family = model_type or "unknown"

    q_cfg = cfg.get("quantization_config") or {}
    q_method = str(q_cfg.get("quant_method") or "").lower()
    if "fitq" in q_method or has_fitq_hint:
        quant_format = "fitq"
    elif has_trellis or "exl3" in q_method:
        quant_format = "exl3"
    elif q_method:
        quant_format = q_method
    else:
        quant_format = "safetensors"

    return ModelPlan(
        kind=kind,
        arch_family=family,
        hidden_size=int(hidden) if hidden is not None else None,
        intermediate_size=int(inter) if inter is not None else None,
        activation=act,
        quant_format=quant_format,
        routed_down=routed_down,
        routed_up=routed_up,
        routed_gate=routed_gate,
        routed_gate_up=routed_gate_up,
        fused_down=fused_down,
        fused_up=fused_up,
        fused_gate=fused_gate,
        fused_gate_up=fused_gate_up,
        dense_down=dense_down,
        dense_up=dense_up,
        dense_gate=dense_gate,
        dense_gate_up=dense_gate_up,
        shared_down=shared_down,
        shared_up=shared_up,
        shared_gate=shared_gate,
        shared_gate_up=shared_gate_up,
        trellis_down=trellis_down,
    )


def _infer_family(model_type: str, sample_key: str) -> str:
    if "nemotron" in model_type or ".mixer.experts." in sample_key:
        return "nemotron"
    if "qwen" in model_type:
        return "qwen"
    if "deepseek" in model_type or ".ffn.experts." in sample_key:
        return "deepseek"
    if "mistral" in model_type or ".w2." in sample_key:
        return "mistral"
    if "llama" in model_type:
        return "llama"
    return model_type or "generic"


def find_scale_key(weight_map: dict[str, str], weight_key: str) -> str | None:
    """Find matching sibling scale tensor for a quantized weight key."""
    for suffix in (".weight", ".weight_packed", ".qweight"):
        if weight_key.endswith(suffix):
            stem = weight_key[: -len(suffix)]
            for cand in (
                f"{stem}.weight_scale",
                f"{stem}.weight_scale_inv",
                f"{stem}.qscale_weight",
                f"{stem}.scale_weight",
                f"{stem}.qscale",
                f"{stem}.scale",
            ):
                if cand in weight_map:
                    return cand
    for cand in (
        f"{weight_key}_scale",
        f"{weight_key}_scale_inv",
        f"{weight_key}.weight_scale",
        f"{weight_key}.scale",
    ):
        if cand in weight_map:
            return cand
    return None
