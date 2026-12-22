"""
weight-xray: Forensic dead-weight scanner, lossless/near-lossless pruner,
and parity verifier for open-weight LLMs.

Built by Aktor Lab (@AktorLab): Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai).
"""

__version__ = "0.4.0"

from .formats import analyze_tensor, ceil_mult, summarize_records
from .health import render_health_markdown, run_health_suite
from .pruner import prune_model
from .scanner import scan_target
from .verifier import verify_checkpoint_structure, verify_pruned_model

__all__ = [
    "__version__",
    "analyze_tensor",
    "ceil_mult",
    "prune_model",
    "render_health_markdown",
    "run_health_suite",
    "scan_target",
    "summarize_records",
    "verify_checkpoint_structure",
    "verify_pruned_model",
]
