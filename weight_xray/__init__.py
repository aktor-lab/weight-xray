"""
weight-xray: Forensic dead-weight scanner, lossless/near-lossless pruner,
and parity verifier for open-weight LLMs.

Built by Aktor Lab (@AktorLab): Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai).
"""

__version__ = "0.6.0"

from .diff import diff_targets, evaluate_diff_regression, render_diff_markdown
from .fitq import FitqFormatError, audit_fitq, parse_fitq_header, render_fitq_markdown
from .formats import analyze_tensor, ceil_mult, summarize_records
from .health import compute_2x_spark_uma_profile, render_health_markdown, run_health_suite
from .pruner import prune_model
from .scanner import scan_target
from .verifier import verify_checkpoint_structure, verify_pruned_model

__all__ = [
    "__version__",
    "FitqFormatError",
    "analyze_tensor",
    "audit_fitq",
    "ceil_mult",
    "compute_2x_spark_uma_profile",
    "diff_targets",
    "evaluate_diff_regression",
    "parse_fitq_header",
    "prune_model",
    "render_diff_markdown",
    "render_fitq_markdown",
    "render_health_markdown",
    "run_health_suite",
    "scan_target",
    "summarize_records",
    "verify_checkpoint_structure",
    "verify_pruned_model",
]
