"""
weight-xray: Forensic dead-weight scanner, lossless/near-lossless pruner,
and parity verifier for open-weight LLMs.

Built by Aktor Lab (@AktorLab): Lasse (@lasse_ai) and Niklas Lenz (@niklaslenz_ai).
"""

__version__ = "0.2.0"

from .formats import analyze_tensor, ceil_mult, summarize_records
from .pruner import prune_model
from .scanner import scan_target
from .verifier import verify_pruned_model

__all__ = [
    "__version__",
    "analyze_tensor",
    "ceil_mult",
    "prune_model",
    "scan_target",
    "summarize_records",
    "verify_pruned_model",
]
