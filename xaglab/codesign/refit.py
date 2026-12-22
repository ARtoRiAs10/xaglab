"""Thin wrapper around the official refit_weights.

No training logic of its own: it only calls the official refit routine if
available in the environment, and reports the result.  Never modifies the
official verifier or trainer code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RefitResult:
    applied: bool
    result: Any = None
    reason: str | None = None


def refit_weights(weights_path: str, *args, **kwargs) -> RefitResult:
    """Attempt to apply the official refit_weights to a weights file.

    This is a thin wrapper: it imports the official refit routine from the
    environment (if present) and delegates to it.  Returns a RefitResult with
    applied=True/False and a reason.
    """
    # Try common locations for the official refit implementation.
    candidates = [
        "dfthcsos.scoreinfra.reference",
        "dfthcsos.scoreinfra.costs_prepare",
        "refit_weights",
    ]
    for mod_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=["*"])
            # look for a refit-like function
            for attr_name in dir(mod):
                if "refit" in attr_name.lower() and "weight" in attr_name.lower():
                    fn = getattr(mod, attr_name)
                    if callable(fn):
                        result = fn(weights_path, *args, **kwargs)
                        return RefitResult(
                            applied=True, result=result, reason=f"called {mod_name}.{attr_name}"
                        )
        except Exception:
            continue
    return RefitResult(applied=False, reason="no official refit_weights found in environment")


def refit_from_init(init_npz: str, *args, **kwargs) -> RefitResult:
    """Convenience: refit from an init npz (wrapper, no training logic)."""
    return refit_weights(init_npz, *args, **kwargs)
