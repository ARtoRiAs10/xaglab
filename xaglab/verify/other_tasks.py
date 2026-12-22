"""Wrappers for the other two VQCC tasks: InvSqrt and DQI.

Runs the official verifier scripts read-only, parses their JSON summaries, and
exposes the scoring formulas:

* InvSqrt: ``score = Q * (Toffoli + T / 4)``
* DQI:     ``score = R(eps_plus) * Q^2 * T``
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

VERIFIER_ROOT = "/tmp/qcc_comp/verifiers"
INVSQRT_VERIFIER = f"{VERIFIER_ROOT}/invsqrt/verify_submission_invsqrt.py"
DQI_VERIFIER = f"{VERIFIER_ROOT}/dqi/verify_submission_dqi.py"
VERIFIER_REF = {
    "invsqrt": 2077360.0,
    "dqi": 24439372800000.0,
    "chemistry": 3355599588.3155365,
}


def _run_verifier(cmd: list[str], timeout: float | None = None) -> dict:
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = VERIFIER_ROOT + (os.pathsep + pp if pp else "")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    dec = json.JSONDecoder()
    payload = None
    for i, ch in enumerate(out):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(out[i:])
                if isinstance(obj, dict) and ("status" in obj or "error" in obj):
                    payload = obj
            except Exception:
                pass
    if payload is None:
        raise RuntimeError(f"verifier produced no JSON (rc={proc.returncode}): {out[-1200:]}")
    return payload


def verify_invsqrt(
    circuit: str,
    *,
    shots_per_x: int = 1,
    max_x: int | None = 1024,
    n_p: int = 10,
    max_workers: int = 2,
    seed: int | None = None,
    salt: str = "",
    timeout: float | None = 600,
) -> dict:
    """Verify an invsqrt .kmb/.kmx circuit. Defaults to a reduced max_x for speed."""
    cmd = [
        sys.executable,
        INVSQRT_VERIFIER,
        str(circuit),
        "--shots-per-x",
        str(int(shots_per_x)),
        "--max-workers",
        str(int(max_workers)),
        "--n-p",
        str(int(n_p)),
    ]
    if max_x is not None:
        cmd += ["--max-x", str(int(max_x))]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    if salt:
        cmd += ["--salt", salt]
    return _run_verifier(cmd, timeout=timeout)


def verify_dqi(
    circuit: str,
    *,
    num_shots: int = 2048,
    batch_size: int = 256,
    max_workers: int = 2,
    seed: int | None = None,
    salt: str = "",
    timeout: float | None = 900,
) -> dict:
    """Verify a DQI .kmb/.kmx circuit. Uses fewer shots than the 102400 default for speed."""
    cmd = [
        sys.executable,
        DQI_VERIFIER,
        str(circuit),
        "--num-shots",
        str(int(num_shots)),
        "--batch-size",
        str(int(batch_size)),
        "--max-workers",
        str(int(max_workers)),
    ]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    if salt:
        cmd += ["--salt", salt]
    return _run_verifier(cmd, timeout=timeout)


def invsqrt_score(num_qubits: int, toffoli_equivalent: float) -> float:
    return float(num_qubits) * float(toffoli_equivalent)


def dqi_repetition_factor(eps: float) -> float:
    if not 0.0 <= eps < 1 / 16:
        raise ValueError(f"eps must be in [0, 1/16), got {eps}")
    if eps == 0.0:
        return 1.0
    return math.log(2.0) / -math.log(0.5 + 2.0 * math.sqrt(eps))


def dqi_score(num_qubits: int, toffoli_mean: float, eps_plus: float) -> float:
    return dqi_repetition_factor(eps_plus) * float(num_qubits) ** 2 * float(toffoli_mean)


def gm_from_costs(invsqrt_cost: float, dqi_cost: float, chemistry_cost: float) -> float:
    return (
        (VERIFIER_REF["invsqrt"] / invsqrt_cost)
        * (VERIFIER_REF["dqi"] / dqi_cost)
        * (VERIFIER_REF["chemistry"] / chemistry_cost)
    ) ** (1.0 / 3.0)
