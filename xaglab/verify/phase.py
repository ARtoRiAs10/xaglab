"""Seeded phase checker for the independent replay verifier.

Enumerates (or samples) HMR outcome branches and confirms zero residual phase
using a stabilizer-free classical phase-polynomial tracker over the
Z/CZ/CCZ/NEG fixups.  Independent of the official verifier's quantum shot
simulation.

Used by :mod:`xaglab.verify.replay` to reject circuits that leave an
uncorrected measurement kickback phase.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from xaglab.synth.phase import PhaseEvent, PhaseTracker, validate_fixups


@dataclass
class PhaseCheckRecord:
    passed: bool
    n_outcome_vars: int
    n_branches_checked: int
    failing_branches: list[int]
    reason: str | None = None


def check_phase(
    ops: list[dict],
    hmr_outcome_bits: dict[int, int],  # qubit id -> outcome var index
    n_outcome_vars: int,
    seed: int = 1,
    sample: bool = False,
    n_samples: int = 256,
) -> PhaseCheckRecord:
    """Check residual phase across HMR outcome branches.

    Args:
        ops: recorded gate ops (from IR) with kinds Z/CZ/CCZ/NEG/HMR and
             optional conditioned control bit 'b'.
        hmr_outcome_vars: mapping qubit->outcome-var index for HMR events.
        n_outcome_vars: total number of HMR outcome variables.
        seed: RNG seed for sampling (determinism).
        sample: if True and n_outcome_vars large, sample branches instead of
                full enumeration.
        n_samples: number of branches to sample when sampling.

    Returns:
        PhaseCheckRecord with pass/fail and failing branches.
    """
    events: list[PhaseEvent] = []
    outcome_counter = 0
    qubit_to_var: dict[int, int] = dict(hmr_outcome_bits)

    for op in ops:
        kind = op["kind"]
        if kind in ("APPEND", "REGISTER", "CX", "X", "CCX"):
            continue
        if kind == "HMR":
            q = op["q"][0]
            var = qubit_to_var.get(q)
            if var is None:
                var = outcome_counter
                outcome_counter += 1
                qubit_to_var[q] = var
            events.append(
                PhaseEvent(kind="HMR", qubits=[q],
                           hmr_outcome_var=var, control_bit=op.get("b"))
            )
        elif kind in ("Z", "CZ", "CCZ", "NEG"):
            events.append(
                PhaseEvent(kind=kind, qubits=list(op.get("q", [])),
                           control_bit=op.get("b"))
            )

    # n_vars must cover every classical control bit used by conditioned
    # gates (they index HMR outcome bits 0..b_max).
    max_ctrl = -1
    for ev in events:
        if ev.control_bit is not None:
            max_ctrl = max(max_ctrl, ev.control_bit)
    n_vars = max(n_outcome_vars, outcome_counter, max_ctrl + 1)

    # Build failing branch list
    tracker = PhaseTracker(n_vars)
    for ev in events:
        if ev.kind in ("Z", "NEG", "CZ", "CCZ"):
            ovars = [ev.control_bit] if ev.control_bit is not None else []
            tracker.add(1, ovars)

    failing: list[int] = []
    if n_vars <= 20 and not sample:
        for assign in range(1 << n_vars):
            branch = [(assign >> v) & 1 for v in range(n_vars)]
            if tracker.residual_phase(branch):
                failing.append(assign)
    else:
        rng = random.Random(seed)
        for _ in range(n_samples):
            branch = [rng.getrandbits(1) for _ in range(n_vars)]
            if tracker.residual_phase(branch):
                failing.append(sum(b << v for v, b in enumerate(branch)))

    passed = len(failing) == 0
    return PhaseCheckRecord(
        passed=passed,
        n_outcome_vars=n_vars,
        n_branches_checked=(1 << n_vars) if (n_vars <= 20 and not sample) else n_samples,
        failing_branches=failing,
        reason=("zero residual phase" if passed
                else f"residual phase on {len(failing)} branch(es)"),
    )
