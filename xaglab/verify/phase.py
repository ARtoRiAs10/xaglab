"""Seeded phase checker for the independent replay verifier.

Enumerates (or samples) HMR outcome branches and confirms zero residual phase
using a stabilizer-free classical phase-polynomial tracker over the
Z/CZ/CCZ/NEG fixups.  Independent of the official verifier's quantum shot
simulation.

The tracker models each phase-contributing gate (Z, CZ, CCZ, NEG) as a parity
term over GF(2) of the classical control/HMR bits that condition it.  A
residual phase on any outcome branch indicates a missing or incorrect fixup.

Used by :mod:`xaglab.verify.replay` (optionally) and exposed via the CLI for
standalone phase auditing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from xaglab.synth.phase import PhaseEvent, PhaseTracker


@dataclass
class PhaseCheckRecord:
    passed: bool
    n_outcome_vars: int
    n_branches_checked: int
    failing_branches: list[int]
    reason: str | None = None
    n_phase_vars: int = 0


def _build_events(ops: list[dict]) -> tuple[list[PhaseEvent], int]:
    """Convert recorded gate ops into PhaseEvents.

    Returns (events, n_outcome_vars).  HMR events declare outcome variables;
    conditioned Z/CZ/CCZ/NEG gates declare a dependency on their control bit.
    """
    events: list[PhaseEvent] = []
    qubit_to_var: dict[int, int] = {}
    next_var = 0

    for op in ops:
        kind = op["kind"]
        if kind in ("APPEND", "REGISTER", "CX", "X", "CCX"):
            continue
        if kind == "HMR":
            q = op["q"][0]
            var = qubit_to_var.get(q)
            if var is None:
                var = next_var
                next_var += 1
                qubit_to_var[q] = var
            events.append(
                PhaseEvent(
                    kind="HMR",
                    qubits=[q],
                    hmr_outcome_var=var,
                    control_bit=op.get("b"),
                )
            )
        elif kind in ("Z", "CZ", "CCZ", "NEG"):
            events.append(
                PhaseEvent(
                    kind=kind,
                    qubits=list(op.get("q", [])),
                    control_bit=op.get("b"),
                )
            )

    n_vars = max(next_var, 0)
    # Conditioned gates reference classical bits 0..b_max; ensure the tracker
    # has enough variables to index them.
    max_ctrl = -1
    for ev in events:
        if ev.control_bit is not None:
            max_ctrl = max(max_ctrl, ev.control_bit)
    n_vars = max(n_vars, max_ctrl + 1)
    return events, n_vars


def check_phase(
    ops: list[dict],
    n_outcome_vars: int | None = None,
    seed: int = 1,
    sample: bool = False,
    n_samples: int = 256,
) -> PhaseCheckRecord:
    """Check residual phase across HMR outcome branches.

    Args:
        ops: recorded gate ops (from IR) with kinds Z/CZ/CCZ/NEG/HMR and
             optional conditioned control bit 'b'.
        n_outcome_vars: total number of HMR outcome variables.  If None, it is
            inferred from the ops (max HMR outcome index and max control bit).
        seed: RNG seed for sampling (determinism).
        sample: if True and n_outcome_vars large, sample branches instead of
                full enumeration.
        n_samples: number of branches to sample when sampling.

    Returns:
        PhaseCheckRecord with pass/fail and failing branches.
    """
    events, inferred = _build_events(ops)
    n_vars = n_outcome_vars if n_outcome_vars is not None else inferred

    # Register all phase-contributing events as parity terms.
    tracker = PhaseTracker(n_vars)
    for ev in events:
        if ev.kind in ("Z", "NEG", "CZ", "CCZ"):
            ovars = [ev.control_bit] if ev.control_bit is not None else []
            tracker.add(1, ovars)

    # Full enumeration when feasible, otherwise seeded sampling.
    failing: list[int] = []
    if n_vars <= 20 and not sample:
        n_checked = 1 << n_vars
        for assign in range(n_checked):
            if tracker.residual_phase([(assign >> v) & 1 for v in range(n_vars)]):
                failing.append(assign)
    else:
        n_checked = n_samples
        rng = random.Random(seed)
        for _ in range(n_samples):
            branch = [rng.getrandbits(1) for _ in range(n_vars)]
            if tracker.residual_phase(branch):
                failing.append(sum(b << v for v, b in enumerate(branch)))

    passed = len(failing) == 0
    return PhaseCheckRecord(
        passed=passed,
        n_outcome_vars=n_vars,
        n_branches_checked=n_checked,
        failing_branches=failing,
        reason=(
            "zero residual phase" if passed else f"residual phase on {len(failing)} branch(es)"
        ),
    )


def validate_fixups_record(
    events: list[PhaseEvent], fixups, n_outcome_vars: int
) -> PhaseCheckRecord:
    """Validate that fixups cancel residual phase on all branches."""
    tracker = PhaseTracker(n_outcome_vars)
    for ev in events:
        if ev.kind in ("Z", "NEG", "CZ", "CCZ"):
            ovars = [ev.control_bit] if ev.control_bit is not None else []
            tracker.add(1, ovars)
    for fx in fixups:
        ovars = [fx.condition_bit] if fx.condition_bit is not None else []
        tracker.add(1, ovars)

    failing: list[int] = []
    if n_outcome_vars <= 20:
        for assign in range(1 << n_outcome_vars):
            if tracker.residual_phase([(assign >> v) & 1 for v in range(n_outcome_vars)]):
                failing.append(assign)
    else:
        rng = random.Random(3)
        for _ in range(256):
            branch = [rng.getrandbits(1) for _ in range(n_outcome_vars)]
            if tracker.residual_phase(branch):
                failing.append(sum(b << v for v, b in enumerate(branch)))

    passed = len(failing) == 0
    return PhaseCheckRecord(
        passed=passed,
        n_outcome_vars=n_outcome_vars,
        n_branches_checked=(1 << n_outcome_vars) if n_outcome_vars <= 20 else 256,
        failing_branches=failing,
        reason=("zero residual phase" if passed else "residual phase remains"),
    )


def check_phase_ir(ir, valid_rows: int | None = None):
    """Symbolic phase-kickback checker over the circuit's own gate ops.

    Tracks packed truth tables of every qubit and each HMR outcome variable.
    For a circuit to be phase-clean, the phase coefficient of every outcome
    variable and the unconditional phase must vanish on all checked rows.
    Returns a PhaseCheckRecord-like object.
    """
    import numpy as np

    m = ir.m_sel
    naddrs = 1 << m
    nwords = (naddrs + 63) // 64
    allones = np.full(nwords, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zero = np.zeros(nwords, dtype=np.uint64)

    addr_tables = []
    for i in range(m):
        words = np.zeros(nwords, dtype=np.uint64)
        for a in range(naddrs):
            if (a >> i) & 1:
                words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
        addr_tables.append(words)
    sel_qs = ir.register_layout.get("selection", list(range(m)))
    state = {}
    for i, q in enumerate(sel_qs):
        if i < len(addr_tables):
            state[q] = addr_tables[i].copy()

    def get(q):
        if q not in state:
            state[q] = zero.copy()
        return state[q]

    phase_vars: dict[int, np.ndarray] = {}
    const_phase = zero.copy()
    next_var = 0
    for op in ir.ops:
        kind = op.get("kind")
        q = op.get("q", [])
        b = op.get("b")
        if kind == "CX":
            if len(q) >= 2:
                state[q[1]] = get(q[1]) ^ get(q[0])
        elif kind == "X":
            if q:
                state[q[0]] = get(q[0]) ^ allones
        elif kind == "CCX":
            if len(q) >= 3:
                state[q[2]] = get(q[2]) ^ (get(q[0]) & get(q[1]))
        elif kind == "HMR":
            if q:
                qb = q[0]
                val = get(qb)
                var = int(b) if b is not None else next_var
                next_var = max(next_var, var + 1)
                prev = phase_vars.get(var)
                phase_vars[var] = val.copy() if prev is None else (prev ^ val)
                state[qb] = zero.copy()
        elif kind in ("Z", "NEG"):
            if q:
                term = get(q[0])
                if kind == "NEG":
                    term = term  # NEG acts as a -1 on the branch; same parity bit
                if b is None:
                    const_phase = const_phase ^ term
                else:
                    var = int(b)
                    next_var = max(next_var, var + 1)
                    prev = phase_vars.get(var)
                    phase_vars[var] = term.copy() if prev is None else (prev ^ term)
        elif kind == "CZ":
            if len(q) >= 2:
                term = get(q[0]) & get(q[1])
                if b is None:
                    const_phase = const_phase ^ term
                else:
                    var = int(b)
                    next_var = max(next_var, var + 1)
                    prev = phase_vars.get(var)
                    phase_vars[var] = term.copy() if prev is None else (prev ^ term)
        elif kind == "CCZ":
            if len(q) >= 3:
                term = get(q[0]) & get(q[1]) & get(q[2])
                if b is None:
                    const_phase = const_phase ^ term
                else:
                    var = int(b)
                    next_var = max(next_var, var + 1)
                    prev = phase_vars.get(var)
                    phase_vars[var] = term.copy() if prev is None else (prev ^ term)
        # CX/X/CCX don't directly contribute phase

    rows = naddrs if valid_rows is None else min(int(valid_rows), naddrs)

    def nonzero_rows(words):
        out = []
        for a in range(rows):
            if int((words[a >> 6] >> (a & 63)) & 1):
                out.append(a)
        return out

    failing = []
    bad_const = nonzero_rows(const_phase)
    if bad_const:
        failing.extend(bad_const[:16])
    for var, words in phase_vars.items():
        bad = nonzero_rows(words)
        if bad:
            failing.extend(bad[:16])
    passed = len(failing) == 0
    return PhaseCheckRecord(
        passed=passed,
        n_outcome_vars=max(next_var, 0),
        n_branches_checked=rows,
        failing_branches=sorted(set(failing)),
        reason="zero residual phase" if passed else "residual phase on checked rows",
        n_phase_vars=len(phase_vars),
    )
