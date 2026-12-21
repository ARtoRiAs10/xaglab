"""Liveness analysis, HMR scheduling, and qubit allocation for XAG IR.

Computes, per creation step, the live set of workspace AND-nodes and assigns
physical workspace qubits with reuse driven by the schedule.  The goal is to
keep the live window <= Wmax (= 82 public) while inserting HMR deletions at
the earliest safe point.

All functions are deterministic given a seed / tie-breaking order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from xaglab.xag import AffineForm, XAGIR, XAGNode


@dataclass
class LivenessProfile:
    """Per-step live-set information."""

    # live_after_step[i] = set of node ids live just after step i's creation
    live_after_step: list[set[int]] = field(default_factory=list)
    # last_use[node_id] = last step at which the node is read
    last_use: dict[int, int] = field(default_factory=dict)
    # free_step[node_id] = step just after which the node's qubit is released
    free_step: dict[int, int] = field(default_factory=dict)
    max_live: int = 0
    live_window_violation: int = 0  # max(0, max_live - Wmax)


@dataclass
class QubitAllocation:
    """Assignment of workspace qubits to AND-nodes over time."""

    # node_id -> physical workspace qubit id (offset by selection+word qubits)
    node_to_qubit: dict[int, int] = field(default_factory=dict)
    # qubit_id -> node_id currently occupying it (at end of schedule)
    qubit_to_node: dict[int, int] = field(default_factory=dict)
    # hmr_delete_steps: list of (step, node_id) where HMR frees a qubit
    hmr_deletions: list[tuple[int, int]] = field(default_factory=list)
    width: int = 0


def compute_liveness(ir: XAGIR) -> LivenessProfile:
    """Compute live-set profile for workspace AND-nodes.

    A node is live from its creation step through its last use (inclusive).
    Its last use is the latest step (node creation or output) that reads it.
    hmr_delete_index, when set, forces release right after that step.
    """
    n = len(ir.nodes)
    # last_use initialized to the node's own creation step
    last_use: dict[int, int] = {i: i for i in range(n)}
    for i, node in enumerate(ir.nodes):
        for form in (node.A, node.B):
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1 and k < i:
                    last_use[k] = max(last_use[k], i)
                nm >>= 1
                k += 1
    # outputs count as uses after all creation steps
    for o, form in enumerate(ir.outputs):
        nm = form.node_mask
        k = 0
        while nm:
            if nm & 1:
                last_use[k] = max(last_use[k], n)  # sentinel: after all nodes
            nm >>= 1
            k += 1

    profile = LivenessProfile(last_use=last_use)
    live: set[int] = set()
    for i, node in enumerate(ir.nodes):
        if node.kind == "workspace":
            live.add(i)
        free_of = (
            node.hmr_delete_index
            if node.hmr_delete_index is not None
            else last_use[i]
        )
        # release nodes whose free step is <= current step (after this step)
        dead = [j for j in list(live) if _free_step(j, ir, last_use) <= i]
        for j in dead:
            live.discard(j)
            profile.free_step[j] = i
        profile.live_after_step.append(set(live))
        profile.max_live = max(profile.max_live, len(live))
    # nodes still live at end get free step = n
    for j in live:
        profile.free_step[j] = n
    profile.live_window_violation = max(0, profile.max_live - 82)
    return profile


def _free_step(node_id: int, ir: XAGIR, last_use: dict[int, int]) -> int:
    node = ir.nodes[node_id]
    if node.hmr_delete_index is not None:
        return node.hmr_delete_index
    return last_use[node_id]


def allocate_qubits(
    ir: XAGIR,
    profile: LivenessProfile | None = None,
    wmax: int = 82,
    selection_qubits: int = 11,
    word_qubits: int = 35,
) -> QubitAllocation:
    """Allocate physical workspace qubits with reuse.

    Greedy first-fit over steps: when a node is created, assign it the lowest
    free workspace qubit; when freed (HMR or last use), return it to the pool.

    Returns QubitAllocation with node->qubit mapping and HMR deletion steps.
    Raises ValueError if the live window exceeds wmax (cannot allocate).
    """
    if profile is None:
        profile = compute_liveness(ir)
    if profile.max_live > wmax:
        raise ValueError(
            f"live window {profile.max_live} exceeds wmax={wmax}; cannot allocate"
        )

    n = len(ir.nodes)
    public = selection_qubits + word_qubits  # 46 public qubits
    node_to_qubit: dict[int, int] = {}
    qubit_to_node: dict[int, int] = {}
    hmr_deletions: list[tuple[int, int]] = []
    free_qubits: list[int] = list(range(public, public + wmax))  # workspace pool
    next_new = public + wmax  # if we need more (shouldn't if wmax respected)

    last_use = profile.last_use
    free_step = profile.free_step

    for i, node in enumerate(ir.nodes):
        if node.kind != "workspace":
            continue
        # free qubits whose nodes are released at or before this step
        release = [q for q, nid in list(qubit_to_node.items())
                   if free_step.get(nid, n) <= i]
        for q in release:
            nid = qubit_to_node.pop(q)
            free_qubits.append(q)
            free_qubits.sort()
            if nid != i:  # don't record HMR for the node being created now
                hmr_deletions.append((i, nid))
        if not free_qubits:
            # allocate a fresh qubit (should not happen if wmax respected)
            q = next_new
            next_new += 1
        else:
            q = free_qubits.pop(0)
        node_to_qubit[node.node_id] = q
        qubit_to_node[q] = node.node_id
        node.target_qubit = q

    width = next_new  # max qubit id + 1
    return QubitAllocation(
        node_to_qubit=node_to_qubit,
        qubit_to_node=qubit_to_node,
        hmr_deletions=hmr_deletions,
        width=width,
    )


def schedule_hmr(ir: XAGIR, profile: LivenessProfile | None = None) -> list[tuple[int, int, str]]:
    """Produce an ordered HMR schedule.

    Returns list of (step, qubit, action) where action is 'hmr' or 'fixup'.
    HMR is inserted at free_step[node]; fixups (conditioned Z/CZ/CCZ/NEG)
    are conceptually attached to cancel residual phase.
    """
    if profile is None:
        profile = compute_liveness(ir)
    events: list[tuple[int, int, str]] = []
    for node_id, fs in sorted(profile.free_step.items(), key=lambda kv: kv[1]):
        node = ir.nodes[node_id]
        if node.kind == "workspace":
            q = node.target_qubit
            events.append((fs, q, "hmr"))
    events.sort(key=lambda e: e[0])
    return events
