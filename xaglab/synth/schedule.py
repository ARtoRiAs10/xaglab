"""
XAG Schedule Transformer: Exact Original Qubit Reuse.

This module transforms the schedule by following the original circuit's exact
qubit assignment and release pattern. For round-trip (no deletions), this
should produce identical qubit usage. For LNS-optimized IRs, deleted nodes'
qubits are freed early and reused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xaglab.extract.lift import lift_kmb
from xaglab.synth.compile import analyze_affine_form, compile_form_into
from xaglab.xag import XAGIR, AffineForm, XAGNode

# ---------------------------------------------------------------------------
# Factorization extraction
# ---------------------------------------------------------------------------


@dataclass
class Factorization:
    base: np.ndarray
    coeff: np.ndarray
    ccx_order: list[int]


def extract_factorization(ir: XAGIR) -> Factorization:
    n_nodes = len(ir.nodes)
    n_output_bits = ir.n_output_bits

    base = np.zeros(n_output_bits, dtype=np.uint8)
    coeff = np.zeros((n_output_bits, n_nodes), dtype=np.uint8)
    
    for bit in range(n_output_bits):
        form = ir.outputs[bit]
        base[bit] = form.const
        if form.node_mask:
            for node_id in range(n_nodes):
                if (form.node_mask >> node_id) & 1:
                    coeff[bit, node_id] = 1
    
    ccx_order = []
    for op in ir.ops:
        if op.get("kind") == "CCX" and op.get("node") is not None:
            ccx_order.append(op["node"])
    
    return Factorization(base=base, coeff=coeff, ccx_order=ccx_order)


# ---------------------------------------------------------------------------
# LNS change analysis
# ---------------------------------------------------------------------------


def match_nodes_by_creation_index(orig_ir: XAGIR, best_ir: XAGIR) -> dict[int, int]:
    """Match best_ir.nodes to orig_ir.nodes by creation_index.
    Only considers orig nodes that have a corresponding best node.
    """
    best_cis = {node.creation_index for node in best_ir.nodes if node.creation_index >= 0}
    
    orig_by_ci = {}
    for node in orig_ir.nodes:
        if node.creation_index in best_cis:
            orig_by_ci[node.creation_index] = node.node_id
    
    mapping = {}
    for node in best_ir.nodes:
        ci = node.creation_index
        if ci in orig_by_ci:
            mapping[node.node_id] = orig_by_ci[ci]
        else:
            mapping[node.node_id] = -1
    
    return mapping


def compute_deleted_nodes(orig_ir: XAGIR, best_ir: XAGIR, mapping: dict[int, int]) -> set[int]:
    orig_ids = set(range(len(orig_ir.nodes)))
    matched_ids = {v for v in mapping.values() if v >= 0}
    return orig_ids - matched_ids


def compute_modified_nodes(orig_ir: XAGIR, best_ir: XAGIR, mapping: dict[int, int]) -> dict[int, dict]:
    """
    Compute modifications for nodes that exist in both.
    NOTE: This compares raw forms. After deletions, node_mask bits are renumbered,
    so forms will appear different even if logically equivalent.
    For true LNS integration, we need to compare logical forms accounting for
    the node index mapping, or use the factorization-based pebbling approach.
    """
    modified = {}
    for node in best_ir.nodes:
        orig_id = mapping.get(node.node_id, -1)
        if orig_id >= 0 and orig_id < len(orig_ir.nodes):
            orig_node = orig_ir.nodes[orig_id]
            # Only mark as modified if addr_mask or const changed
            # (node_mask changes are expected due to index renumbering)
            if (node.A.addr_mask != orig_node.A.addr_mask or
                node.A.const != orig_node.A.const or
                node.B.addr_mask != orig_node.B.addr_mask or
                node.B.const != orig_node.B.const):
                modified[node.node_id] = {
                    "A": node.A,
                    "B": node.B,
                    "fanout_mask": node.fanout_mask,
                }
    return modified


def classify_nodes(nodes: list[XAGNode], outputs: list[AffineForm], m_sel: int, n_nodes: int) -> tuple[set[int], set[int]]:
    workspace = set()
    output = set()
    has_children = set()
    for node in nodes:
        _, A_nodes = analyze_affine_form(node.A, m_sel, n_nodes)
        _, B_nodes = analyze_affine_form(node.B, m_sel, n_nodes)
        for dep in A_nodes + B_nodes:
            has_children.add(dep)
    for node in nodes:
        if node.node_id in has_children:
            workspace.add(node.node_id)
        else:
            output.add(node.node_id)
    return workspace, output


# ---------------------------------------------------------------------------
# Exact qubit tracker: follows original schedule's assign/release
# ---------------------------------------------------------------------------


class ExactQubitTracker:
    """
    Tracks qubit assignments to exactly match original schedule.
    
    Key insight: Original circuit reuses qubits at CCX time, not HMR time.
    At each CCX, the target qubit is assigned to the new node.
    The previous occupant (if any) is logically released at that point.
    HMR ops are just cleanup.
    """
    
    def __init__(self, orig_ir: XAGIR, mapping: dict[int, int], deleted_nodes: set[int]):
        self.orig_to_best = {v: k for k, v in mapping.items() if v >= 0}
        self.deleted_nodes = deleted_nodes
        self.best_to_orig = {k: v for k, v in mapping.items() if v >= 0}
        
        # Extract original CCX assignments in order
        self.orig_ccx_assignments = []  # list of (orig_node_id, target_q, step)
        for step, op in enumerate(orig_ir.ops):
            if op.get("kind") == "CCX" and op.get("node") is not None:
                orig_node_id = op["node"]
                target_q = op["q"][2] if len(op["q"]) >= 3 else -1
                self.orig_ccx_assignments.append((orig_node_id, target_q, step))
        
        # Current state
        self.node_qubit: dict[int, int] = {}  # best_node_id -> qubit
        self.qubit_node: dict[int, int] = {}  # qubit -> best_node_id
        self.next_workspace = 46
        
        # Track which original CCX index we're at
        self.ccx_index = 0
    
    def assign_at_ccx(self, best_node_id: int, orig_node_id: int, current_step: int) -> int:
        """Assign qubit at CCX time, following original schedule."""
        # Find the original CCX assignment for this node
        target_q = -1
        for onid, tq, st in self.orig_ccx_assignments:
            if onid == orig_node_id:
                target_q = tq
                break
        
        if target_q == -1:
            return self.alloc_workspace()
        
        # If target is word qubit, use as-is
        if 11 <= target_q <= 45:
            self.node_qubit[best_node_id] = target_q
            self.qubit_node[target_q] = best_node_id
            return target_q
        
        # For workspace qubit: if occupied, release previous occupant (original reuses at CCX)
        if target_q >= 46 and target_q <= 127:
            if target_q in self.qubit_node:
                # Previous occupant logically released - remove from tracking
                prev_best = self.qubit_node[target_q]
                del self.node_qubit[prev_best]
                del self.qubit_node[target_q]
            
            self.node_qubit[best_node_id] = target_q
            self.qubit_node[target_q] = best_node_id
            return target_q
        
        return self.alloc_workspace()
    
    def release_at_hmr(self, best_node_id: int, orig_node_id: int, current_step: int) -> int | None:
        """Release qubit at HMR time. Returns the qubit if it was still tracked."""
        if best_node_id in self.node_qubit:
            q = self.node_qubit[best_node_id]
            del self.node_qubit[best_node_id]
            if q in self.qubit_node:
                del self.qubit_node[q]
            return q
        # Already released at CCX reuse
        return None
    
    def get(self, best_node_id: int) -> int | None:
        return self.node_qubit.get(best_node_id)
    
    def is_free(self, qubit: int) -> bool:
        return qubit not in self.qubit_node
    
    def alloc_workspace(self, exclude: set[int] = None) -> int:
        exclude = exclude or set()
        for q in range(self.next_workspace, 128):
            if q not in exclude and self.is_free(q):
                self.next_workspace = q + 1
                return q
        for q in range(46, 128):
            if q not in exclude and self.is_free(q):
                return q
        raise RuntimeError("Out of workspace!")
    
    def map_source_qubit(self, src_qubit: int) -> int | None:
        """Map original source qubit to current qubit holding that node's value."""
        if src_qubit in self.qubit_node:
            best_node_id = self.qubit_node[src_qubit]
            return self.get(best_node_id)
        # Selection qubits (0-10) and word qubits (11-45) pass through
        return src_qubit


# ---------------------------------------------------------------------------
# Schedule transformation: follow original exactly
# ---------------------------------------------------------------------------


def transform_schedule(
    orig_ir: XAGIR,
    best_ir: XAGIR,
) -> tuple[list[dict], dict]:
    """Transform schedule following original qubit reuse exactly."""
    mapping = match_nodes_by_creation_index(orig_ir, best_ir)
    deleted_nodes = compute_deleted_nodes(orig_ir, best_ir, mapping)
    modified_nodes = compute_modified_nodes(orig_ir, best_ir, mapping)
    workspace_nodes, output_nodes = classify_nodes(best_ir.nodes, best_ir.outputs, best_ir.m_sel, len(best_ir.nodes))
    
    # Fast path: if no changes, return original ops exactly
    if len(deleted_nodes) == 0 and len(modified_nodes) == 0 and len(mapping) == len(orig_ir.nodes):
        ops = []
        for step, op in enumerate(orig_ir.ops):
            ops.append({**op, "step": step})
        info = {
            "orig_nodes": len(orig_ir.nodes),
            "best_nodes": len(best_ir.nodes),
            "deleted_nodes": 0,
            "modified_nodes": 0,
            "mapped_nodes": len(mapping),
            "new_nodes": 0,
            "total_ops": len(ops),
            "ccx_count": sum(1 for o in ops if o["kind"] == "CCX"),
            "hmr_count": sum(1 for o in ops if o["kind"] == "HMR"),
        }
        return ops, info
    
    # For LNS-optimized IRs: keep all non-CCX ops exactly, only modify CCX/HMR
    n_nodes = len(best_ir.nodes)
    m_sel = best_ir.m_sel
    n_output_bits = best_ir.n_output_bits
    
    sel_qubits = list(range(m_sel))
    word_qubits = []
    for j in range(n_output_bits // 7):
        word_qubits.extend(best_ir.register_layout.get(f"word_{j}", []))
    if len(word_qubits) < n_output_bits:
        word_qubits = list(range(11, 46))[:n_output_bits]
    
    # Build orig_to_best mapping
    orig_to_best = {v: k for k, v in mapping.items() if v >= 0}
    
    # Pre-scan original CCXs for target qubits and control qubits
    orig_ccx_info = {}
    for op in orig_ir.ops:
        if op.get("kind") == "CCX" and op.get("node") is not None:
            orig_node_id = op["node"]
            q = op["q"]
            orig_ccx_info[orig_node_id] = {
                "target": q[2] if len(q) >= 3 else -1,
                "controls": q[:2] if len(q) >= 2 else [],
            }
    
    ops = []
    step = 0
    
    def add_op(kind: str, q: list[int], b=None, node_id=None) -> None:
        nonlocal step
        ops.append({"kind": kind, "q": q, "b": b, "step": step, "node": node_id})
        step += 1
    
    # Track current qubit assignment for nodes (for modified node recompilation)
    # For unmodified nodes, we use original qubits from orig_ccx_info
    node_qubit = {}  # best_node_id -> qubit
    
    # Process all original ops in order
    for i, op in enumerate(orig_ir.ops):
        kind = op.get("kind")
        q = op.get("q", [])
        b = op.get("b")
        orig_node_id = op.get("node")
        
        if kind == "CCX" and orig_node_id is not None:
            if orig_node_id in deleted_nodes:
                continue
            
            best_node_id = orig_to_best.get(orig_node_id)
            if best_node_id is None or best_node_id >= n_nodes:
                continue
            
            ccx_info = orig_ccx_info.get(orig_node_id, {})
            target_q = ccx_info.get("target", -1)
            
            # Record qubit assignment for this node
            node_qubit[best_node_id] = target_q
            
            if best_node_id in modified_nodes:
                # Recompile A and B for modified node
                A_form = modified_nodes[best_node_id]["A"]
                B_form = modified_nodes[best_node_id]["B"]
                
                # Allocate temps (use any free workspace qubits)
                temp_A = 46
                while temp_A in node_qubit.values() or temp_A == target_q:
                    temp_A += 1
                temp_B = temp_A + 1
                while temp_B in node_qubit.values() or temp_B == target_q or temp_B == temp_A:
                    temp_B += 1
                
                # Compile A into temp_A
                compile_form_into(A_form, temp_A, sel_qubits, node_qubit, m_sel, n_nodes, ops)
                step = len(ops)
                
                # Compile B into temp_B
                compile_form_into(B_form, temp_B, sel_qubits, node_qubit, m_sel, n_nodes, ops)
                step = len(ops)
                
                # CCX with temps
                add_op("CCX", [temp_A, temp_B, target_q], node_id=best_node_id)
            else:
                # Unmodified node: keep original CCX exactly
                add_op("CCX", q, b=b, node_id=best_node_id)
        
        elif kind == "HMR" and orig_node_id is not None:
            if orig_node_id in deleted_nodes:
                continue
            best_node_id = orig_to_best.get(orig_node_id)
            if best_node_id is not None:
                add_op("HMR", q, b=b, node_id=best_node_id)
        
        else:
            # All other ops (CX, X, CZ, Z, etc.) - copy exactly as-is
            add_op(kind, q, b, orig_node_id)
    
    # Final cleanup: HMR any workspace qubit that was assigned but not HMR'd
    # Track which qubits were HMR'd
    hmrd_qubits = set()
    for op in ops:
        if op["kind"] == "HMR":
            hmrd_qubits.add(op["q"][0])
    
    # Track which qubits were assigned via CCX
    assigned_qubits = set()
    for op in ops:
        if op["kind"] == "CCX":
            assigned_qubits.add(op["q"][2])
    
    # Also include qubits from deleted nodes' original CCXs
    for orig_node_id in deleted_nodes:
        ccx_info = orig_ccx_info.get(orig_node_id, {})
        target_q = ccx_info.get("target", -1)
        if 46 <= target_q <= 127:
            assigned_qubits.add(target_q)
    
    # HMR any assigned workspace qubit not yet HMR'd
    for q in assigned_qubits:
        if 46 <= q <= 127 and q not in hmrd_qubits:
            add_op("HMR", [q], b=10000, node_id=None)
    
    info = {
        "orig_nodes": len(orig_ir.nodes),
        "best_nodes": len(best_ir.nodes),
        "deleted_nodes": len(deleted_nodes),
        "modified_nodes": len(modified_nodes),
        "mapped_nodes": sum(1 for v in mapping.values() if v >= 0),
        "new_nodes": sum(1 for v in mapping.values() if v == -1),
        "total_ops": len(ops),
        "ccx_count": sum(1 for o in ops if o["kind"] == "CCX"),
        "hmr_count": sum(1 for o in ops if o["kind"] == "HMR"),
    }
    
    return ops, info


def create_scheduled_ir(best_ir: XAGIR, ops: list[dict]) -> XAGIR:
    scheduled_ir = XAGIR(
        m_sel=best_ir.m_sel,
        n_output_bits=best_ir.n_output_bits,
        nodes=best_ir.nodes,
        outputs=best_ir.outputs,
        name=best_ir.name,
        version=best_ir.version,
        ops=ops,
        register_layout=best_ir.register_layout,
    )
    return scheduled_ir


# ---------------------------------------------------------------------------
# CLI / Testing
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python -m xaglab.synth.schedule <orig.kmb> <best.ir.json> [output.kmb]")
        sys.exit(1)
    
    orig_path = sys.argv[1]
    best_path = sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else "/tmp/scheduled.kmb"
    
    orig_ir = lift_kmb(orig_path)
    best_ir = XAGIR.from_json(path=best_path)
    
    ops, info = transform_schedule(orig_ir, best_ir)
    print(f"Schedule transform info: {info}")
    
    scheduled_ir = create_scheduled_ir(best_ir, ops)
    
    from xaglab.emit import emit_kmb
    emit_kmb(scheduled_ir, out_path)
    print(f"Wrote scheduled circuit to {out_path}")
    
    from xaglab.verify import replay_circuit, target_table_from_kickmix
    target = target_table_from_kickmix(orig_path, seed=42, num_valid=1219)
    res = replay_circuit(out_path, target=target, num_valid=1219, shots_per_address=1, seed=42)
    print(f"Replay: {'PASS' if res.passed else 'FAIL'}")
    if not res.passed:
        print(f"Reason: {res.reason}")
        print(f"First bad: address={res.first_bad_address}, bit={res.first_bad_bit}")


# ---------------------------------------------------------------------------
# Pressure-aware scheduling API (improvement #3)
# ---------------------------------------------------------------------------


def pressure_trace(ops: list[dict], workspace: set[int] | None = None) -> list[int]:
    """Return a per-op live workspace-qubit count trace."""
    if workspace is None:
        workspace = set(range(46, 128))
    active: set[int] = set()
    trace: list[int] = []
    for op in ops:
        kind = op.get("kind")
        q = op.get("q", [])
        if kind == "CCX" and len(q) >= 3 and q[2] in workspace:
            active.add(q[2])
        elif kind == "HMR" and q and q[0] in workspace:
            active.discard(q[0])
        elif kind == "X" and q and q[0] in workspace:
            active.add(q[0])
        trace.append(len(active))
    return trace


def schedule_with_pressure(
    ir: XAGIR,
    max_live: int = 82,
    strategy: str = "su",
    trace_path: str | None = None,
    *,
    allow_remat: bool = True,
    emit_hmr: bool = True,
    valid_rows: int | None = None,
):
    """Schedule an XAG IR under a workspace-live cap.

    Returns ``(scheduled_ir, ScheduleResult)``.  If ``trace_path`` is given,
    writes the pressure trace and summary as JSON.
    """
    from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

    cfg = PebbleConfig(
        max_live=max_live,
        allow_remat=allow_remat,
        emit_hmr=emit_hmr,
        strategy=strategy,
        valid_rows=valid_rows,
    )
    result = pebble(ir, cfg)
    scheduled = apply_schedule(ir, result)
    if trace_path is not None:
        import json
        from pathlib import Path

        payload = {
            "strategy": strategy,
            "max_live": max_live,
            "peak_live": result.peak_live,
            "mode": result.mode,
            "ccx": result.ccx_count,
            "remat_set": sorted(result.remat_set),
            "extra_ccx": result.extra_ccx,
            "trace": result.pressure_trace,
            "ops_live_trace": pressure_trace(result.ops),
        }
        Path(trace_path).write_text(json.dumps(payload, indent=2))
    return scheduled, result
