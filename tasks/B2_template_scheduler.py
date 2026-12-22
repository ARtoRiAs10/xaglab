#!/usr/bin/env python3
"""
Agent B: Template-Based Schedule Transformer

Follows the original circuit's exact gate sequence, only modifying CCX for changed nodes.
This is the WORKING approach proven by round-trip tests.
"""

from __future__ import annotations

from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import copy

import numpy as np

from xaglab.xag import XAGIR, AffineForm, XAGNode
from xaglab.synth.compile import compile_form_into, analyze_affine_form
from xaglab.extract.lift import lift_kmb


# ---------------------------------------------------------------------------
# LNS change analysis
# ---------------------------------------------------------------------------


def match_nodes_by_creation_index(orig_ir: XAGIR, best_ir: XAGIR) -> Dict[int, int]:
    """Match best_ir.nodes to orig_ir.nodes by creation_index."""
    orig_by_ci = {}
    for node in orig_ir.nodes:
        if node.creation_index >= 0:
            orig_by_ci[node.creation_index] = node.node_id
    
    mapping = {}
    for node in best_ir.nodes:
        ci = node.creation_index
        if ci in orig_by_ci:
            mapping[node.node_id] = orig_by_ci[ci]
        else:
            mapping[node.node_id] = -1
    
    return mapping


def compute_deleted_nodes(orig_ir: XAGIR, best_ir: XAGIR, mapping: Dict[int, int]) -> Set[int]:
    orig_ids = set(range(len(orig_ir.nodes)))
    matched_ids = {v for v in mapping.values() if v >= 0}
    return orig_ids - matched_ids


def compute_modified_nodes(orig_ir: XAGIR, best_ir: XAGIR, mapping: Dict[int, int]) -> Dict[int, Dict]:
    modified = {}
    for node in best_ir.nodes:
        orig_id = mapping.get(node.node_id, -1)
        if orig_id >= 0 and orig_id < len(orig_ir.nodes):
            orig_node = orig_ir.nodes[orig_id]
            if (node.A.addr_mask != orig_node.A.addr_mask or
                node.A.node_mask != orig_node.A.node_mask or
                node.A.const != orig_node.A.const or
                node.B.addr_mask != orig_node.B.addr_mask or
                node.B.node_mask != orig_node.B.node_mask or
                node.B.const != orig_node.B.const):
                modified[node.node_id] = {
                    "A": node.A,
                    "B": node.B,
                    "fanout_mask": node.fanout_mask,
                }
    return modified


def classify_nodes(nodes: List[XAGNode], outputs: List[AffineForm], m_sel: int, n_nodes: int) -> Tuple[Set[int], Set[int]]:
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
# ExactQubitTracker: follows original schedule's assign/release exactly
# ---------------------------------------------------------------------------


class ExactQubitTracker:
    """
    Tracks qubit assignments to exactly match original schedule.
    
    Key insight: Original circuit reuses qubits at CCX time, not HMR time.
    At each CCX, the target qubit is assigned to the new node.
    The previous occupant (if any) is logically released at that point.
    HMR ops are just cleanup.
    """
    
    def __init__(self, orig_ir: XAGIR, mapping: Dict[int, int], deleted_nodes: Set[int]):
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
        self.node_qubit: Dict[int, int] = {}  # best_node_id -> qubit
        self.qubit_node: Dict[int, int] = {}  # qubit -> best_node_id
        self.next_workspace = 46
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
    
    def release_at_hmr(self, best_node_id: int, orig_node_id: int, current_step: int) -> Optional[int]:
        """Release qubit at HMR time. Returns the qubit if it was still tracked."""
        if best_node_id in self.node_qubit:
            q = self.node_qubit[best_node_id]
            del self.node_qubit[best_node_id]
            if q in self.qubit_node:
                del self.qubit_node[q]
            return q
        # Already released at CCX reuse
        return None
    
    def get(self, best_node_id: int) -> Optional[int]:
        return self.node_qubit.get(best_node_id)
    
    def is_free(self, qubit: int) -> bool:
        return qubit not in self.qubit_node
    
    def alloc_workspace(self, exclude: Set[int] = None) -> int:
        exclude = exclude or set()
        for q in range(self.next_workspace, 128):
            if q not in exclude and self.is_free(q):
                self.next_workspace = q + 1
                return q
        for q in range(46, 128):
            if q not in exclude and self.is_free(q):
                return q
        raise RuntimeError("Out of workspace!")
    
    def map_source_qubit(self, src_qubit: int) -> Optional[int]:
        """Map original source qubit to current qubit holding that node's value."""
        if src_qubit in self.qubit_node:
            best_node_id = self.qubit_node[src_qubit]
            return self.get(best_node_id)
        # Selection qubits (0-10) and word qubits (11-45) pass through
        return src_qubit


# ---------------------------------------------------------------------------
# Template-based schedule transformation
# ---------------------------------------------------------------------------


def transform_schedule(
    orig_ir: XAGIR,
    best_ir: XAGIR,
) -> Tuple[List[Dict], Dict]:
    """
    Transform original schedule to apply LNS optimizations.
    
    Keeps original gate sequence structure, only modifying CCX for changed nodes.
    """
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
    
    # Exact qubit tracker
    qtracker = ExactQubitTracker(orig_ir, mapping, deleted_nodes)
    
    # Identify compilation CXs for each original node
    ccx_indices = []
    for i, op in enumerate(orig_ir.ops):
        if op.get("kind") == "CCX":
            ccx_indices.append(i)
    
    ccx_compilation = {}  # orig_node_id -> list of CX ops
    for idx, ccx_idx in enumerate(ccx_indices):
        ccx_op = orig_ir.ops[ccx_idx]
        orig_node_id = ccx_op.get("node")
        if orig_node_id is None:
            continue
        control_qubits = set(ccx_op["q"][:2])
        start = ccx_indices[idx - 1] + 1 if idx > 0 else 0
        comp_cxs = []
        for j in range(start, ccx_idx):
            op = orig_ir.ops[j]
            if op.get("kind") == "CX" and len(op.get("q", [])) == 2:
                _, tgt = op["q"]
                if tgt in control_qubits:
                    comp_cxs.append(op)
        ccx_compilation[orig_node_id] = comp_cxs
    
    ops = []
    step = 0
    
    def add_op(kind: str, q: List[int], b=None, node_id=None) -> None:
        nonlocal step
        ops.append({"kind": kind, "q": q, "b": b, "step": step, "node": node_id})
        step += 1
    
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
            
            node = best_ir.nodes[best_node_id]
            
            # Assign target qubit at this CCX step (following original)
            target_q = qtracker.assign_at_ccx(best_node_id, orig_node_id, step)
            
            ccx_info = orig_ccx_info.get(orig_node_id, {})
            orig_controls = ccx_info.get("controls", [])
            
            if best_node_id in modified_nodes:
                # Recompile A and B for modified node
                A_form = modified_nodes[best_node_id]["A"]
                B_form = modified_nodes[best_node_id]["B"]
                
                # Allocate temps
                temp_A = qtracker.alloc_workspace(exclude={target_q})
                temp_B = qtracker.alloc_workspace(exclude={target_q, temp_A})
                
                # Compile A into temp_A
                compile_form_into(A_form, temp_A, sel_qubits, qtracker.node_qubit, m_sel, n_nodes, ops)
                step = len(ops)
                
                # Compile B into temp_B
                compile_form_into(B_form, temp_B, sel_qubits, qtracker.node_qubit, m_sel, n_nodes, ops)
                step = len(ops)
                
                # CCX with temps
                add_op("CCX", [temp_A, temp_B, target_q], node_id=best_node_id)
                
                # Free temps
                if temp_A in qtracker.qubit_node:
                    del qtracker.qubit_node[temp_A]
                if temp_B in qtracker.qubit_node:
                    del qtracker.qubit_node[temp_B]
            else:
                # Unmodified node: emit original compilation CXs with qubit mapping
                for cxc in ccx_compilation.get(orig_node_id, []):
                    cq = cxc.get("q", [])
                    if len(cq) == 2:
                        src = qtracker.map_source_qubit(cq[0])
                        tgt = cq[1]  # Control qubit - use original
                        if src is not None:
                            add_op("CX", [src, tgt], b=cxc.get("b"), node_id=best_node_id)
                
                # Emit CCX with mapped controls
                c1 = qtracker.map_source_qubit(orig_controls[0]) if len(orig_controls) > 0 else None
                c2 = qtracker.map_source_qubit(orig_controls[1]) if len(orig_controls) > 1 else None
                if c1 is not None and c2 is not None:
                    add_op("CCX", [c1, c2, target_q], node_id=best_node_id)
            
        elif kind == "HMR" and orig_node_id is not None:
            if orig_node_id in deleted_nodes:
                continue
            best_node_id = qtracker.orig_to_best.get(orig_node_id)
            if best_node_id is not None:
                qubit = qtracker.release_at_hmr(best_node_id, orig_node_id, step)
                if qubit is not None:
                    add_op("HMR", [qubit], b=b, node_id=best_node_id)
        
        elif kind == "CX" and len(q) == 2:
            # Check if this is a compilation CX we already handled
            is_compilation = False
            if orig_node_id is not None and orig_node_id in ccx_compilation:
                for cxc in ccx_compilation[orig_node_id]:
                    if cxc.get("q") == q and cxc.get("b") == b:
                        is_compilation = True
                        break
            
            if is_compilation:
                continue
            
            # Map source qubit, keep target
            src = qtracker.map_source_qubit(q[0])
            tgt = q[1]
            if src is not None:
                add_op("CX", [src, tgt], b=b, node_id=orig_node_id)
        
        else:
            # X, CZ, Z, etc. - copy as-is
            add_op(kind, q, b, orig_node_id)
    
    # Final cleanup: HMR any workspace qubit that was assigned but not HMR'd
    hmrd_qubits = set()
    for op in ops:
        if op["kind"] == "HMR":
            hmrd_qubits.add(op["q"][0])
    
    assigned_qubits = set()
    for op in ops:
        if op["kind"] == "CCX":
            assigned_qubits.add(op["q"][2])
    
    for orig_node_id in deleted_nodes:
        ccx_info = orig_ccx_info.get(orig_node_id, {})
        target_q = ccx_info.get("target", -1)
        if 46 <= target_q <= 127:
            assigned_qubits.add(target_q)
    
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


def create_scheduled_ir(best_ir: XAGIR, ops: List[Dict]) -> XAGIR:
    """Create a new IR with the scheduled ops."""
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
        print("Usage: python -m tasks.B2_template_scheduler <orig.kmb> <best.ir.json> [output.kmb]")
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
