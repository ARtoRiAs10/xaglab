#!/usr/bin/env python3
"""
Agent B: Factorization-Based Pebbling Scheduler

Compiles optimized XAG DAG → valid gate sequence with proper qubit allocation.
This is the CRITICAL BLOCKER for LNS integration.
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

import numpy as np

from xaglab.xag import XAGIR, AffineForm, XAGNode
from xaglab.synth.compile import compile_form_into, analyze_affine_form
from xaglab.extract.lift import lift_kmb


# ---------------------------------------------------------------------------
# Factorization extraction
# ---------------------------------------------------------------------------


@dataclass
class Factorization:
    """GF(2) factorization extracted from original circuit."""
    base: np.ndarray          # shape (35,), uint8 (0/1)
    coeff: np.ndarray         # shape (35, n_nodes), uint8 (0/1)
    ccx_order: List[int]      # original node_ids in CCX order


def extract_factorization(ir: XAGIR) -> Factorization:
    """Extract GF(2) factorization from original IR ops."""
    n_nodes = len(ir.nodes)
    n_output_bits = ir.n_output_bits
    m_sel = ir.m_sel
    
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
    """Compute modifications for nodes that exist in both.
    Only marks nodes where forms actually differ.
    """
    modified = {}
    for node in best_ir.nodes:
        orig_id = mapping.get(node.node_id, -1)
        if orig_id >= 0 and orig_id < len(orig_ir.nodes):
            orig_node = orig_ir.nodes[orig_id]
            # Check if forms actually changed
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
# Pebbling scheduler with output-integrated writes
# ---------------------------------------------------------------------------


class WorkspacePool:
    """Manages workspace qubit allocation (46-127)."""
    
    def __init__(self):
        self._free_list = list(range(46, 128))
        self.allocated = set()
    
    def alloc(self, exclude: Set[int] = None) -> int:
        exclude = exclude or set()
        for q in self._free_list:
            if q not in exclude and q not in self.allocated:
                self.allocated.add(q)
                return q
        for q in range(46, 128):
            if q not in self.allocated and q not in exclude:
                self.allocated.add(q)
                return q
        raise RuntimeError("Out of workspace!")
    
    def release(self, q: int):
        if q in self.allocated:
            self.allocated.remove(q)
            if q not in self._free_list:
                self._free_list.append(q)


def compute_refcounts_and_users(
    nodes: List[XAGNode], 
    outputs: List[AffineForm], 
    m_sel: int, 
    n_nodes: int
) -> Tuple[Dict[int, int], Dict[int, Set[int]]]:
    """Compute refcount (num children + num outputs) and users (output bits) for each node."""
    refcount = defaultdict(int)
    users = defaultdict(set)
    
    for node in nodes:
        _, A_nodes = analyze_affine_form(node.A, m_sel, n_nodes)
        _, B_nodes = analyze_affine_form(node.B, m_sel, n_nodes)
        for dep in A_nodes + B_nodes:
            refcount[dep] += 1
    
    for bit, form in enumerate(outputs):
        _, node_bits = analyze_affine_form(form, m_sel, n_nodes)
        for nid in node_bits:
            refcount[nid] += 1
            users[nid].add(bit)
    
    return dict(refcount), users


def compute_bit_remaining(outputs: List[AffineForm], m_sel: int, n_nodes: int) -> Dict[int, int]:
    """Compute number of remaining node dependencies per output bit."""
    bit_remaining = {}
    for bit, form in enumerate(outputs):
        _, node_bits = analyze_affine_form(form, m_sel, n_nodes)
        bit_remaining[bit] = len(node_bits)
    return bit_remaining


def schedule_with_factorization(
    best_ir: XAGIR,
    orig_ir: XAGIR,
    factorization: Factorization,
    mapping: Dict[int, int],
    deleted_nodes: Set[int],
    modified_nodes: Dict[int, Dict],
) -> List[Dict]:
    """
    Schedule best_ir following the original CCX order with incremental output writes.
    
    This is the CORE FUNCTION that compiles LNS-optimized IR to valid circuit.
    
    Key algorithm:
    1. Filter original CCX order → evaluation order for best_ir nodes
    2. Compute last_use including OUTPUT WRITES at each node's step
    3. Emit CX to word qubits INCREMENTALLY after each node (like original 5010 writes)
    4. HMR when refcount reaches 0 (not at end) → keeps live ≤ 82
    5. Compile modified nodes' new forms; copy unmodified nodes' forms
    """
    n_nodes = len(best_ir.nodes)
    m_sel = best_ir.m_sel
    n_output_bits = best_ir.n_output_bits
    
    # Classify nodes
    workspace_nodes, output_nodes = classify_nodes(best_ir.nodes, best_ir.outputs, m_sel, n_nodes)
    print(f"Node classification: workspace={len(workspace_nodes)}, output={len(output_nodes)}")
    
    # Qubit assignments
    sel_qubits = list(range(m_sel))
    word_qubits = []
    for j in range(n_output_bits // 7):
        word_qubits.extend(best_ir.register_layout.get(f"word_{j}", []))
    if len(word_qubits) < n_output_bits:
        word_qubits = list(range(11, 46))[:n_output_bits]
    
    # Build reverse mapping: orig_node_id -> best_node_id
    orig_to_best = {v: k for k, v in mapping.items() if v >= 0}
    
    # Filter original CCX order to get evaluation order for best_ir
    eval_order = []
    for orig_node_id in factorization.ccx_order:
        if orig_node_id in deleted_nodes:
            continue
        best_node_id = orig_to_best.get(orig_node_id)
        if best_node_id is not None and best_node_id < n_nodes:
            eval_order.append(best_node_id)
    
    # Add any nodes not in original CCX order
    for node_id in range(n_nodes):
        if node_id not in eval_order:
            eval_order.append(node_id)
    
    print(f"Evaluation order: {len(eval_order)} nodes (orig CCX order: {len(factorization.ccx_order)})")
    
    # Compute refcounts and users for best_ir
    refcount, users = compute_refcounts_and_users(
        best_ir.nodes, best_ir.outputs, m_sel, n_nodes
    )
    
    # Compute bit_remaining
    bit_remaining = compute_bit_remaining(best_ir.outputs, m_sel, n_nodes)
    
    # Workspace pool
    ws = WorkspacePool()
    node_qubit = {}
    ops = []
    step = 0
    computed = set()
    
    def add_op(kind: str, q: List[int], b=None, node_id=None) -> None:
        nonlocal step
        ops.append({"kind": kind, "q": q, "b": b, "step": step, "node": node_id})
        step += 1
    
    def try_hmr(node_id: int):
        """Try to HMR a node if refcount is 0 and it's computed."""
        if node_id in node_qubit and refcount.get(node_id, 0) == 0 and node_id in computed:
            q = node_qubit[node_id]
            add_op("HMR", [q], b=10000, node_id=node_id)
            del node_qubit[node_id]
            ws.release(q)
    
    # For each node in evaluation order
    for step_idx, node_id in enumerate(eval_order):
        node = best_ir.nodes[node_id]
        is_output_node = node_id in output_nodes
        
        if is_output_node:
            # Output node: compute directly into word qubit
            target_q = None
            for bit in users.get(node_id, set()):
                target_q = word_qubits[bit]
                break
            if target_q is None:
                target_q = ws.alloc()
        else:
            # Workspace node: allocate workspace qubit
            target_q = ws.alloc()
        
        # Allocate temp qubits for A and B
        temp_A = ws.alloc(exclude={target_q})
        temp_B = ws.alloc(exclude={target_q, temp_A})
        
        # Get forms (use modified if available)
        if node_id in modified_nodes:
            A_form = modified_nodes[node_id]["A"]
            B_form = modified_nodes[node_id]["B"]
        else:
            A_form = node.A
            B_form = node.B
        
        # Compile A into temp_A
        compile_form_into(A_form, temp_A, sel_qubits, node_qubit, m_sel, n_nodes, ops)
        step = len(ops)
        
        # Compile B into temp_B
        compile_form_into(B_form, temp_B, sel_qubits, node_qubit, m_sel, n_nodes, ops)
        step = len(ops)
        
        # CCX
        add_op("CCX", [temp_A, temp_B, target_q], node_id=node_id)
        
        # Store node result
        node_qubit[node_id] = target_q
        computed.add(node_id)
        
        # Free temps
        ws.release(temp_A)
        ws.release(temp_B)
        
        # Decrement refcount of parents
        _, A_nodes = analyze_affine_form(node.A, m_sel, n_nodes)
        _, B_nodes = analyze_affine_form(node.B, m_sel, n_nodes)
        for parent_id in A_nodes + B_nodes:
            refcount[parent_id] -= 1
            if refcount[parent_id] == 0:
                try_hmr(parent_id)
        
        # Emit incremental output writes for this node (KEY: mimics original 5010 writes)
        # For output nodes: result already in word qubit, no CX needed
        # For workspace nodes: CX from workspace qubit to word qubit
        for bit in users.get(node_id, set()):
            bit_remaining[bit] -= 1
            if bit_remaining[bit] == 0:
                if is_output_node:
                    # Output node already computed directly into word qubit
                    pass
                else:
                    # Workspace node: CX from workspace to word qubit
                    add_op("CX", [target_q, word_qubits[bit]], node_id=node_id)
                
                # Decrement refcount of all nodes contributing to this output
                form = best_ir.outputs[bit]
                _, out_nodes = analyze_affine_form(form, m_sel, n_nodes)
                for nid in out_nodes:
                    refcount[nid] -= 1
                    if refcount[nid] == 0:
                        try_hmr(nid)
        
        # Try HMR for current node (only workspace nodes)
        if not is_output_node:
            try_hmr(node_id)
    
    # Write any remaining output bits (constants, selection bits)
    for bit in range(n_output_bits):
        if bit_remaining.get(bit, 0) > 0:
            form = best_ir.outputs[bit]
            target_word_q = word_qubits[bit]
            
            # Constant term
            if form.const:
                add_op("X", [target_word_q], node_id=None)
            
            # Selection bits
            for i in range(m_sel):
                if (form.addr_mask >> i) & 1:
                    add_op("CX", [sel_qubits[i], target_word_q], node_id=None)
    
    # HMR any remaining workspace nodes
    for nid, q in list(node_qubit.items()):
        if nid in workspace_nodes:
            add_op("HMR", [q], b=10000, node_id=nid)
            ws.release(q)
    
    return ops


def transform_schedule_with_factorization(
    orig_ir: XAGIR,
    best_ir: XAGIR,
) -> Tuple[List[Dict], Dict]:
    """
    Transform schedule using factorization-based pebbling.
    This is the MAIN ENTRY POINT for LNS-optimized IRs.
    """
    # Extract factorization from original
    factorization = extract_factorization(orig_ir)
    
    # Match nodes by creation_index
    mapping = match_nodes_by_creation_index(orig_ir, best_ir)
    
    # Compute deleted nodes
    deleted_nodes = compute_deleted_nodes(orig_ir, best_ir, mapping)
    
    # Compute modified nodes
    modified_nodes = compute_modified_nodes(orig_ir, best_ir, mapping)
    
    # Apply schedule
    ops = schedule_with_factorization(
        best_ir, orig_ir, factorization, mapping, deleted_nodes, modified_nodes
    )
    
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


def test_factorization_scheduler():
    """Test the factorization scheduler on slot 0 with LNS-optimized IR."""
    from xaglab.synth import run_lns
    from xaglab.truth import CareMask
    from xaglab.verify import target_table_from_kickmix, replay_circuit
    from xaglab.emit import emit_kmb
    import tempfile
    import os
    
    class ValidCareMask:
        def __init__(self, num_valid=1219):
            self.num_valid = num_valid
        def get(self, addr, bit):
            return addr < self.num_valid
        def cared_addresses(self):
            return list(range(self.num_valid))
    
    orig_path = '/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb'
    orig_ir = lift_kmb(orig_path)
    target = target_table_from_kickmix(orig_path, seed=42, num_valid=1219)
    care = ValidCareMask(1219)
    
    print("Running LNS to get optimized IR...")
    best_ir, obj = run_lns(orig_ir, target, care, seed=42, budget_cpu_hours=0.05, 
                            checkpoint_path='/tmp/lns_test_sched.ckpt.json', resume=False, num_workers=1)
    
    print(f"LNS result: {obj}, nodes: {len(best_ir.nodes)} (orig: {len(orig_ir.nodes)})")
    
    print("Running factorization-based scheduler...")
    ops, info = transform_schedule_with_factorization(orig_ir, best_ir)
    print(f"Schedule info: {info}")
    
    scheduled_ir = create_scheduled_ir(best_ir, ops)
    
    # Emit and test
    fd, path = tempfile.mkstemp(suffix='.kmb')
    os.close(fd)
    emit_kmb(scheduled_ir, path)
    
    res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=42)
    print(f"Replay: {'PASS' if res.passed else 'FAIL'}")
    if not res.passed:
        print(f"Reason: {res.reason}")
        print(f"First bad: address={res.first_bad_address}, bit={res.first_bad_bit}")
    
    os.unlink(path)
    return res.passed


def main():
    parser = argparse.ArgumentParser(description='Agent B: Factorization-Based Pebbling Scheduler')
    parser.add_argument('command', choices=['test', 'compile_slot', 'compile_all'], 
                       help='Command to run')
    parser.add_argument('--slot', type=int, default=0, help='Slot to compile')
    parser.add_argument('--lns-hours', type=float, default=0.1, help='LNS budget hours')
    args = parser.parse_args()
    
    if args.command == 'test':
        print("=== Testing Factorization Scheduler ===")
        success = test_factorization_scheduler()
        print(f"Result: {'SUCCESS' if success else 'FAILED'}")
    
    elif args.command == 'compile_slot':
        # Compile a specific slot from LNS artifacts
        pass
    
    elif args.command == 'compile_all':
        # Compile all 15 slots
        pass


if __name__ == '__main__':
    main()