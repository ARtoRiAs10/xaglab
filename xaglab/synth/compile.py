"""
AffineForm → gate sequence compiler.

Compiles an AffineForm (XOR of selection bits + node dependencies) into
a target qubit using only CX/X gates. No intermediate workspace allocation.
"""

from __future__ import annotations

from xaglab.xag import AffineForm


def analyze_affine_form(form: AffineForm, m_sel: int, n_nodes: int) -> tuple[list[int], list[int]]:
    """Extract selection bit indices and node indices from AffineForm."""
    sel_bits = []
    node_bits = []
    if form.addr_mask:
        for i in range(m_sel):
            if (form.addr_mask >> i) & 1:
                sel_bits.append(i)
    if form.node_mask:
        for i in range(n_nodes):
            if (form.node_mask >> i) & 1:
                node_bits.append(i)
    return sel_bits, node_bits


def compile_form_into(form: AffineForm, target: int, sel_qubits: list[int], 
                      node_qubit: dict[int, int], m_sel: int, n_nodes: int,
                      ops: list[dict]) -> None:
    """
    Compile AffineForm into target qubit (assumed zeroed).
    
    Emits X/CX gates only. No workspace allocation.
    
    Args:
        form: AffineForm to compile
        target: Target qubit (must be zeroed)
        sel_qubits: List of selection qubit indices (0-10)
        node_qubit: Mapping node_id -> qubit where result lives
        m_sel: Number of selection bits
        n_nodes: Total number of nodes
        ops: List to append operations to
    """
    step = len(ops)
    
    # Constant
    if form.const:
        ops.append({"kind": "X", "q": [target], "b": None, "step": step})
        step += 1
    
    # Selection bits
    for i in range(m_sel):
        if (form.addr_mask >> i) & 1:
            ops.append({"kind": "CX", "q": [sel_qubits[i], target], "b": None, "step": step})
            step += 1
    
    # Node dependencies
    if form.node_mask:
        for node_id in range(n_nodes):
            if (form.node_mask >> node_id) & 1:
                if node_id in node_qubit:
                    src = node_qubit[node_id]
                    if src != target:  # Avoid self-CX
                        ops.append({"kind": "CX", "q": [src, target], "b": None, "step": step})
                        step += 1
                else:
                    raise ValueError(f"Node {node_id} not yet computed!")


def compile_node(node, target_qubit: int, temp_A: int, temp_B: int,
                 sel_qubits: list[int], node_qubit: dict[int, int],
                 m_sel: int, n_nodes: int, ops: list[dict]) -> None:
    """
    Compile a single XAG node: target = A ∧ B.
    
    Assumes temp_A and temp_B are zeroed workspace qubits.
    """
    # Compile A into temp_A
    compile_form_into(node.A, temp_A, sel_qubits, node_qubit, m_sel, n_nodes, ops)
    
    # Compile B into temp_B
    compile_form_into(node.B, temp_B, sel_qubits, node_qubit, m_sel, n_nodes, ops)
    
    # CCX temp_A, temp_B -> target_qubit
    step = len(ops)
    ops.append({"kind": "CCX", "q": [temp_A, temp_B, target_qubit], "b": None, "step": step})


def compile_output_fixups(ir, word_qubits: list[int], node_qubit: dict[int, int],
                          m_sel: int, n_nodes: int, sel_qubits: list[int],
                          ops: list[dict]) -> None:
    """Compile output fixups: move results to word qubits."""
    for bit in range(ir.n_output_bits):
        form = ir.outputs[bit]
        target_q = word_qubits[bit]
        
        if form.const:
            step = len(ops)
            ops.append({"kind": "X", "q": [target_q], "b": None, "step": step})
        
        sel_bits, node_bits = analyze_affine_form(form, m_sel, n_nodes)
        
        if sel_bits and not node_bits:
            for sel in sel_bits:
                step = len(ops)
                ops.append({"kind": "CX", "q": [sel_qubits[sel], target_q], "b": None, "step": step})
        elif node_bits:
            # Find the node that contributes (last in topological order)
            # We need the order - for now, pick the one with highest node_id that's in node_qubit
            relevant = [n for n in node_bits if n in node_qubit]
            if relevant:
                # This is a heuristic - ideally we'd use topological order
                last_node = max(relevant)
                src = node_qubit[last_node]
                if src != target_q:
                    step = len(ops)
                    ops.append({"kind": "CX", "q": [src, target_q], "b": None, "step": step})


__all__ = [
    "analyze_affine_form",
    "compile_form_into",
    "compile_node",
    "compile_output_fixups",
]
