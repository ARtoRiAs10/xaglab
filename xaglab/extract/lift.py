"""Lift a kickmix circuit (.kmb / .kmx) into the XAG IR.

Symbolic simulation: every qubit holds an affine form over address bits and
previously computed AND nodes. Each CCX becomes an ordered AND node. The raw
gate sequence is preserved so the emitter can reproduce the circuit
bit-exactly (same CCX count).
"""

from __future__ import annotations

from xaglab.extract.kmx import full_kmx_text, parse_kmx_text
from xaglab.xag import XAGIR, AffineForm


def lift_ops(ops, layout, m_sel=None, n_output_bits=35):
    if m_sel is None:
        m_sel = len(layout.get("selection", []))

    ir = XAGIR(m_sel=m_sel, n_output_bits=n_output_bits)
    ir.register_layout = dict(layout)
    ir.name = "lifted"

    sel_qs = layout.get("selection", [])
    sel_bit_of = {q: i for i, q in enumerate(sel_qs)}

    all_qubits = set()
    for qs in layout.values():
        all_qubits.update(qs)
    for op in ops:
        if op.kind in ("APPEND", "REGISTER"):
            continue
        all_qubits.update(op.q)

    forms = {q: AffineForm() for q in all_qubits}
    for q, bit in sel_bit_of.items():
        forms[q] = AffineForm(addr_mask=(1 << bit))

    qubit_node = {}
    step = 0

    for op in ops:
        k = op.kind
        if k in ("APPEND", "REGISTER"):
            continue
        if k == "CX":
            c, t = op.q[0], op.q[1]
            forms[t] = forms[t].xor(forms[c])
            ir._record_op({"kind": "CX", "q": [c, t], "b": op.b, "step": step})
        elif k == "X":
            q = op.q[0]
            f = forms[q]
            forms[q] = AffineForm(f.const ^ 1, f.addr_mask, f.node_mask)
            ir._record_op({"kind": "X", "q": [q], "b": op.b, "step": step})
        elif k == "CCX":
            c1, c2, t = op.q[0], op.q[1], op.q[2]
            A = forms[c1]
            B = forms[c2]
            nid = ir.add_node(A, B, kind="workspace", target_qubit=t)
            ir.nodes[nid].creation_index = step
            ft = forms[t]
            forms[t] = AffineForm(ft.const, ft.addr_mask, ft.node_mask ^ (1 << nid))
            qubit_node[t] = nid
            ir._record_op({"kind": "CCX", "q": [c1, c2, t], "b": op.b, "node": nid, "step": step})
        elif k == "CZ":
            ir._record_op({"kind": "CZ", "q": [op.q[0], op.q[1]], "b": op.b, "step": step})
        elif k == "Z":
            ir._record_op({"kind": "Z", "q": [op.q[0]], "b": op.b, "step": step})
        elif k == "HMR":
            q = op.q[0]
            b = op.b
            nid = qubit_node.get(q)
            if nid is not None:
                ir.nodes[nid].hmr_delete_index = step
                del qubit_node[q]
            # HMR measures and resets the qubit to |0>, so its classical
            # symbolic value is the zero affine form afterwards.
            forms[q] = AffineForm()
            ir._record_op({"kind": "HMR", "q": [q], "b": b, "node": nid, "step": step})
        else:
            raise ValueError(f"unknown op kind {k!r}")
        step += 1

    # Output forms: each word bit = current form of its qubit.
    word_qs = []
    for j in range(n_output_bits // 7):
        word_qs.extend(layout.get(f"word_{j}", []))
    for bit in range(n_output_bits):
        q = word_qs[bit]
        ir.set_output(bit, forms.get(q, AffineForm()))

    # Fanout masks.
    for node in ir.nodes:
        mask = 0
        for bit in range(n_output_bits):
            if ir.outputs[bit].node_mask & (1 << node.node_id):
                mask |= 1 << bit
        node.fanout_mask = mask

    ir._invalidate_cache()
    return ir


def lift_kmx_text(text, **kwargs):
    ops, layout = parse_kmx_text(text)
    return lift_ops(ops, layout, **kwargs)


def lift_kmx(path, **kwargs):
    with open(path) as f:
        return lift_kmx_text(f.read(), **kwargs)


def lift_kmb(path, **kwargs):
    import os
    import tempfile

    import kickmix as km

    c = km.Circuit.from_file(path, format="kmb")
    with tempfile.NamedTemporaryFile(suffix=".kmx", delete=False, mode="w") as tf:
        tmp = tf.name
    c.to_file(tmp, format="kmx")
    with open(tmp) as f:
        text = f.read()
    os.unlink(tmp)
    return lift_kmx_text(text, **kwargs)


def lift_circuit(path, **kwargs):
    if path.endswith(".kmb"):
        return lift_kmb(path, **kwargs)
    if path.endswith(".kmx"):
        return lift_kmx(path, **kwargs)
    raise ValueError(f"unknown circuit extension: {path}")


def ir_to_kmx_text(ir):
    lines = []
    for o in list(ir.ops) + list(getattr(ir, "phase_ops", [])):
        kind = o["kind"]
        q = o.get("q", [])
        b = o.get("b")
        if kind == "CX":
            lines.append(f"CX q{q[0]} q{q[1]}")
        elif kind == "X":
            lines.append(f"X q{q[0]}")
        elif kind == "CCX":
            lines.append(f"CCX q{q[0]} q{q[1]} q{q[2]}")
        elif kind == "CZ":
            tail = f" if b{b}" if b is not None else ""
            lines.append(f"CZ q{q[0]} q{q[1]}{tail}")
        elif kind == "Z":
            tail = f" if b{b}" if b is not None else ""
            lines.append(f"Z q{q[0]}{tail}")
        elif kind == "HMR":
            lines.append(f"HMR q{q[0]} b{b}")
        else:
            raise ValueError(f"cannot serialize op kind {kind!r}")
    return full_kmx_text(lines, ir.register_layout)
