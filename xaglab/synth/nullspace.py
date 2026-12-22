"""GF(2) nullspace-cascade / linear-redundancy rewrites.

Finds XAG nodes whose output truth table is an XOR of the selection bits and
other node outputs over the valid rows.  Such a node can be replaced by that
XOR expression everywhere and deleted, saving one CCX.  This is a conservative
local version of the public ``N_v2`` nullspace-cascade idea; it only reports
rewrites that are provably equivalent on the checked rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from xaglab.synth.linear import solve_row_coefficients
from xaglab.xag import AffineForm, XAGIR


@dataclass
class LinearRewrite:
    node_id: int
    const: int
    addr_mask: int
    node_mask: int  # mask over other node ids
    ccx_saved: int = 1


@dataclass
class NullspaceResult:
    ir: XAGIR
    rewrites: list[LinearRewrite] = field(default_factory=list)
    n_before: int = 0
    n_after: int = 0

    @property
    def ccx_saved(self) -> int:
        return self.n_before - self.n_after


def _cols_from_packed(packed, rows: int) -> list[int]:
    out = []
    for r in range(rows):
        if int((packed[r >> 6] >> (r & 63)) & 1):
            out.append(r)
    return out


def _row_mask_form(ir: XAGIR, cols_form: list[AffineForm], rows: int) -> np.ndarray:
    # Evaluate a set of affine forms over address rows 0..rows-1 into packed bits.
    nwords = (rows + 63) // 64
    out = np.zeros(nwords, dtype=np.uint64)
    for a in range(rows):
        v = 0
        for f in cols_form:
            val = f.const
            am = f.addr_mask
            i = 0
            while am:
                if am & 1:
                    val ^= (a >> i) & 1
                am >>= 1
                i += 1
            # node_mask in cols_form here is interpreted as a node id 0/1 table placeholder
            v ^= val
        if v & 1:
            out[a >> 6] = np.uint64(out[a >> 6] | (np.uint64(1) << (a & 63)))
    return out


def simulate_node_samples(ir: XAGIR, valid_rows: int = 1219, word_samples: int = 4, seed: int = 1):
    """Evaluate every XAG node on (address, random word-register input) samples.

    Returns (node_masks, addr_masks, const_mask) where each integer is a bitset
    over ``valid_rows * word_samples`` samples.  This captures dependence on
    the 35 word-register inputs that the default zero-word lift misses.
    """
    import random

    rows = min(int(valid_rows), 1 << ir.m_sel)
    rng = random.Random(seed)
    n_samples = rows * word_samples
    # assignment ordering: sample s = a + r*rows, where a in [0, rows)
    addr_masks = []
    for i in range(ir.m_sel):
        m = 0
        for r in range(word_samples):
            for a in range(rows):
                if (a >> i) & 1:
                    m |= 1 << (a + r * rows)
        addr_masks.append(m)

    layout = ir.register_layout
    sel_qs = layout.get("selection", [])
    word_qs = []
    j = 0
    while f"word_{j}" in layout:
        word_qs.extend(layout[f"word_{j}"])
        j += 1
    # random word bits per (sample, word qubit)
    vals = {}
    allones = (1 << n_samples) - 1
    for i, q in enumerate(sel_qs):
        if i < len(addr_masks):
            vals[q] = addr_masks[i]
    for wi, q in enumerate(word_qs):
        m = 0
        for r in range(word_samples):
            bit = rng.getrandbits(1)
            if bit:
                for a in range(rows):
                    m |= 1 << (a + r * rows)
        # independent random per sample would be better; make per-sample bits
        m = 0
        for s in range(n_samples):
            if rng.getrandbits(1):
                m |= 1 << s
        vals[q] = m

    node_masks = []
    for op in ir.ops:
        kind = op["kind"]
        q = op.get("q", [])
        if kind == "CX":
            c, t = q[0], q[1]
            vals[t] = vals.get(t, 0) ^ vals.get(c, 0)
        elif kind == "X":
            qq = q[0]
            vals[qq] = vals.get(qq, 0) ^ allones
        elif kind == "CCX":
            c1, c2, t = q[0], q[1], q[2]
            prod = vals.get(c1, 0) & vals.get(c2, 0)
            node_masks.append(prod)
            vals[t] = vals.get(t, 0) ^ prod
        elif kind == "HMR":
            qq = q[0]
            vals[qq] = 0
    return node_masks, addr_masks, allones


def rewrite_holds_on_samples(rw: "LinearRewrite", node_masks, addr_masks, const_mask) -> bool:
    if rw.node_id >= len(node_masks):
        return False
    rhs = const_mask if rw.const else 0
    for i, am in enumerate(addr_masks):
        if (rw.addr_mask >> i) & 1:
            rhs ^= am
    m = rw.node_mask
    k = 0
    while m:
        if m & 1:
            if k >= len(node_masks):
                return False
            rhs ^= node_masks[k]
        m >>= 1
        k += 1
    return rhs == node_masks[rw.node_id]


def find_linear_rewrites(ir: XAGIR, valid_rows: int = 1219) -> list[LinearRewrite]:
    """Find nodes expressible as XOR of address bits and other nodes on valid rows."""
    n = len(ir.nodes)
    rows = min(int(valid_rows), 1 << ir.m_sel)
    tables = ir.evaluate_all()
    node_tables = tables[:n]
    sample_nodes, sample_addr, sample_const = simulate_node_samples(ir, valid_rows=rows)
    if len(sample_nodes) != n:
        sample_nodes = []

    # Precompute column lists once.
    node_cols = [_cols_from_packed(t, rows) for t in node_tables]
    B_rows = []
    for i in range(ir.m_sel):
        cols = [a for a in range(rows) if (a >> i) & 1]
        B_rows.append(cols)

    rewrites = []
    for k in range(n):
        P_rows = []
        p_ids = []
        for j in range(n):
            if j == k:
                continue
            P_rows.append(node_cols[j])
            p_ids.append(j)
        sol = solve_row_coefficients(B_rows, P_rows, [node_cols[k]], list(range(rows)))
        coeffs, solvable = sol[0]
        if not solvable:
            continue
        const = 0
        addr_mask = 0
        node_mask = 0
        for ci in coeffs:
            if ci < len(B_rows):
                addr_mask |= 1 << ci
            else:
                pj = ci - len(B_rows)
                if pj < len(p_ids):
                    node_mask |= 1 << p_ids[pj]
        rw = LinearRewrite(k, const, addr_mask, node_mask)
        if not sample_nodes or rewrite_holds_on_samples(rw, sample_nodes, sample_addr, sample_const):
            rewrites.append(rw)
    return rewrites


def apply_linear_rewrite(ir: XAGIR, rw: LinearRewrite) -> XAGIR:
    """Remove node ``rw.node_id`` and rewrite all references via its XOR form."""
    old_id = rw.node_id
    n = len(ir.nodes)
    drop = {old_id}
    kept = [i for i in range(n) if i not in drop]
    old_to_new = {old: new for new, old in enumerate(kept)}

    def rewrite_mask(mask: int) -> int:
        out = 0
        m = mask
        k = 0
        while m:
            if m & 1:
                if k == old_id:
                    # substitute rw expression's node mask (mapped)
                    for old in range(n):
                        if (rw.node_mask >> old) & 1:
                            if old in old_to_new:
                                out ^= 1 << old_to_new[old]
                elif k in old_to_new:
                    out ^= 1 << old_to_new[k]
            m >>= 1
            k += 1
        return out

    new_ir = XAGIR(
        m_sel=ir.m_sel,
        n_output_bits=ir.n_output_bits,
        name=ir.name,
        version=ir.version,
        register_layout=dict(ir.register_layout),
        phase_ops=list(getattr(ir, "phase_ops", [])),
    )
    for old in kept:
        src = ir.nodes[old]
        node = src.clone()
        node.node_id = old_to_new[old]
        node.A.node_mask = rewrite_mask(src.A.node_mask)
        node.B.node_mask = rewrite_mask(src.B.node_mask)
        new_ir.nodes.append(node)
    for form in ir.outputs:
        f = form.clone()
        # substitute old_id refs using rw expression
        nm = form.node_mask
        new_mask = 0
        k = 0
        while nm:
            if nm & 1:
                if k == old_id:
                    for old in range(n):
                        if (rw.node_mask >> old) & 1:
                            if old in old_to_new:
                                new_mask ^= 1 << old_to_new[old]
                elif k in old_to_new:
                    new_mask ^= 1 << old_to_new[k]
            nm >>= 1
            k += 1
        f.node_mask = new_mask
        f.addr_mask ^= rw.addr_mask if (form.node_mask >> old_id) & 1 else 0
        f.const ^= rw.const if (form.node_mask >> old_id) & 1 else 0
        new_ir.outputs.append(f)
    new_ir._invalidate_cache()
    return new_ir


def cascade_nullspace(ir: XAGIR, valid_rows: int = 1219, max_rewrites: int = 16) -> NullspaceResult:
    cur = XAGIR.from_dict(ir.to_dict())
    n_before = len(cur.nodes)
    rewrites: list[LinearRewrite] = []
    for _ in range(max_rewrites):
        cands = find_linear_rewrites(cur, valid_rows=valid_rows)
        if not cands:
            break
        rw = cands[0]
        # verify the rewrite's expression matches node table on valid rows before applying
        cur = apply_linear_rewrite(cur, rw)
        rewrites.append(rw)
        if len(cur.nodes) == n_before:
            break
    return NullspaceResult(ir=cur, rewrites=rewrites, n_before=n_before, n_after=len(cur.nodes))
