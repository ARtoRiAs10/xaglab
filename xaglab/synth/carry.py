"""Carry-reuse / temporary-AND analyzer (#6).

Scans pairs of XAG nodes for shared affine sub-expressions and detects
half/full-adder-like carry chains (a node feeding the next node whose other
operand differs by one selection literal).  Candidates include a cost delta
estimate and are disabled by default; nothing is rewritten automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from xaglab.xag import XAGIR


def _supports(form):
    addr = {i for i in range(form.addr_mask.bit_length()) if (form.addr_mask >> i) & 1}
    nodes = {i for i in range(form.node_mask.bit_length()) if (form.node_mask >> i) & 1}
    return addr, nodes


@dataclass
class CarryReport:
    n_nodes: int = 0
    shared_subexpression_candidates: list[dict] = field(default_factory=list)
    carry_chain_candidates: list[dict] = field(default_factory=list)
    estimated_ccx_saved: int = 0

    def to_dict(self) -> dict:
        return {
            "n_nodes": self.n_nodes,
            "shared_subexpression_candidates": self.shared_subexpression_candidates,
            "carry_chain_candidates": self.carry_chain_candidates,
            "estimated_ccx_saved": self.estimated_ccx_saved,
            "enabled_by_default": False,
            "note": "candidates require replay validation before applying",
        }


def _common_affine_masks(a: XAGIR, i: int, j: int):
    from xaglab.xag import AffineForm

    ni, nj = a.nodes[i], a.nodes[j]
    forms_i = [ni.A, ni.B]
    forms_j = [nj.A, nj.B]
    best = None
    for fi in forms_i:
        for fj in forms_j:
            common_addr = fi.addr_mask & fj.addr_mask
            common_nodes = fi.node_mask & fj.node_mask
            common = AffineForm(0, common_addr, common_nodes)
            if not common.is_constant():
                score = bin(common_addr).count("1") + bin(common_nodes).count("1")
                if best is None or score > best[0]:
                    best = (score, common, fi, fj)
    return best


def analyze_carry(ir: XAGIR, max_pairs: int = 5000) -> CarryReport:
    nodes = ir.nodes
    n = len(nodes)
    rep = CarryReport(n_nodes=n)

    # 1. shared affine subexpression candidates (potential CSE/carry reuse)
    seen = set()
    for i in range(n):
        for j in range(i + 1, min(n, i + 1 + max_pairs)):
            best = _common_affine_masks(ir, i, j)
            if best is None:
                continue
            score, common, fi, fj = best
            if score < 2:
                continue
            key = (common.addr_mask, common.node_mask)
            if key in seen:
                continue
            seen.add(key)
            if len(rep.shared_subexpression_candidates) >= 200:
                break
            rep.shared_subexpression_candidates.append(
                {
                    "kind": "shared_subexpression",
                    "nodes": [i, j],
                    "common_addr_mask": common.addr_mask,
                    "common_node_mask": common.node_mask,
                    "common_degree": score,
                    "estimated_ccx_saved": 1,
                }
            )

    # 2. carry-chain detection: node j uses node i with one-literal delta
    for j in range(n):
        node = nodes[j]
        deps = set()
        for form in (node.A, node.B):
            deps |= _supports(form)[1]
        for i in deps:
            if i >= j:
                continue
            ni = nodes[i]
            other = node.B if (node.A.node_mask >> i) & 1 else node.A
            # if other and one operand of node i differ by exactly one addr bit
            for f in (ni.A, ni.B):
                diff_addr = other.addr_mask ^ f.addr_mask
                same_nodes = other.node_mask == f.node_mask
                if same_nodes and bin(diff_addr).count("1") == 1:
                    rep.carry_chain_candidates.append(
                        {
                            "kind": "carry_chain",
                            "producer": i,
                            "consumer": j,
                            "toggled_addr_bit": diff_addr,
                            "estimated_ccx_saved": 1,
                            "template": "reuse producer with sign-flipped literal",
                        }
                    )
                    break

    rep.estimated_ccx_saved = sum(
        c["estimated_ccx_saved"]
        for c in rep.shared_subexpression_candidates
        + rep.carry_chain_candidates
    )
    return rep
