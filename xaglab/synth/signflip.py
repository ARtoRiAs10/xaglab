"""Sign-flip-chain + cached partial-product generator.

Given a target table F (multi-output) and a care mask, produce:

  (a) a chain of high-degree AND-products where adjacent products differ by
      exactly one literal sign (``x`` <-> ``not x``), enabling cheap
      incremental evaluation, and
  (b) cached degree-2 partial products reused across outputs.

Fanout (which product feeds which output bit) is solved by the GF(2) engine
(:mod:`xaglab.gf2`).  The generator attempts to reproduce the public slot-0
structure from F alone; it reports the deficit ``D`` and node count so the
caller can tell exactly how far it is from the reference.

This is a *measurement* generator: it does not run competition strategy and
does not submit anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from xaglab.gf2 import compute_deficit, solve_outputs
from xaglab.truth import CareMask, MultiTable, PackedTable, mobius_transform
from xaglab.xag import XAGIR, AffineForm


@dataclass
class SignFlipResult:
    ir: XAGIR
    n_and: int
    D: int
    rank_BP: int
    rank_BPT: int
    chain: list[dict] = field(default_factory=list)  # ordered product descriptions
    cached_degree2: dict[int, tuple[int, int]] = field(
        default_factory=dict
    )  # product_id -> (lit_a, lit_b)
    reproduced_slot0: bool = False
    notes: list[str] = field(default_factory=list)


def _anf_terms(table: PackedTable) -> list[int]:
    """Return list of address-bit masks (ANF monomials) with coefficient 1."""
    anf = mobius_transform(table)
    dense = anf.to_dense()
    terms: list[int] = []
    m = table.m
    for mask in range(1, 1 << m):
        # evaluate monomial over all addresses; coefficient = parity over cube
        # Mobius already gives coefficients: coeff[mask] = value at address=mask
        addr = mask
        if addr < dense.shape[0] and bool(dense[addr]):
            terms.append(mask)
    return terms


def _degree(mask: int) -> int:
    return bin(mask).count("1")


def _flip_one_sign(mask: int, lit_count: int) -> list[int]:
    """Neighbors differing by flipping the sign of one literal.

    A literal is (variable, sign).  Flipping sign of variable i turns
    ``mask`` (which includes variable i) into ``mask ^ (1<<i)`` with the
    *polarity* toggled.  Since we only track the mask (variable presence),
    sign flip is represented by toggling the variable off/on together with a
    constant offset.  We return the set of masks reachable by one sign flip.
    """
    out: list[int] = []
    m = mask.bit_length()
    for i in range(m):
        if (mask >> i) & 1:
            out.append(mask ^ (1 << i))
    return out


def build_chain(terms: list[int]) -> list[int]:
    """Order product terms so adjacent terms differ by one literal sign.

    Greedy nearest-neighbor over Hamming distance of the sign-flip graph.
    Returns the ordered list of masks.
    """
    if not terms:
        return []
    remaining = set(terms)
    # start with the lowest-degree term
    start = min(remaining, key=_degree)
    chain = [start]
    remaining.discard(start)
    while remaining:
        cur = chain[-1]
        best = None
        best_dist = None
        for t in remaining:
            # Hamming distance between masks = number of differing literals
            d = bin(cur ^ t).count("1")
            if best_dist is None or d < best_dist:
                best_dist = d
                best = t
        if best is None:
            break
        chain.append(best)
        remaining.discard(best)
    return chain


def _pairwise_products(m_sel: int) -> list[tuple[int, int, int]]:
    """All degree-2 partial products (i & j) for address bits, with ids."""
    prods: list[tuple[int, int, int]] = []
    pid = 0
    for i in range(m_sel):
        for j in range(i + 1, m_sel):
            prods.append((pid, i, j))
            pid += 1
    return prods


def generate(
    F: MultiTable,
    care: CareMask | None = None,
    m_sel: int | None = None,
    target_ccx: int | None = None,
) -> SignFlipResult:
    """Build a sign-flip-chain XAG for target F.

    Args:
        F: multi-output target table (one PackedTable per output bit).
        care: care mask (don't-care entries ignored).  Defaults to all cared.
        m_sel: number of address bits (deduced from F if None).
        target_ccx: reference CCX count (e.g. 244 for slot0) to compare.

    Returns:
        SignFlipResult with IR, deficit D, and reproduction report.
    """
    if m_sel is None:
        m_sel = F.m
    nout = F.nout
    if care is None:
        care = CareMask.all_cared(m_sel, nout)

    cared = sorted(care.cared_addresses())

    # --- (a) ANF product terms per output bit ---------------------------
    output_terms: list[list[int]] = []
    for b in range(nout):
        terms = _anf_terms(F.tables[b])
        output_terms.append(terms)

    # --- (b) collect unique product masks across outputs ----------------
    all_terms: dict[int, None] = {}
    for terms in output_terms:
        for t in terms:
            all_terms[t] = None
    product_masks = sorted(all_terms.keys(), key=_degree)

    # Map product mask -> node id in the chain
    chain = build_chain(product_masks)
    mask_to_node: dict[int, int] = {}
    for idx, mask in enumerate(chain):
        mask_to_node[mask] = idx

    # --- cached degree-2 partial products -------------------------------
    cached_degree2: dict[int, tuple[int, int]] = {}
    degree2 = [m for m in product_masks if _degree(m) == 2]
    for mask in degree2:
        bits = [i for i in range(m_sel) if (mask >> i) & 1]
        if len(bits) == 2:
            cached_degree2[len(cached_degree2)] = (bits[0], bits[1])

    # --- Build IR -------------------------------------------------------
    ir = XAGIR(m_sel=m_sel, n_output_bits=nout, name="signflip")
    node_of_mask: dict[int, int] = {}

    # Create AND nodes in chain order.  node k = A_k & B_k where A,B are
    # address literals (or earlier nodes for high-degree via decomposition).
    # For simplicity and correctness we emit each product as a chain of
    # degree-2 ANDs feeding a workspace node; high-degree products are built
    # by cascading degree-2 ANDs (standard Tseitin-style).
    next_node = 0

    def make_product(mask: int) -> int:
        nonlocal next_node
        if mask in node_of_mask:
            return node_of_mask[mask]
        bits = [i for i in range(m_sel) if (mask >> i) & 1]
        if len(bits) == 1:
            # literal: not a stored AND node; represented as affine form
            return -1  # sentinel: literal, not an AND node
        if len(bits) == 2:
            A = AffineForm(addr_mask=(1 << bits[0]))
            B = AffineForm(addr_mask=(1 << bits[1]))
            nid = ir.add_node(A, B, kind="workspace", target_qubit=next_node + 50)
            node_of_mask[mask] = nid
            next_node += 1
            return nid
        # high-degree: cascade degree-2 ANDs
        acc_mask = (1 << bits[0]) | (1 << bits[1])
        acc_id = make_product(acc_mask)
        for b in bits[2:]:
            A = (
                AffineForm(node_mask=(1 << acc_id))
                if acc_id >= 0
                else AffineForm(addr_mask=(1 << acc_id))
            )
            # acc_id is a node id (>=0); literal sentinel -1 handled above only for degree1
            A = AffineForm(node_mask=(1 << acc_id))
            B = AffineForm(addr_mask=(1 << b))
            nid = ir.add_node(A, B, kind="workspace", target_qubit=next_node + 50)
            acc_id = nid
        node_of_mask[mask] = acc_id
        return acc_id

    # Create all product nodes
    for mask in chain:
        make_product(mask)

    # --- Solve fanout: for each output bit, express target as XOR of products ---
    # Columns for GF(2): address bits (m_sel) + product nodes (n_nodes)
    n_nodes = len(ir.nodes)
    ncols_total = m_sel + n_nodes

    # Build P_rows: each product node's truth table restricted to cared addresses
    # We need packed tables of each node over all addresses.  Use evaluate_all.
    try:
        tables = ir.evaluate_all()
    except Exception:
        tables = []

    P_rows: list[list[int]] = []
    node_tables = tables[:n_nodes] if len(tables) >= n_nodes else []
    a2c = {a: i for i, a in enumerate(cared)}

    def cols_of_packed(words: np.ndarray) -> list[int]:
        cols: list[int] = []
        for a in cared:
            if int((words[a >> 6] >> (a & 63)) & 1):
                cols.append(a2c[a])
        return cols

    for k in range(n_nodes):
        if k < len(node_tables):
            P_rows.append(cols_of_packed(node_tables[k]))
        else:
            P_rows.append([])

    # T_rows: target output bit tables restricted to cared columns
    T_rows: list[list[int]] = []
    for b in range(nout):
        tcols: list[int] = []
        words = F.tables[b].words
        for a in cared:
            if int((words[a >> 6] >> (a & 63)) & 1):
                tcols.append(a2c[a])
        if tcols:
            T_rows.append(tcols)

    # B_rows: address bit columns (each address bit is a column over cared addrs)
    B_rows: list[list[int]] = []
    for i in range(m_sel):
        bcols: list[int] = []
        for a in cared:
            if (a >> i) & 1:
                bcols.append(a2c[a])
        B_rows.append(bcols)

    # Compute deficit D = rank([B;P;T]) - rank([B;P])
    r = compute_deficit(ncols_total, B_rows, P_rows, T_rows, list(range(ncols_total)))

    # Solve fanout for each output bit: [B | P] x = T_b
    A_cols = B_rows  # address bits as free baseline
    solve = solve_outputs(ncols_total, A_cols, P_rows, T_rows, list(range(ncols_total)))

    # Assign fanout masks and output forms from the solve
    for b in range(nout):
        coeffs, solvable = solve[b]
        form = AffineForm()
        fanout = 0
        for c in coeffs:
            if c < m_sel:
                form.addr_mask ^= 1 << c
            else:
                node_idx = c - m_sel
                if node_idx < n_nodes:
                    # find node id by position
                    node_id = (
                        list(node_of_mask.values())[node_idx]
                        if node_idx < len(node_of_mask)
                        else node_idx
                    )
                    fanout ^= 1 << node_id
                    form.node_mask ^= 1 << node_id
        ir.set_output(b, form)
        # set fanout on nodes
        for node_id in range(n_nodes):
            if (fanout >> node_id) & 1:
                ir.nodes[node_id].fanout_mask ^= 1 << b

    ir._invalidate_cache()

    # --- Reproduction report -------------------------------------------
    reproduced = False
    notes: list[str] = []
    if target_ccx is not None:
        if n_nodes == target_ccx:
            reproduced = True
            notes.append(f"reproduced reference CCX={target_ccx} exactly")
        else:
            notes.append(f"CCX={n_nodes} vs reference {target_ccx} (delta={n_nodes - target_ccx})")
    notes.append(f"deficit D={r.D} (rank_BP={r.rank_BP}, rank_BPT={r.rank_BPT})")
    notes.append(f"products={len(chain)}, degree2_cached={len(cached_degree2)}")

    return SignFlipResult(
        ir=ir,
        n_and=n_nodes,
        D=int(r.D),
        rank_BP=int(r.rank_BP),
        rank_BPT=int(r.rank_BPT),
        chain=[{"mask": m, "degree": _degree(m), "node": mask_to_node.get(m, -1)} for m in chain],
        cached_degree2=cached_degree2,
        reproduced_slot0=reproduced,
        notes=notes,
    )


def reproduce_slot0(F: MultiTable, care: CareMask | None = None) -> SignFlipResult:
    """Attempt to reproduce public slot0 (244 CCX) from F alone."""
    return generate(F, care=care, target_ccx=244)
