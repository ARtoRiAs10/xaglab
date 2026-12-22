"""Small, exact GF(2) solver that returns coefficients over basis rows.

The C++ ``solve_outputs`` helper in this repository returns masks in address
coordinates (matching its unit-test reference) rather than row coefficients;
this module provides the row-coefficient solver needed to rewrite affine
forms over an XAG node basis.
"""

from __future__ import annotations


def _row_int(cols) -> int:
    v = 0
    for c in cols:
        v |= 1 << int(c)
    return v


def solve_row_coefficients(
    B_rows: list,
    P_rows: list,
    T_rows: list,
    care_cols: list[int] | None = None,
):
    """Solve each target as XOR of B rows (first) and P rows.

    Returns a list of ``(coeff_indices, solvable)`` where coeff index < len(B)
    refers to B_rows and index >= len(B) refers to P_rows[index-len(B)].
    """
    care_mask = None
    if care_cols:
        care_mask = 0
        for c in care_cols:
            care_mask |= 1 << int(c)

    def prep(cols):
        v = _row_int(cols)
        if care_mask is not None:
            v &= care_mask
        return v

    basis: dict[int, tuple[int, int]] = {}
    nB = len(B_rows)

    def insert(vec: int, combo: int):
        while vec:
            p = vec.bit_length() - 1
            if p in basis:
                bv, bc = basis[p]
                vec ^= bv
                combo ^= bc
            else:
                basis[p] = (vec, combo)
                return True
        return False

    for i, row in enumerate(B_rows):
        insert(prep(row), 1 << i)
    for j, row in enumerate(P_rows):
        insert(prep(row), 1 << (nB + j))

    results = []
    for t in T_rows:
        vec = prep(t)
        combo = 0
        ok = True
        while vec:
            p = vec.bit_length() - 1
            if p not in basis:
                ok = False
                break
            bv, bc = basis[p]
            vec ^= bv
            combo ^= bc
        if not ok:
            results.append(([], False))
            continue
        coeffs = []
        c = combo
        idx = 0
        while c:
            if c & 1:
                coeffs.append(idx)
            c >>= 1
            idx += 1
        results.append((coeffs, True))
    return results


def split_coefficients(coeffs: list[int], nB: int, nP: int):
    """Split row coefficients into (B_indices, P_indices), ignoring invalid."""
    b_idx = [c for c in coeffs if 0 <= c < nB]
    p_idx = [c - nB for c in coeffs if nB <= c < nB + nP]
    return b_idx, p_idx
