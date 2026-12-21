"""Unit tests for the GF(2) engine (xaglab.gf2 wrapper + C++ core)."""

import random

import pytest
import numpy as np

from xaglab.gf2 import GF2Elim, compute_deficit, solve_outputs


# ---------------------------------------------------------------------------
# Slow pure-Python reference (dense bitmasks as Python ints)
# ---------------------------------------------------------------------------

def ref_rank(rows, ncols):
    """Gaussian elimination rank over GF(2). rows: list of sets of columns."""
    basis = {}  # pivot col -> row mask (int)
    for r in rows:
        mask = 0
        for c in r:
            mask |= (1 << c)
        while mask:
            c = mask.bit_length() - 1  # highest set bit
            if c in basis:
                mask ^= basis[c]
            else:
                basis[c] = mask
                break
    return len(basis)


def ref_deficit(ncols, B_rows, P_rows, T_rows, care_cols=None):
    care = set(care_cols) if care_cols is not None else None

    def restrict(r):
        if care is None:
            return r
        return [c for c in r if c in care]

    rank_BP = ref_rank([restrict(r) for r in B_rows] + [restrict(r) for r in P_rows], ncols)
    rank_BPT = ref_rank([restrict(r) for r in B_rows]
                        + [restrict(r) for r in P_rows]
                        + [restrict(r) for r in T_rows], ncols)
    return rank_BPT - rank_BP, rank_BP, rank_BPT


def ref_solve(ncols, A_cols, P_cols, targets, care_cols=None):
    """Solve [A|P] x = t over GF(2), restricted to cared columns.
    Returns (set of columns used, solvable) using a basis of original columns."""
    care = set(care_cols) if care_cols is not None else None

    def restrict(r):
        if care is None:
            return list(r)
        return [c for c in r if c in care]

    # Build a basis of original columns with expression tracking.
    # Each basis row: (pivot_col, mask_over_original_columns)
    basis = {}  # pivot -> int mask over original columns (ncols bits)
    for cols in list(A_cols) + list(P_cols):
        r = restrict(cols)
        mask = 0
        for c in r:
            mask |= (1 << c)
        # reduce
        while mask:
            c = mask.bit_length() - 1
            if c in basis:
                mask ^= basis[c]
            else:
                basis[c] = mask
                break
    # To get expressions over original columns we need to track. Simpler:
    # solve each target by reduction using basis where each basis row is a
    # known XOR of original columns. We stored only the reduced mask, which
    # IS a XOR of original columns. So used_expr = XOR of basis rows used.
    out = []
    for t in targets:
        t = restrict(t)
        mask = 0
        for c in t:
            mask |= (1 << c)
        used = 0
        ok = True
        # reduce from high pivots
        for c in sorted(basis.keys(), reverse=True):
            if (mask >> c) & 1:
                mask ^= basis[c]
                used ^= basis[c]
        if mask != 0:
            out.append(([], False))
            continue
        cols = [c for c in range(ncols) if (used >> c) & 1]
        out.append((cols, True))
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_rank_small():
    e = GF2Elim(8)
    assert e.insert([0, 1]) is True
    assert e.insert([1, 2]) is True
    assert e.insert([0, 2]) is False  # dependent
    assert e.rank == 2
    assert e.dependent([0, 2]) is True
    assert e.dependent([3]) is False  # independent


def test_nullspace():
    e = GF2Elim(4)
    e.insert([0, 1])
    e.insert([2, 3])
    ns = e.nullspace()
    # rank 2 over 4 cols -> nullity 2
    assert len(ns) == 2
    # each nullspace vector should be orthogonal to rows
    for v in ns:
        for r in ([0, 1], [2, 3]):
            parity = sum(1 for c in r if c in v) % 2
            assert parity == 0


def test_deficit_matches_reference():
    rng = random.Random(0)
    for trial in range(2000):
        ncols = rng.randint(4, 40)
        nB = rng.randint(0, 8)
        nP = rng.randint(0, 8)
        nT = rng.randint(0, 6)
        B = [sorted(rng.sample(range(ncols), rng.randint(1, min(5, ncols)))) for _ in range(nB)]
        P = [sorted(rng.sample(range(ncols), rng.randint(1, min(5, ncols)))) for _ in range(nP)]
        T = [sorted(rng.sample(range(ncols), rng.randint(1, min(5, ncols)))) for _ in range(nT)]
        care = sorted(rng.sample(range(ncols), rng.randint(1, ncols)))
        got = compute_deficit(ncols, B, P, T, care)
        exp_D, exp_BP, exp_BPT = ref_deficit(ncols, B, P, T, care)
        assert got.D == exp_D, (trial, ncols, got, (exp_D, exp_BP, exp_BPT))
        assert got.rank_BP == exp_BP
        assert got.rank_BPT == exp_BPT


def test_deficit_no_care():
    ncols = 20
    B = [[0, 1], [2, 3]]
    P = [[1, 2]]
    T = [[0, 1, 2, 3]]
    r = compute_deficit(ncols, B, P, T, [])
    # rank([B;P]) = rank({[0,1],[2,3],[1,2]}) = 3 ; T=[0,1,2,3]=[0,1]^[2,3] in span
    assert r.D == 0
    assert r.rank_BP == 3
    assert r.rank_BPT == 3


def test_solve_outputs_matches_reference():
    rng = random.Random(1)
    for trial in range(1000):
        ncols = rng.randint(4, 30)
        nA = rng.randint(0, 6)
        nP = rng.randint(0, 6)
        nT = rng.randint(1, 5)
        A = [sorted(rng.sample(range(ncols), rng.randint(1, 4))) for _ in range(nA)]
        P = [sorted(rng.sample(range(ncols), rng.randint(1, 4))) for _ in range(nP)]
        targets = [sorted(rng.sample(range(ncols), rng.randint(1, 4))) for _ in range(nT)]
        care = sorted(rng.sample(range(ncols), rng.randint(1, ncols)))
        got = solve_outputs(ncols, A, P, targets, care)
        exp = ref_solve(ncols, A, P, targets, care)
        for (gc, gs), (ec, es) in zip(got, exp):
            assert gs == es, (trial, ncols, gs, es)
            if gs:
                assert set(gc) == set(ec), (trial, gc, ec)


def test_checkpoint_rollback():
    e = GF2Elim(16)
    snap = e.copy()
    assert e.insert([0, 1]) is True
    assert e.insert([2, 3]) is True
    assert e.rank == 2
    e.load(snap)
    assert e.rank == 0
    assert e.dependent([0, 1]) is False


def test_insert_returns_independence():
    e = GF2Elim(10)
    results = [e.insert([i]) for i in range(10)]
    assert all(results)
    assert e.rank == 10
    # now all dependent
    for i in range(10):
        assert e.insert([i]) is False
    assert e.rank == 10


def test_large_deficit_speed():
    ncols = 1219
    nP = 500
    rng = random.Random(3)
    B = [[i] for i in range(10)]  # baseline address bits
    P = [sorted(rng.sample(range(ncols), rng.randint(2, 4))) for _ in range(nP)]
    T = [sorted(rng.sample(range(ncols), rng.randint(2, 4))) for _ in range(35)]
    import time
    t0 = time.perf_counter()
    for _ in range(20):
        compute_deficit(ncols, B, P, T, [])
    dt = (time.perf_counter() - t0) / 20
    print(f"\ndeficit(1219x500) ms/call: {dt*1000:.3f}")
    assert dt < 1.0  # should be well under a second


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
