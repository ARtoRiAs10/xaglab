"""Thin Python wrapper over the C++ GF(2) engine (xaglab._gf2_core).

Provides:
  GF2Elim      - incremental bit-packed GF(2) row-echelon eliminator with
                 checkpoint/rollback (copy/load).
  compute_deficit - D = rank([B;P;T]) - rank([B;P]), care-mask aware.
  solve_outputs  - solve [A|P] x = t for many targets at once.

All vectors are lists of column indices (logical columns 0..ncols-1), packed
bit-wise into uint64 words by the C++ core.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from xaglab._gf2_core import (  # noqa: F401
    GF2Elim as _GF2Elim,
    DeficitResult as _DeficitResult,
    compute_deficit as _compute_deficit,
    solve_outputs as _solve_outputs,
)


@dataclass
class Deficit:
    D: int
    rank_BP: int
    rank_BPT: int


class GF2Elim:
    """Incremental GF(2) eliminator over ncols logical columns.

    Rows are inserted as sorted lists of column indices.  An optional care
    mask (list of cared columns) restricts every row to those columns, which
    gives the care-mask-aware rank used by the deficit computation.
    """

    def __init__(self, ncols: int):
        self.ncols = int(ncols)
        self._impl = _GF2Elim(self.ncols)

    @property
    def rank(self) -> int:
        return self._impl.rank()

    def insert(self, cols: Sequence[int], mask: Sequence[int] | None = None) -> bool:
        """Insert one row; return True iff it increased the rank."""
        m = list(mask) if mask is not None else []
        return self._impl.insert(list(cols), m)

    def dependent(self, row: Sequence[int], mask: Sequence[int] | None = None) -> bool:
        # "dependent" = the row adds no rank; insert() is bound to insert_cols
        # (column-index form), so reuse it and negate.
        m = list(mask) if mask is not None else []
        return not self._impl.insert(list(row), m)

    def copy(self) -> "GF2Elim":
        other = GF2Elim.__new__(GF2Elim)
        other.ncols = self.ncols
        other._impl = self._impl.copy()
        return other

    def load(self, other: "GF2Elim") -> None:
        self._impl.load(other._impl)

    def checkpoint(self):
        return self._impl.checkpoint()

    def rollback(self, cp) -> None:
        self._impl.rollback(cp)

    def solve_basis(self, y: Sequence[int]) -> list[int]:
        return list(self._impl.solve_basis(list(y)))

    def nullspace(self) -> list[list[int]]:
        out = []
        for row in self._impl.nullspace():
            cols = []
            nwords = self._impl.nwords
            for w in range(nwords):
                bits = row[w]
                b = 0
                while bits:
                    if bits & 1:
                        cols.append(w * 64 + b)
                    bits >>= 1
                    b += 1
            out.append(cols)
        return out


def compute_deficit(ncols: int,
                    B_rows: Sequence[Sequence[int]],
                    P_rows: Sequence[Sequence[int]],
                    T_rows: Sequence[Sequence[int]],
                    care_cols: Sequence[int] | None = None) -> Deficit:
    """Exact deficit D = rank([B;P;T]) - rank([B;P]).

    With care_cols given, every row is restricted to those columns (the
    care-mask-aware variant used per output bit).
    """
    r = _compute_deficit(int(ncols),
                         [list(r) for r in B_rows],
                         [list(r) for r in P_rows],
                         [list(r) for r in T_rows],
                         list(care_cols or []))
    return Deficit(D=int(r.D), rank_BP=int(r.rank_BP), rank_BPT=int(r.rank_BPT))




def deficit_after_deletion(ncols: int,
                           B_rows: Sequence[Sequence[int]],
                           P_rows: Sequence[Sequence[int]],
                           T_rows: Sequence[Sequence[int]],
                           care_cols: Sequence[int] | None,
                           del_idx: int) -> Deficit:
    """D after deleting P_rows[del_idx], computed with checkpoint/rollback.

    Builds [B;P] once, checkpoints, then for the deletion rolls back P,
    re-inserts P minus the deleted row, inserts T, and computes
    D = rank([B; P without del; T]) - rank([B; P without del]).  Much faster
    than full re-elimination when many deletions are evaluated.
    """
    care = list(care_cols or [])
    e = GF2Elim(int(ncols))
    for r in B_rows:
        e.insert(list(r), care)
    cpB = e.checkpoint()
    for j, r in enumerate(P_rows):
        if j == del_idx:
            continue
        e.insert(list(r), care)
    cpP = e.checkpoint()
    # rank [B;P\{del}]
    e.rollback(cpP)
    rBP = e.rank
    # rank [B;P\{del};T]
    for j, r in enumerate(P_rows):
        if j == del_idx:
            continue
        e.insert(list(r), care)
    for r in T_rows:
        e.insert(list(r), care)
    rBPT = e.rank
    e.rollback(cpB)
    return Deficit(D=int(rBPT - rBP), rank_BP=int(rBP), rank_BPT=int(rBPT))

def solve_outputs(ncols: int,
                  A_cols: Sequence[Sequence[int]],
                  P_cols: Sequence[Sequence[int]],
                  targets: Sequence[Sequence[int]],
                  care_cols: Sequence[int] | None = None) -> list[tuple[list[int], bool]]:
    """Solve [A|P] x = t for each target, restricted to cared columns.

    Returns a list of (coefficient column indices, solvable) per target.
    Coefficients are over the original columns.
    """
    raw = _solve_outputs(int(ncols),
                         [list(r) for r in A_cols],
                         [list(r) for r in P_cols],
                         [list(r) for r in targets],
                         list(care_cols or []))
    return [(list(c), bool(s)) for c, s in raw]
