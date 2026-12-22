"""Table utilities for arbitrary (R, B, C): regenerate A, m_sel, Wmax, word layout.

A = 76 + R*B  (public: R=9, B=127, C=45 -> A=1219)
m_sel = ceil(log2(A))
Wmax = 128 - m_sel - J*brot  (J=5, brot=7 -> 35 word qubits)

Provides the loader-level word layout and the don't-care / free-entry
analysis used by co-design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

J = 5
BROT = 7
WORD_QUBITS = J * BROT  # 35
MAX_WIDTH = 128


@dataclass(frozen=True)
class LoaderLayout:
    R: int
    B: int
    C: int
    A: int
    m_sel: int
    Wmax: int
    n_angles: int  # number of angles loaded by the family
    batches: int  # number of circuits (ceil(n_angles / J))

    @property
    def public_qubits(self) -> int:
        return self.m_sel + self.WORD_QUBITS


def layout_for(R: int, B: int, C: int, n_angles: int | None = None) -> LoaderLayout:
    """Build the loader layout for (R, B, C)."""
    A = 76 + R * B
    m_sel = (A - 1).bit_length()  # ceil(log2(A))
    Wmax = MAX_WIDTH - m_sel - WORD_QUBITS
    if n_angles is None:
        n_angles = A
    batches = math.ceil(n_angles / J) if n_angles else 0
    return LoaderLayout(
        R=R, B=B, C=C, A=A, m_sel=m_sel, Wmax=Wmax, n_angles=n_angles, batches=batches
    )


def public_layout() -> LoaderLayout:
    """The public dfthcsos layout: R=9, B=127, C=45 -> A=1219, m_sel=11, Wmax=82."""
    return layout_for(9, 127, 45)


def delta_from_batch(batch: np.ndarray) -> np.ndarray:
    """delta[k] = batch[k] ^ batch[k-1], delta[0] = batch[0].

    ``batch`` has shape (n_circuits, A, J): circuit k loads J words for each
    of A addresses.  Returns same shape.
    """
    batch = np.asarray(batch, dtype=np.int64)
    out = np.zeros_like(batch)
    out[0] = batch[0]
    if batch.shape[0] > 1:
        out[1:] = batch[1:] ^ batch[:-1]
    return out
