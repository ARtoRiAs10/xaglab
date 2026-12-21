"""Packed truth tables, care masks, ANF/Mobius, Walsh transform, Hamming.

A truth table over ``m`` address bits is stored as ``nwords = ceil(2**m / 64)``
uint64 words, little-endian: bit ``a`` of word ``w`` is the value at address
``a`` (address ``a`` -> word ``a >> 6``, bit ``a & 63``).

Multi-output tables (one bit per output word) are stored as a list of packed
single-output tables, one per output bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class PackedTable:
    """A single-output truth table packed into uint64 words over 2**m addresses."""

    m: int
    words: np.ndarray  # uint64, shape (nwords,)

    @property
    def nwords(self) -> int:
        return int(self.words.shape[0])

    @property
    def naddrs(self) -> int:
        return 1 << self.m

    def get(self, addr: int) -> int:
        w = addr >> 6
        b = addr & 63
        return int((self.words[w] >> b) & 1)

    def set(self, addr: int, val: int) -> None:
        w = addr >> 6
        b = addr & 63
        if val:
            self.words[w] = np.uint64(self.words[w] | (np.uint64(1) << b))
        else:
            self.words[w] = np.uint64(self.words[w] & ~(np.uint64(1) << b))

    def copy(self) -> "PackedTable":
        return PackedTable(self.m, self.words.copy())

    def to_dense(self) -> np.ndarray:
        out = np.zeros(self.naddrs, dtype=bool)
        for a in range(self.naddrs):
            out[a] = self.get(a)
        return out

    @classmethod
    def from_dense(cls, m: int, vals: Sequence[bool | int]) -> "PackedTable":
        nwords = ((1 << m) + 63) // 64
        words = np.zeros(nwords, dtype=np.uint64)
        for a, v in enumerate(vals):
            if v:
                w = a >> 6
                b = a & 63
                words[w] = np.uint64(words[w] | (np.uint64(1) << b))
        return cls(m, words)

    def xor(self, other: "PackedTable") -> "PackedTable":
        if self.m != other.m or self.nwords != other.nwords:
            raise ValueError("table shape mismatch")
        return PackedTable(self.m, self.words ^ other.words)


class MultiTable:
    """Multi-output truth table: list of PackedTable, one per output bit."""

    def __init__(self, tables: list[PackedTable]):
        self.tables = list(tables)
        self.m = self.tables[0].m if self.tables else 0
        self.nout = len(self.tables)
        for t in self.tables:
            if t.m != self.m:
                raise ValueError("all tables must share m")

    @property
    def nwords(self) -> int:
        return self.tables[0].nwords if self.tables else 0

    @property
    def naddrs(self) -> int:
        return 1 << self.m

    def get(self, addr: int, out: int) -> int:
        return self.tables[out].get(addr)

    def set(self, addr: int, out: int, val: int) -> None:
        self.tables[out].set(addr, val)

    def column(self, out: int) -> PackedTable:
        return self.tables[out]

    def to_dense(self) -> np.ndarray:
        out = np.zeros((self.naddrs, self.nout), dtype=bool)
        for o in range(self.nout):
            out[:, o] = self.tables[o].to_dense()
        return out

    @classmethod
    def from_dense(cls, m: int, dense: np.ndarray) -> "MultiTable":
        dense = np.asarray(dense)
        if dense.ndim == 1:
            dense = dense[:, None]
        naddrs, nout = dense.shape
        mcalc = 0
        while (1 << mcalc) < naddrs:
            mcalc += 1
        if (1 << mcalc) != naddrs:
            raise ValueError("naddrs must be a power of two")
        tables = [PackedTable.from_dense(mcalc, dense[:, o]) for o in range(nout)]
        return cls(tables)

    def copy(self) -> "MultiTable":
        return MultiTable([t.copy() for t in self.tables])


@dataclass
class CareMask:
    """Per-(address, output) care mask. True = care, False = don't-care."""

    m: int
    nout: int
    # packed: [output][word] uint64, bit a = cared at address a for output o
    words: list[np.ndarray] = field(default_factory=list)

    @property
    def nwords(self) -> int:
        return ((1 << self.m) + 63) // 64

    def get(self, addr: int, out: int) -> bool:
        w = addr >> 6
        b = addr & 63
        return bool((self.words[out][w] >> b) & 1)

    def set(self, addr: int, out: int, val: bool) -> None:
        w = addr >> 6
        b = addr & 63
        if val:
            self.words[out][w] = np.uint64(self.words[out][w] | (np.uint64(1) << b))
        else:
            self.words[out][w] = np.uint64(self.words[out][w] & ~(np.uint64(1) << b))

    def cared_addresses(self) -> list[int]:
        """Addresses that are cared in at least one output."""
        cared = []
        for a in range(1 << self.m):
            if any(self.get(a, o) for o in range(self.nout)):
                cared.append(a)
        return cared

    @classmethod
    def all_cared(cls, m: int, nout: int) -> "CareMask":
        nwords = ((1 << m) + 63) // 64
        words = [np.full(nwords, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
                 for _ in range(nout)]
        return cls(m, nout, words)

    @classmethod
    def from_dense(cls, m: int, nout: int, dense: np.ndarray) -> "CareMask":
        """dense bool array shape (2**m, nout): True = care."""
        dense = np.asarray(dense, dtype=bool)
        nwords = ((1 << m) + 63) // 64
        words = []
        for o in range(nout):
            w = np.zeros(nwords, dtype=np.uint64)
            col = dense[:, o]
            for a in range(col.shape[0]):
                if col[a]:
                    w[a >> 6] = np.uint64(w[a >> 6] | (np.uint64(1) << (a & 63)))
            words.append(w)
        return cls(m, nout, words)


# ---------------------------------------------------------------------------
# ANF / Mobius transform (over the boolean cube)
# ---------------------------------------------------------------------------


def mobius_transform(table: PackedTable) -> PackedTable:
    """ANF (Mobius) transform of a packed single-output table.

    Returns the ANF coefficients: f(x) = XOR_{S subseteq [m]} c_S prod_{i in S} x_i.
    """
    dense = table.to_dense()
    m = table.m
    n = 1 << m
    for i in range(m):
        step = 1 << i
        for a in range(n):
            if (a >> i) & 1:
                dense[a] ^= dense[a ^ step]
    return PackedTable.from_dense(m, dense)


def mobius_transform_multi(mt: MultiTable) -> MultiTable:
    return MultiTable([mobius_transform(t) for t in mt.tables])


def inverse_mobius_transform(table: PackedTable) -> PackedTable:
    """Mobius is self-inverse over GF(2)."""
    return mobius_transform(table)


# ---------------------------------------------------------------------------
# Walsh-Hadamard transform
# ---------------------------------------------------------------------------


def walsh_transform(table: PackedTable) -> list[int]:
    """Walsh-Hadamard spectrum: W[s] = sum_x (-1)^{f(x) + s·x}."""
    n = 1 << table.m
    dense = table.to_dense()
    a = np.where(dense, -1, 1).astype(np.int64)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h *= 2
    return [int(v) for v in a]


# ---------------------------------------------------------------------------
# Hamming
# ---------------------------------------------------------------------------


def hamming_weight_fast(words: np.ndarray) -> int:
    """Popcount over uint64 words via SWAR + numpy."""
    w = words.astype(np.uint64)
    w = w - ((w >> 1) & np.uint64(0x5555555555555555))
    w = (w & np.uint64(0x3333333333333333)) + ((w >> 2) & np.uint64(0x3333333333333333))
    w = (w + (w >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    w = w + (w >> 8)
    w = w + (w >> 16)
    w = w + (w >> 32)
    return int(np.uint64(w & np.uint64(0x3F)).sum())


def hamming_weight(table: PackedTable) -> int:
    return hamming_weight_fast(table.words)


def hamming_distance(t1: PackedTable, t2: PackedTable) -> int:
    if t1.m != t2.m:
        raise ValueError("table shape mismatch")
    return hamming_weight_fast(t1.words ^ t2.words)


def hamming_distance_multi(mt1: MultiTable, mt2: MultiTable) -> int:
    if mt1.m != mt2.m or mt1.nout != mt2.nout:
        raise ValueError("table shape mismatch")
    return sum(hamming_weight_fast(a.words ^ b.words)
               for a, b in zip(mt1.tables, mt2.tables))
