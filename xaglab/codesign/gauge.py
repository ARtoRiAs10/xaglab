"""Gauge / don't-care analysis for loader co-design.

Lists free table entries (rows A..2^m_sel-1 are don't-care; per-(row,bit)
care mask supported) and loader-level word slots that may be set freely
during synthesis.  Provides helpers to set them freely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from xaglab.codesign.table import LoaderLayout, public_layout
from xaglab.truth import CareMask


@dataclass
class GaugeAnalysis:
    layout: LoaderLayout
    free_rows: list[int]  # row addresses that are fully don't-care
    free_entries: list[tuple[int, int]]  # (row, output_bit) free entries
    n_free_entries: int
    free_word_slots: list[tuple[int, int]]  # (circuit_k, word_j) free slots
    care_mask: CareMask

    def summary(self) -> dict:
        return {
            "A": self.layout.A,
            "m_sel": self.layout.m_sel,
            "naddrs": 1 << self.layout.m_sel,
            "n_free_rows": len(self.free_rows),
            "n_free_entries": self.n_free_entries,
            "free_word_slots": len(self.free_word_slots),
            "Wmax": self.layout.Wmax,
        }


def analyze_gauge(
    layout: LoaderLayout | None = None,
    care_mask: CareMask | None = None,
) -> GaugeAnalysis:
    """Analyze don't-care / gauge freedom.

    If care_mask is None, all rows >= A are free and all entries cared within
    [0, A).
    """
    if layout is None:
        layout = public_layout()
    naddrs = 1 << layout.m_sel
    nout = 35
    if care_mask is None:
        care_mask = CareMask.all_cared(layout.m_sel, nout)
        # rows A..naddrs-1 are don't-care
        for a in range(layout.A, naddrs):
            for o in range(nout):
                care_mask.set(a, o, False)

    free_rows: list[int] = []
    free_entries: list[tuple[int, int]] = []
    for a in range(naddrs):
        row_free = True
        for o in range(nout):
            if care_mask.get(a, o):
                row_free = False
            else:
                free_entries.append((a, o))
        if row_free:
            free_rows.append(a)

    # free word slots: circuit k, word j where all addresses are free
    free_word_slots: list[tuple[int, int]] = []
    for k in range(layout.batches):
        for j in range(J):
            slot_free = True
            for a in range(layout.A, naddrs):  # only don't-care rows count as gauge
                bit = k * J + j
                if bit < nout and care_mask.get(a, bit):
                    slot_free = False
                    break
            if slot_free:
                free_word_slots.append((k, j))

    return GaugeAnalysis(
        layout=layout,
        free_rows=free_rows,
        free_entries=free_entries,
        n_free_entries=len(free_entries),
        free_word_slots=free_word_slots,
        care_mask=care_mask,
    )


def set_free_entry(care_mask: CareMask, row: int, out_bit: int, cared: bool) -> None:
    """Helper to set a single (row, output_bit) care entry freely during synthesis."""
    care_mask.set(row, out_bit, cared)


def free_entry_count(layout: LoaderLayout) -> int:
    """Number of fully-free table entries (don't-care rows x all output bits)."""
    naddrs = 1 << layout.m_sel
    return max(0, naddrs - layout.A) * 35
