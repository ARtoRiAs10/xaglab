"""Multi-slot workspace sharing / common-subexpression elimination (#5).

The 15 circuits run sequentially and share the same public 82-qubit
workspace, so identical truth-table products can be canonicalized within each
slot and catalogued across all slots.  Because each circuit starts from a clean
workspace, cross-slot sharing is semantic (a global product catalog keyed by
packed truth table on valid rows) rather than physical qubit sharing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from xaglab.synth.dc_merge import _key_for_words, _masked_words, merge_dc
from xaglab.xag import XAGIR


@dataclass
class CSEResult:
    irs: list[XAGIR] = field(default_factory=list)
    per_slot_merges: list[int] = field(default_factory=list)
    unique_before: int = 0
    unique_after: int = 0
    total_nodes_before: int = 0
    total_nodes_after: int = 0
    catalog: dict[str, int] = field(default_factory=dict)
    per_slot_ccx_before: list[int] = field(default_factory=list)
    per_slot_ccx_after: list[int] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "per_slot_merges": list(self.per_slot_merges),
            "per_slot_ccx_before": list(self.per_slot_ccx_before),
            "per_slot_ccx_after": list(self.per_slot_ccx_after),
            "unique_products_before": self.unique_before,
            "unique_products_after": self.unique_after,
            "total_nodes_before": self.total_nodes_before,
            "total_nodes_after": self.total_nodes_after,
            "total_ccx_before": sum(self.per_slot_ccx_before),
            "total_ccx_after": sum(self.per_slot_ccx_after),
            "unique_decreased": self.unique_after < self.unique_before,
            "catalog_entries": len(self.catalog),
        }


def _slot_keys(ir: XAGIR, valid_rows: int, care_mask=None) -> list[bytes]:
    tables = ir.evaluate_all()[: len(ir.nodes)]
    cared = None
    if care_mask is not None and hasattr(care_mask, "cared_addresses"):
        cared = sorted(a for a in care_mask.cared_addresses() if a < (1 << ir.m_sel))
    keys = []
    for t in tables:
        if cared is not None:
            keys.append(_key_for_words(t, cared))
        else:
            keys.append(_key_for_words(_masked_words(t, valid_rows), None))
    return keys


def cse_slots(
    irs: list[XAGIR], valid_rows: int = 1219, care_mask=None, merge: bool = True
) -> CSEResult:
    before_keys: set[bytes] = set()
    per_slot_merges: list[int] = []
    out_irs: list[XAGIR] = []
    ccx_before: list[int] = []
    ccx_after: list[int] = []
    total_before = 0
    for ir in irs:
        keys = _slot_keys(ir, valid_rows, care_mask)
        before_keys.update(keys)
        total_before += len(ir.nodes)
        ccx_before.append(
            sum(1 for o in ir.ops if o.get("kind") == "CCX") if ir.ops else len(ir.nodes)
        )
        if merge:
            res = merge_dc(ir, None, valid_rows=valid_rows, care_mask=care_mask)
            out_irs.append(res.ir)
            per_slot_merges.append(res.ccx_saved)
        else:
            out_irs.append(XAGIR.from_dict(ir.to_dict()))
            per_slot_merges.append(0)
        out_ir = out_irs[-1]
        if out_ir.ops:
            ccx_after.append(sum(1 for o in out_ir.ops if o.get("kind") == "CCX"))
        else:
            ccx_after.append(len(out_ir.nodes))

    after_keys: set[bytes] = set()
    catalog: dict[str, int] = {}
    total_after = 0
    for ir in out_irs:
        keys = _slot_keys(ir, valid_rows, care_mask)
        after_keys.update(keys)
        total_after += len(ir.nodes)
        for k in keys:
            h = k.hex()[:32]
            catalog[h] = catalog.get(h, 0) + 1
    return CSEResult(
        irs=out_irs,
        per_slot_merges=per_slot_merges,
        unique_before=len(before_keys),
        unique_after=len(after_keys),
        total_nodes_before=total_before,
        total_nodes_after=total_after,
        catalog=catalog,
        per_slot_ccx_before=ccx_before,
        per_slot_ccx_after=ccx_after,
    )
