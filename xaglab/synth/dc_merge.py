"""Truth-table don't-care merger for XAG IR (improvement #2).

Two XAG AND nodes that differ only on don't-care rows compute the same
function over the cared rows and can share one representative.  This module
packs each node's truth table restricted to the cared rows, groups identical
tables, rewrites every affine form to reference the representative, and drops
the merged-away nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from xaglab.xag import XAGIR


@dataclass
class DCMergeResult:
    ir: XAGIR
    merges: list[tuple[int, int]] = field(default_factory=list)
    n_before: int = 0
    n_after: int = 0
    ccx_saved: int = 0
    keys_before: int = 0
    keys_after: int = 0

    def to_report(self) -> dict:
        return {
            "merges": [list(m) for m in self.merges],
            "n_before": self.n_before,
            "n_after": self.n_after,
            "ccx_saved": self.ccx_saved,
            "keys_before": self.keys_before,
            "keys_after": self.keys_after,
        }


def _masked_words(table: np.ndarray, valid_rows: int | None) -> np.ndarray:
    naddrs = table.shape[0] * 64
    if valid_rows is None or valid_rows >= naddrs:
        return np.asarray(table, dtype=np.uint64)
    n = max(0, int(valid_rows))
    nwords = (n + 63) // 64
    out = np.asarray(table[:nwords], dtype=np.uint64).copy()
    rem = n & 63
    if rem and nwords:
        out[-1] &= np.uint64((1 << rem) - 1)
    return out


def _key_for_words(words: np.ndarray, cared: list[int] | None) -> bytes:
    if cared is None:
        return np.ascontiguousarray(words, dtype=np.uint64).tobytes()
    words = np.asarray(words, dtype=np.uint64)
    # build packed bytes in cared-order
    arr = np.zeros((len(cared) + 63) // 64, dtype=np.uint64)
    for pos, a in enumerate(cared):
        if (int(words[a >> 6]) >> (a & 63)) & 1:
            arr[pos >> 6] |= np.uint64(1 << (pos & 63))
    return arr.tobytes()


def map_node_mask(mask: int, rep_of: dict[int, int], old_to_new: dict[int, int]) -> int:
    """Rewrite a node mask through a merge map, XORing colliding references."""
    out = 0
    m = mask
    k = 0
    while m:
        if m & 1:
            r = rep_of.get(k, k)
            if r in old_to_new:
                out ^= 1 << old_to_new[r]
        m >>= 1
        k += 1
    return out


def rewrite_ir(ir: XAGIR, rep_of: dict[int, int], drop: set[int]) -> XAGIR:
    """Return a new IR with `drop` node ids removed and forms rewritten via rep_of."""
    kept = [i for i in range(len(ir.nodes)) if i not in drop]
    old_to_new = {old: new for new, old in enumerate(kept)}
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
        node.A.node_mask = map_node_mask(src.A.node_mask, rep_of, old_to_new)
        node.B.node_mask = map_node_mask(src.B.node_mask, rep_of, old_to_new)
        new_ir.nodes.append(node)
    new_ir.outputs = []
    for form in ir.outputs:
        f = form.clone()
        f.node_mask = map_node_mask(form.node_mask, rep_of, old_to_new)
        new_ir.outputs.append(f)
    # If nodes were dropped the recorded gate sequence is stale: clear it so
    # emitters/pebble recompile from the optimized DAG instead of replaying
    # the old CCX count.
    if not drop:
        new_ir.ops = list(ir.ops)
    else:
        new_ir.ops = []
    for node in new_ir.nodes:
        node.fanout_mask = 0
    for bit, form in enumerate(new_ir.outputs):
        nm = form.node_mask
        k = 0
        while nm:
            if nm & 1:
                if k < len(new_ir.nodes):
                    new_ir.nodes[k].fanout_mask |= 1 << bit
            nm >>= 1
            k += 1
    new_ir._invalidate_cache()
    return new_ir


def merge_dc(
    ir: XAGIR,
    prev_word=None,
    valid_rows: int = 1219,
    care_mask=None,
    include_outputs: bool = True,
) -> DCMergeResult:
    """Group nodes by packed truth table on cared rows and merge duplicates.

    ``prev_word`` is accepted for API compatibility with the proposal; when
    it is an ndarray its row count is used as a fallback valid-row count only
    if ``valid_rows`` is falsy.
    """
    if not valid_rows and prev_word is not None:
        try:
            valid_rows = int(np.asarray(prev_word).shape[0])
        except Exception:
            valid_rows = 1219

    n_before = len(ir.nodes)
    if n_before == 0:
        return DCMergeResult(ir=XAGIR.from_dict(ir.to_dict()), n_before=0, n_after=0)

    tables = ir.evaluate_all()
    node_tables = tables[:n_before]

    cared = None
    if care_mask is not None and hasattr(care_mask, "cared_addresses"):
        cared = sorted(a for a in care_mask.cared_addresses() if a < (1 << ir.m_sel))

    keys: list[bytes] = []
    for t in node_tables:
        if cared is not None:
            keys.append(_key_for_words(t, cared))
        else:
            keys.append(_key_for_words(_masked_words(t, valid_rows), None))

    groups: dict[bytes, list[int]] = {}
    for nid, key in enumerate(keys):
        groups.setdefault(key, []).append(nid)

    rep_of = {i: i for i in range(n_before)}
    merges: list[tuple[int, int]] = []
    drop: set[int] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        # deterministic representative: lowest node id, tie break by kind
        members_sorted = sorted(
            members,
            key=lambda i: (
                0 if ir.nodes[i].kind == "workspace" else 1,
                -bin(ir.nodes[i].fanout_mask).count("1"),
                i,
            ),
        )
        rep = members_sorted[0]
        for other in members:
            if other == rep:
                continue
            # (kept, merged)
            merges.append((rep, other))
            rep_of[other] = rep
            drop.add(other)

    if not drop:
        return DCMergeResult(
            ir=XAGIR.from_dict(ir.to_dict()),
            merges=[],
            n_before=n_before,
            n_after=n_before,
            ccx_saved=0,
            keys_before=len(groups),
            keys_after=len(groups),
        )

    new_ir = rewrite_ir(ir, rep_of, drop)
    new_keys = len(set(keys)) if cared is not None else len(groups)
    return DCMergeResult(
        ir=new_ir,
        merges=merges,
        n_before=n_before,
        n_after=len(new_ir.nodes),
        ccx_saved=n_before - len(new_ir.nodes),
        keys_before=len(groups),
        keys_after=new_keys,
    )
