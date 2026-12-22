#!/usr/bin/env python3
"""Aggregate LNS best IRs across slots/seeds (improvement #10).

Reads ``artifacts/lns/slot_*_best.ir.json`` (or a custom directory), picks the
fewest-node IR per slot, writes per-slot deliverables, and produces
``summary.json`` with total CCX and reduction.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from xaglab.xag import XAGIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="artifacts/lns")
    ap.add_argument("--output", default="artifacts/lns/aggregate")
    args = ap.parse_args()
    inp = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    best: dict[int, tuple[int, Path, XAGIR]] = {}
    for p in sorted(inp.glob("*.ir.json")):
        m = re.search(r"slot_(\d+)", p.name)
        if not m:
            continue
        slot = int(m.group(1))
        try:
            ir = XAGIR.from_json(path=str(p))
        except Exception:
            continue
        n = len(ir.nodes)
        if slot not in best or n < best[slot][0]:
            best[slot] = (n, p, ir)

    rows = []
    total = 0
    for slot in sorted(best):
        n, p, ir = best[slot]
        dst = out / f"slot_{slot}_best.ir.json"
        ir.to_json(str(dst))
        deletable = []
        for nid in range(len(ir.nodes)):
            used = False
            for node in ir.nodes:
                for form in (node.A, node.B):
                    if (form.node_mask >> nid) & 1:
                        used = True
                        break
                if used:
                    break
            if not used:
                used = any((o.node_mask >> nid) & 1 for o in ir.outputs)
                if not used:
                    deletable.append(nid)
        (out / f"slot_{slot}_deletable.json").write_text(
            json.dumps({"slot": slot, "sink_nodes": deletable}, indent=2)
        )
        rows.append(
            {
                "slot": slot,
                "ccx": n,
                "source": str(p),
                "best_ir": str(dst),
                "hash": ir.stable_hash(),
                "sink_nodes": len(deletable),
            }
        )
        total += n

    summary = {
        "slots": rows,
        "slots_found": len(rows),
        "total_ccx": total,
        "baseline_ccx": 3220,
        "reduction": 3220 - total if rows else 0,
        "covers_all_slots": len(rows) == 15,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
