#!/usr/bin/env python3
"""
Agent A: Extended LNS Search on All 15 Slots

Run LNS with multiple seeds to find max CCX reductions.
Outputs best_ir.json + deletable_nodes.json per slot.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from xaglab.extract import lift_kmb
from xaglab.synth import run_lns
from xaglab.truth import CareMask
from xaglab.verify import target_table_from_kickmix


class ValidCareMask:
    """Care mask for only 1219 valid addresses."""
    def __init__(self, num_valid=1219):
        self.num_valid = num_valid
    def get(self, addr, bit):
        return addr < self.num_valid
    def cared_addresses(self):
        return list(range(self.num_valid))


def run_lns_on_slot(slot, seed, budget_hours, output_dir):
    """Run LNS on a single slot with given seed."""
    ir_path = f'/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_{slot}.kmb'
    ckpt_path = output_dir / f'slot_{slot}_seed_{seed}.ckpt.json'
    out_ir = output_dir / f'slot_{slot}_seed_{seed}_best.ir.json'
    out_nodes = output_dir / f'slot_{slot}_seed_{seed}_deletable.json'

    print(f"  [Slot {slot}, Seed {seed}] Loading circuit...")
    ir = lift_kmb(ir_path)
    target = target_table_from_kickmix(ir_path, seed=seed, num_valid=1219)
    care = ValidCareMask(1219)

    print(f"  [Slot {slot}, Seed {seed}] Original nodes: {len(ir.nodes)}, Budget: {budget_hours}h")

    start = time.time()
    best_ir, obj = run_lns(
        ir, target, care,
        seed=seed,
        budget_cpu_hours=budget_hours,
        checkpoint_path=str(ckpt_path),
        resume=False,
        num_workers=1
    )
    elapsed = time.time() - start

    reduction = len(ir.nodes) - len(best_ir.nodes)
    print(f"  [Slot {slot}, Seed {seed}] Done: {elapsed:.1f}s, Objective: {obj}, Nodes: {len(best_ir.nodes)}, Reduction: {reduction}")

    # Save best IR
    best_ir.to_json(str(out_ir))

    # Compute deletable nodes (D=0 deficit)
    from xaglab.gf2 import compute_deficit

    tables = best_ir.evaluate_all()
    n_nodes = len(best_ir.nodes)
    naddrs = 1 << best_ir.m_sel
    cared = list(range(1219))
    ncols = len(cared)
    a2c = {a: i for i, a in enumerate(cared)}

    def cols_of(packed):
        cols = []
        for a in cared:
            if int((packed[a >> 6] >> (a & 63)) & 1):
                cols.append(a2c[a])
        return cols

    B_rows = []
    for i in range(best_ir.m_sel):
        words = np.zeros((naddrs + 63) // 64, dtype=np.uint64)
        for a in cared:
            if (a >> i) & 1:
                words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
        B_rows.append(cols_of(words))

    deletable = []
    for node_id in range(n_nodes):
        P_rows = [cols_of(tables[k]) for k in range(n_nodes) if k != node_id]
        P_rows = [r for r in P_rows if r]
        T_rows = [cols_of(tables[n_nodes + b]) for b in range(best_ir.n_output_bits)]
        T_rows = [r for r in T_rows if r]
        result = compute_deficit(ncols, B_rows, P_rows, T_rows, list(range(ncols)))
        if result.D == 0:
            deletable.append(node_id)

    # Save deletable nodes
    with open(out_nodes, 'w') as f:
        json.dump({
            "slot": slot,
            "seed": seed,
            "original_nodes": len(ir.nodes),
            "best_nodes": len(best_ir.nodes),
            "reduction": reduction,
            "objective": list(obj),
            "deletable_nodes": deletable,
            "wall_time": elapsed
        }, f, indent=2)

    return {
        "slot": slot,
        "seed": seed,
        "original_nodes": len(ir.nodes),
        "best_nodes": len(best_ir.nodes),
        "reduction": reduction,
        "objective": list(obj),
        "deletable_count": len(deletable),
        "wall_time": elapsed,
        "best_ir_path": str(out_ir),
        "deletable_path": str(out_nodes)
    }


def main():
    parser = argparse.ArgumentParser(description='Agent A: Extended LNS Search')
    parser.add_argument('--slots', type=str, default='all', help='Comma-separated slots or "all"')
    parser.add_argument('--seeds', type=str, default='42,123,456,789,999', help='Comma-separated seeds')
    parser.add_argument('--hours', type=float, default=1.5, help='Budget CPU hours per run')
    parser.add_argument('--output', type=str, default='artifacts/lns', help='Output directory')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.slots == 'all':
        slots = list(range(15))
    else:
        slots = [int(s) for s in args.slots.split(',')]

    seeds = [int(s) for s in args.seeds.split(',')]

    print(f"Agent A: LNS Search on slots {slots} with seeds {seeds}, {args.hours}h each")
    print(f"Total runs: {len(slots) * len(seeds)}")

    # Update status
    status_file = Path('artifacts/status/agent_a_status.json')
    status_file.parent.mkdir(parents=True, exist_ok=True)

    all_results = []
    for slot in slots:
        for seed in seeds:
            # Update status
            with open(status_file, 'w') as f:
                json.dump({
                    "agent": "A",
                    "status": "running",
                    "current_task": "A1_lns_search",
                    "progress": {"slot": slot, "seed": seed, "budget_hours": args.hours},
                    "last_update": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    "next_action": "continue"
                }, f, indent=2)

            result = run_lns_on_slot(slot, seed, args.hours, output_dir)
            all_results.append(result)

    # Save summary
    summary = {
        "timestamp": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
        "slots": slots,
        "seeds": seeds,
        "budget_hours_per_run": args.hours,
        "total_runs": len(all_results),
        "results": all_results,
        "total_reduction": sum(r['reduction'] for r in all_results),
        "best_per_slot": {}
    }

    for slot in slots:
        slot_results = [r for r in all_results if r['slot'] == slot]
        best = min(slot_results, key=lambda r: r['best_nodes'])
        summary['best_per_slot'][slot] = best

    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Update final status
    with open(status_file, 'w') as f:
        json.dump({
            "agent": "A",
            "status": "done",
            "current_task": "A1_lns_search",
            "progress": {"completed_slots": slots, "total_reduction": summary['total_reduction']},
            "last_update": time.strftime('%Y-%m-%dT%H:%M:%SZ'),
            "next_action": "handoff_to_B"
        }, f, indent=2)

    print(f"\n=== SUMMARY ===")
    print(f"Total reduction: {summary['total_reduction']} CCX")
    print(f"Target for 34.0: 198 CCX reduction")
    print(f"Target for 34.5: 465 CCX reduction")
    for slot in slots:
        best = summary['best_per_slot'][slot]
        print(f"  Slot {slot}: best={best['best_nodes']} (reduction={best['reduction']}), deletable={best['deletable_count']}")


if __name__ == '__main__':
    main()