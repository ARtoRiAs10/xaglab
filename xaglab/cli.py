"""Command-line interface for xaglab.

Usage::

    xaglab extract   <kmb>        -> ir.json + anatomy report
    xaglab emit      <ir.json>    -> .kmb
    xaglab replay    <kmb|ir> --table <table.npz>
    xaglab verify    <kmb|ir> --official --seeds N
    xaglab cost      --Q --Trest --L --lambda ...
    xaglab deficit   <ir.json> --delete <node>
    xaglab anatomy   <ir.json>
    xaglab search    <ir.json> --mode lns --budget-cpu-hours X --resume
    xaglab synth     --table F.npy --mask M.npy (signflip)
    xaglab bench
    xaglab gauge     (don't-care analysis)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from xaglab import anatomy
from xaglab.bench import benchmark
from xaglab.codesign import gauge as gauge_mod
from xaglab.codesign import table as table_mod
from xaglab.emit import emit
from xaglab.extract import lift_circuit
from xaglab.synth import LNSConfig, run_lns, signflip
from xaglab.truth import CareMask
from xaglab.verify import (
    CostModel,
    gate,
    go_no_go,
    replay_circuit,
    target_table_for_slot,
    target_table_from_kickmix,
)
from xaglab.xag import XAGIR


def _load_ir(path):
    return XAGIR.from_json(path=path)


def _emit_ir_to_kmb(ir) -> str:
    tmp = tempfile.mktemp(suffix=".kmb")
    from xaglab.emit import emit_kmb as _emit_kmb

    _emit_kmb(ir, tmp)
    return tmp


def cmd_extract(args):
    ir = lift_circuit(args.kmb)
    out = Path(args.out) if args.out else Path(args.kmb).with_suffix(".ir.json")
    ir.to_json(out)
    ccx = sum(1 for o in ir.ops if o["kind"] == "CCX")
    hmr = sum(1 for o in ir.ops if o["kind"] == "HMR")
    report = {
        "circuit": args.kmb,
        "m_sel": ir.m_sel,
        "num_nodes": len(ir.nodes),
        "num_output_bits": ir.n_output_bits,
        "ccx": ccx,
        "hmr": hmr,
        "max_live": ir.max_live(),
        "stable_hash": ir.stable_hash(),
        "validation": ir.validate(Wmax=82, width=128),
    }
    rep_path = Path(str(out) + ".anatomy.json")
    rep_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"wrote {out} and {rep_path}")


def cmd_emit(args):
    ir = _load_ir(args.ir)
    emit(ir, args.out)
    print(f"wrote {args.out}")


def cmd_replay(args):
    path = args.input
    if path.endswith(".ir.json"):
        path = _emit_ir_to_kmb(_load_ir(path))
    target = None
    if args.table:
        d = np.load(args.table)
        if "angle_words" in d.files:
            target = target_table_for_slot(args.slot, d["angle_words"])
        else:
            raise SystemExit("--table must contain 'angle_words'")
    res = replay_circuit(
        path, target=target, num_valid=args.num_valid, shots_per_address=args.shots, seed=args.seed
    )
    print(
        json.dumps(
            {
                "passed": res.passed,
                "reason": res.reason,
                "details": res.details,
                "first_bad_address": res.first_bad_address,
                "first_bad_bit": res.first_bad_bit,
            },
            indent=2,
        )
    )
    return 0 if res.passed else 1


def cmd_verify(args):
    passed, reasons, rec = gate(
        args.input, factorization=args.factorization, seed=args.seed, shots_per_address=args.shots
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "reasons": reasons,
                "score": rec.score,
                "status": rec.status,
                "lambda_eff": rec.lambda_eff,
                "error_1": rec.error_1,
                "error_2": rec.error_2,
                "Lambda": rec.Lambda,
                "E_gap": rec.E_gap,
                "T_total": rec.T_total,
                "Q_total": rec.Q_total,
                "angles_qubits": rec.angles_qubits,
                "per_slot_L": rec.per_slot_L,
                "circuit_sha256": rec.circuit_sha256,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


def cmd_cost(args):
    m = CostModel(args.Q, args.Trest, args.lam, Lambda=args.lam, L=args.L)
    print(
        json.dumps(
            {
                "T_angles": m.T_angles,
                "T_total": m.T_total,
                "score": m.score,
                "sensitivity_per_ccx": m.score_sensitivity_per_ccx(),
            },
            indent=2,
        )
    )
    if args.target_score is not None:
        print("required L for target:", m.required_L_for_target(args.target_score))
    dL = args.dL if args.dL is not None else 0.0
    dLambda = args.dLambda if args.dLambda is not None else 0.0
    ok, val = go_no_go(dL, m.T_total, dLambda, args.lam)
    print(f"go/no-go: value={val:.6f} pass={ok}")


def cmd_deficit(args):
    from xaglab.gf2 import compute_deficit

    ir = _load_ir(args.ir)
    node_id = int(args.delete)
    node = ir.nodes[node_id]
    # Compute the deficit D of removing this node: B=address bits,
    # P=all other product nodes, T=this node's fanout outputs.
    tables = ir.evaluate_all()
    n_node_tables = len(ir.nodes)
    naddrs_t = 1 << ir.m_sel
    cared = sorted(range(naddrs_t))
    ncols = len(cared)
    a2c = {a: i for i, a in enumerate(cared)}

    def cols_of(packed_words):
        cols = []
        for a in cared:
            if int((packed_words[a >> 6] >> (a & 63)) & 1):
                cols.append(a2c[a])
        return cols

    B_rows = []
    for i in range(ir.m_sel):
        words = np.zeros((naddrs_t + 63) // 64, dtype=np.uint64)
        for a in cared:
            if (a >> i) & 1:
                words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
        B_rows.append(cols_of(words))

    P_rows = [cols_of(tables[k]) for k in range(n_node_tables) if k != node_id]
    P_rows = [r for r in P_rows if r]
    T_rows = [
        cols_of(tables[n_node_tables + b])
        for b in range(ir.n_output_bits)
        if bin(node.fanout_mask >> b & 1) & 1
    ]
    T_rows = [r for r in T_rows if r]

    r = compute_deficit(ncols, B_rows, P_rows, T_rows, list(range(ncols)))
    print(
        json.dumps(
            {
                "node": node_id,
                "D": r.D,
                "rank_BP": r.rank_BP,
                "rank_BPT": r.rank_BPT,
                "fanout_mask": node.fanout_mask,
                "fanout_count": bin(node.fanout_mask).count("1"),
                "target_qubit": node.target_qubit,
                "hmr_delete_index": node.hmr_delete_index,
                "kind": node.kind,
            },
            indent=2,
        )
    )


def cmd_anatomy(args):
    if args.ir.endswith(".ir.json"):
        ir = XAGIR.from_json(path=args.ir)
    else:
        ir = lift_circuit(args.ir)
    report = anatomy.analyze(ir)
    report["circuit"] = args.ir
    s = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(s)
    print(s)
    return 0


def cmd_search(args):
    cfg = LNSConfig(
        seed=args.seed,
        budget_cpu_hours=args.budget_cpu_hours,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
        num_workers=2,
    )
    # load IR
    if args.ir.endswith(".ir.json"):
        ir = XAGIR.from_json(path=args.ir)
    else:
        ir = lift_circuit(args.ir)
    # build target from kickmix of the original kmb if available
    care = CareMask.all_cared(ir.m_sel, ir.n_output_bits)
    import tempfile

    tmp_kmb = tempfile.mktemp(suffix=".kmb")
    emit(ir, tmp_kmb)
    target = target_table_from_kickmix(tmp_kmb, seed=args.seed, num_valid=1 << ir.m_sel)
    os.unlink(tmp_kmb)
    best, obj = run_lns(
        ir,
        target,
        care,
        seed=args.seed,
        budget_cpu_hours=args.budget_cpu_hours,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
    )
    print("search best objective:", obj)
    print("best nodes:", len(best.nodes) if best else None)
    print("best hash:", best.stable_hash() if best else None)
    # Report ledger status
    from pathlib import Path

    ledger = Path(cfg.ledger_path)
    if ledger.exists():
        print("negative-results ledger:", ledger)
    return 0


def cmd_synth(args):
    F = np.load(args.table)
    if "angle_words" in F.files:
        aw = F["angle_words"]
        from xaglab.verify import target_table_for_slot

        target = target_table_for_slot(0, aw)
    else:
        # expect a dict of packed tables keyed by bit
        target = [F[f"bit_{i}"] for i in range(35)]
    mask_path = args.mask
    care = None
    if os.path.exists(mask_path):
        M = np.load(mask_path)
        care = CareMask.from_dense(11, 35, M)
    from xaglab.truth import MultiTable, PackedTable

    if isinstance(target, list):
        mt = MultiTable(
            [
                PackedTable(11, t.words if hasattr(t, "words") else np.asarray(t, dtype=np.uint64))
                for t in target
            ]
        )
    else:
        mt = target
    res = signflip.generate(mt, care=care, target_ccx=244)
    print(
        json.dumps(
            {
                "n_and": res.n_and,
                "D": res.D,
                "rank_BP": res.rank_BP,
                "rank_BPT": res.rank_BPT,
                "reproduced_slot0": res.reproduced_slot0,
                "notes": res.notes,
                "ir_hash": res.ir.stable_hash(),
            },
            indent=2,
        )
    )
    return 0


def cmd_bench(args):
    return benchmark.main()


def cmd_gauge(args):
    layout = table_mod.public_layout()
    rep = gauge_mod.analyze_gauge(layout=layout)
    print(json.dumps(rep.summary(), indent=2))
    return 0


def _version():
    import xaglab

    return getattr(xaglab, "__version__", "0.1.0")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="xaglab", description="xaglab toolkit")
    ap.add_argument("--version", action="version", version=f"xaglab {_version()}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract")
    p.add_argument("kmb")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_extract)
    p = sub.add_parser("emit")
    p.add_argument("ir")
    p.add_argument("out")
    p.set_defaults(func=cmd_emit)
    p = sub.add_parser("replay")
    p.add_argument("input")
    p.add_argument("--table", default=None)
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--num-valid", type=int, default=1219)
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_replay)
    p = sub.add_parser("verify")
    p.add_argument("input")
    p.add_argument("--factorization", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--shots", type=int, default=64)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("cost")
    p.add_argument("--Q", type=int, required=True)
    p.add_argument("--Trest", type=float, required=True)
    p.add_argument("--L", type=float, required=True)
    p.add_argument("--lambda", dest="lam", type=float, required=True)
    p.add_argument("--target-score", type=float, default=None)
    p.add_argument("--dL", type=float, default=None)
    p.add_argument("--dLambda", type=float, default=None)
    p.set_defaults(func=cmd_cost)
    p = sub.add_parser("deficit")
    p.add_argument("ir")
    p.add_argument("--delete", type=int, required=True)
    p.set_defaults(func=cmd_deficit)
    p = sub.add_parser("anatomy")
    p.add_argument("ir")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_anatomy)
    p = sub.add_parser("search")
    p.add_argument("ir")
    p.add_argument("--mode", default="lns")
    p.add_argument("--budget-cpu-hours", type=float, default=1.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_search)
    p = sub.add_parser("synth")
    p.add_argument("--table", required=True)
    p.add_argument("--mask", required=True)
    p.set_defaults(func=cmd_synth)
    p = sub.add_parser("bench")
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("gauge")
    p.set_defaults(func=cmd_gauge)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
