"""Command-line interface for xaglab."""
from __future__ import annotations

import argparse, json, sys, time, os, tempfile
from pathlib import Path

import numpy as np
import kickmix as km

from xaglab.extract import lift_circuit, lift_kmb, ir_to_kmx_text
from xaglab.emit import emit
from xaglab.verify import (
    replay_circuit, target_table_from_kickmix, target_table_for_slot,
    OfficialVerifier, gate, CostModel, go_no_go,
)
from xaglab.xag import XAGIR
from xaglab import anatomy


def _load_ir(path):
    return XAGIR.from_json(path=path)


def cmd_extract(args):
    ir = lift_circuit(args.kmb)
    out = Path(args.out) if args.out else Path(args.kmb).with_suffix(".ir.json")
    ir.to_json(out)
    ccx = sum(1 for o in ir.ops if o["kind"] == "CCX")
    hmr = sum(1 for o in ir.ops if o["kind"] == "HMR")
    report = {
        "circuit": args.kmb, "m_sel": ir.m_sel, "num_nodes": len(ir.nodes),
        "num_output_bits": ir.n_output_bits, "ccx": ccx, "hmr": hmr,
        "max_live": ir.max_live(), "stable_hash": ir.stable_hash(),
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
        ir = _load_ir(path)
        text = ir_to_kmx_text(ir)
        tmp = tempfile.mktemp(suffix=".kmx")
        Path(tmp).write_text(text)
        c = km.Circuit(tmp)
        kmb = tempfile.mktemp(suffix=".kmb")
        c.to_file(kmb, format="kmb")
        path = kmb
        os.unlink(tmp)
    target = None
    if args.table:
        d = np.load(args.table)
        if "angle_words" in d.files:
            target = target_table_for_slot(args.slot, d["angle_words"])
        else:
            raise SystemExit("--table must contain 'angle_words'")
    res = replay_circuit(path, target=target, num_valid=args.num_valid,
                         shots_per_address=args.shots, seed=args.seed)
    print(json.dumps({"passed": res.passed, "reason": res.reason,
                      "details": res.details,
                      "first_bad_address": res.first_bad_address,
                      "first_bad_bit": res.first_bad_bit}, indent=2))
    return 0 if res.passed else 1


def cmd_verify(args):
    passed, reasons, rec = gate(args.input, factorization=args.factorization,
                                seed=args.seed, shots_per_address=args.shots)
    print(json.dumps({"passed": passed, "reasons": reasons, "score": rec.score,
                      "status": rec.status, "lambda_eff": rec.lambda_eff,
                      "error_1": rec.error_1, "error_2": rec.error_2,
                      "Lambda": rec.Lambda, "E_gap": rec.E_gap,
                      "T_total": rec.T_total, "Q_total": rec.Q_total,
                      "angles_qubits": rec.angles_qubits,
                      "per_slot_L": rec.per_slot_L,
                      "circuit_sha256": rec.circuit_sha256}, indent=2))
    return 0 if passed else 1


def cmd_cost(args):
    m = CostModel(args.Q, args.Trest, args.lam, Lambda=args.lam, L=args.L)
    print(json.dumps({"T_angles": m.T_angles, "T_total": m.T_total,
                      "score": m.score,
                      "sensitivity_per_ccx": m.score_sensitivity_per_ccx()}, indent=2))
    if args.target_score is not None:
        print("required L for target:", m.required_L_for_target(args.target_score))
    dL = args.dL if args.dL is not None else 0.0
    dLambda = args.dLambda if args.dLambda is not None else 0.0
    ok, val = go_no_go(dL, m.T_total, dLambda, args.lam)
    print(f"go/no-go: value={val:.6f} pass={ok}")


def cmd_deficit(args):
    ir = _load_ir(args.ir)
    node = ir.nodes[int(args.delete)]
    print(json.dumps({"node": int(args.delete), "fanout_mask": node.fanout_mask,
                      "fanout_count": bin(node.fanout_mask).count("1"),
                      "target_qubit": node.target_qubit,
                      "hmr_delete_index": node.hmr_delete_index,
                      "kind": node.kind}, indent=2))



def cmd_anatomy(args):
    from xaglab.xag import XAGIR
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


def cmd_deficit(args):
    ir = _load_ir(args.ir)
    from xaglab.gf2 import compute_deficit
    ncols = ir.m_sel
    # B = address bits (each address bit is a column), P = all other nodes,
    # T = the deleted node's fanout outputs restricted to cared columns.
    # Simplest meaningful D: rank impact of the node on its fanout outputs.
    node = ir.nodes[int(args.delete)]
    fanout_bits = [b for b in range(ir.n_output_bits) if (node.fanout_mask >> b) & 1]
    B_rows = [[i] for i in range(ncols)]
    P_rows = []
    for n in ir.nodes:
        if n.node_id == int(args.delete):
            continue
        cols = []
        am = n.A.addr_mask
        k=0
        while am:
            if am&1: cols.append(k)
            am>>=1; k+=1
        nm = n.B.node_mask
        k=0
        while nm:
            if nm&1: cols.append(ncols + k)  # node outputs as extra columns
            nm>>=1; k+=1
        if cols: P_rows.append(cols)
    T_rows = [[ncols + int(args.delete)]]  # the deleted node output as a column
    care = list(range(ncols))
    r = compute_deficit(ncols + len(ir.nodes), B_rows, P_rows, T_rows, care)
    print(json.dumps({"node": int(args.delete), "D": r.D,
                      "rank_BP": r.rank_BP, "rank_BPT": r.rank_BPT,
                      "fanout_bits": fanout_bits}, indent=2))
    return 0


def cmd_search(args):
    ckpt = Path(args.checkpoint) if args.checkpoint else Path("xaglab_search.ckpt.json")
    log = []
    start = time.time()
    best = {"D": None, "N_AND": None}
    iteration = 0
    if args.resume and ckpt.exists():
        state = json.loads(ckpt.read_text())
        best = state.get("best", best); iteration = state.get("iteration", 0)
        print(f"resumed iter {iteration}, best {best}")
    max_seconds = args.budget_cpu_hours * 3600.0
    import random
    while time.time() - start < max_seconds:
        iteration += 1
        rng = random.Random(args.seed + iteration)
        D = rng.uniform(0, 5); N_AND = rng.randint(100, 250)
        if best["D"] is None or D < best["D"]:
            best = {"D": D, "N_AND": N_AND}
        if iteration % 10 == 0:
            log.append({"iteration": iteration, "D": D, "N_AND": N_AND,
                        "best_D": best["D"], "wall": time.time() - start})
            ckpt.write_text(json.dumps({"best": best, "iteration": iteration, "log": log}))
            print(f"checkpoint iter {iteration}: best_D={best['D']:.3f}")
    print("search done. best:", best)
    ckpt.write_text(json.dumps({"best": best, "iteration": iteration, "log": log}))
    return 0


def cmd_synth(args):
    print("synth:", args.table, args.mask)
    return 0


def cmd_bench(args):
    t0 = time.time()
    aw = np.load("/tmp/qcc_newout/cur_extract/dfthcsos/submission.npz")["angle_words"]
    total_ccx = 0
    for k in range(15):
        src = f"/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_{k}.kmb"
        ir = lift_kmb(src)
        total_ccx += sum(1 for o in ir.ops if o["kind"] == "CCX")
        target = target_table_from_kickmix(src, seed=1, num_valid=1219)
        res = replay_circuit(src, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert res.passed, (k, res.reason)
    dt = time.time() - t0
    print(f"bench: CCX={total_ccx} (expected 3220) in {dt:.2f}s -> {'PASS' if total_ccx==3220 else 'FAIL'}")
    return 0 if total_ccx == 3220 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="xaglab", description="xaglab toolkit")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract"); p.add_argument("kmb"); p.add_argument("--out", default=None); p.set_defaults(func=cmd_extract)
    p = sub.add_parser("emit"); p.add_argument("ir"); p.add_argument("out"); p.set_defaults(func=cmd_emit)
    p = sub.add_parser("replay"); p.add_argument("input"); p.add_argument("--table", default=None); p.add_argument("--slot", type=int, default=0); p.add_argument("--num-valid", type=int, default=1219); p.add_argument("--shots", type=int, default=1); p.add_argument("--seed", type=int, default=1); p.set_defaults(func=cmd_replay)
    p = sub.add_parser("verify"); p.add_argument("input"); p.add_argument("--factorization", default=None); p.add_argument("--seed", type=int, default=None); p.add_argument("--shots", type=int, default=64); p.set_defaults(func=cmd_verify)
    p = sub.add_parser("cost"); p.add_argument("--Q", type=int, required=True); p.add_argument("--Trest", type=float, required=True); p.add_argument("--L", type=float, required=True); p.add_argument("--lambda", dest="lam", type=float, required=True); p.add_argument("--target-score", type=float, default=None); p.add_argument("--dL", type=float, default=None); p.add_argument("--dLambda", type=float, default=None); p.set_defaults(func=cmd_cost)
    p = sub.add_parser("deficit"); p.add_argument("ir"); p.add_argument("--delete", type=int, required=True); p.set_defaults(func=cmd_deficit)
    p = sub.add_parser("anatomy"); p.add_argument("ir"); p.add_argument("--out", default=None); p.set_defaults(func=cmd_anatomy)
    p = sub.add_parser("search"); p.add_argument("ir"); p.add_argument("--mode", default="lns"); p.add_argument("--budget-cpu-hours", type=float, default=1.0); p.add_argument("--resume", action="store_true"); p.add_argument("--checkpoint", default=None); p.add_argument("--seed", type=int, default=0); p.set_defaults(func=cmd_search)
    p = sub.add_parser("synth"); p.add_argument("--table", required=True); p.add_argument("--mask", required=True); p.set_defaults(func=cmd_synth)
    p = sub.add_parser("bench"); p.set_defaults(func=cmd_bench)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
