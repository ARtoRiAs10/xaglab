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
    replay_family,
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
    if getattr(args, "incremental", False):
        from xaglab.synth.cache import CompileCache, cache_key

        cache = CompileCache(args.cache_dir)
        hit = cache.lookup(cache_key(ir, Path(args.out).suffix))
        if hit is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            import shutil

            shutil.copy2(hit, args.out)
            print(f"wrote {args.out} (cache hit)")
            return 0
        emit(ir, args.out)
        cache.store(ir, args.out, extra=Path(args.out).suffix)
        print(f"wrote {args.out} (cache miss)")
        return 0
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


def cmd_replay_family(args):
    angle_words = None
    if args.factorization:
        d = np.load(args.factorization)
        if "angle_words" in d.files:
            angle_words = d["angle_words"]
    res = replay_family(
        args.circuits_dir,
        angle_words=angle_words,
        num_valid=args.num_valid,
        shots_per_address=args.shots,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "passed": res.passed,
                "reason": res.reason,
                "details": res.details,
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
    if getattr(args, "from_verify", None):
        from xaglab.verify.cost import cost_from_verify

        try:
            parsed = cost_from_verify(args.from_verify)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2))
            return 1
        model = parsed.pop("model", None)
        out = dict(parsed)
        if model is not None:
            out["T_angles"] = model.T_angles
            out["T_total_model"] = model.T_total
            out["score_model"] = model.score
            out["sensitivity_per_ccx"] = model.score_sensitivity_per_ccx()
            if getattr(args, "dL", None) is not None:
                from xaglab.verify.cost import score_impact

                out["impact"] = score_impact(
                    model.L, args.dL, model.Q_total, model.T_rest, model.lambda_eff
                )
            if getattr(args, "target_score", None) is not None:
                out["required_L_for_target"] = model.required_L_for_target(args.target_score)
        print(json.dumps(out, indent=2, default=str))
        return 0
    if args.Q is None or args.Trest is None or args.L is None or args.lam is None:
        raise SystemExit("cost requires --Q --Trest --L --lambda or --from-verify")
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
    moves = None
    if args.move_classes:
        moves = tuple(m.strip() for m in args.move_classes.split(",") if m.strip())
    cfg = LNSConfig(
        seed=args.seed,
        budget_cpu_hours=args.budget_cpu_hours,
        checkpoint_path=args.checkpoint or "xaglab_lns.ckpt.json",
        log_path=args.log or "xaglab_lns.log.json",
        resume=args.resume,
        num_workers=2,
        enforce_d0=args.enforce_d0,
        max_its=args.max_its if args.max_its is not None else 100000,
        move_classes=moves or LNSConfig.move_classes,
    )
    if args.ir.endswith(".ir.json"):
        ir = XAGIR.from_json(path=args.ir)
    else:
        ir = lift_circuit(args.ir)
    valid_rows = int(args.valid_rows)
    care = CareMask.all_cared(ir.m_sel, ir.n_output_bits)
    naddrs = 1 << ir.m_sel
    for a in range(min(valid_rows, naddrs), naddrs):
        for o in range(ir.n_output_bits):
            care.set(a, o, False)
    tmp_kmb = tempfile.mktemp(suffix=".kmb")
    emit(ir, tmp_kmb)
    target = target_table_from_kickmix(
        tmp_kmb, seed=args.seed, num_valid=min(valid_rows, naddrs)
    )
    os.unlink(tmp_kmb)
    best, obj = run_lns(
        ir,
        target,
        care,
        seed=args.seed,
        budget_cpu_hours=args.budget_cpu_hours,
        checkpoint_path=cfg.checkpoint_path,
        resume=args.resume,
        enforce_d0=args.enforce_d0,
        move_classes=moves,
    )
    print("search best objective:", obj)
    print("best nodes:", len(best.nodes) if best else None)
    print("best hash:", best.stable_hash() if best else None)
    if args.out and best is not None:
        best.to_json(args.out)
        print("wrote", args.out)
    if getattr(args, "validate_replay", False) and best is not None:
        from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

        pr = pebble(best, PebbleConfig(max_live=cfg.wmax, valid_rows=valid_rows))
        sched = apply_schedule(best, pr)
        tmpv = tempfile.mktemp(suffix=".kmb")
        emit(sched, tmpv)
        rv = replay_circuit(
            tmpv, target=target, num_valid=min(valid_rows, naddrs), seed=args.seed
        )
        os.unlink(tmpv)
        print("validated replay:", rv.passed, rv.reason)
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


def cmd_pebble(args):
    ir = _load_ir(args.ir)
    from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

    cfg = PebbleConfig(
        max_live=args.max_live,
        allow_remat=(args.remat != "none"),
        strategy=args.strategy,
        valid_rows=args.valid_rows,
    )
    res = pebble(ir, cfg)
    sched = apply_schedule(ir, res, cfg)
    if args.out:
        sched.to_json(args.out)
    summary = res.summary()
    summary["out"] = args.out
    summary["validation"] = sched.validate(width=128)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_merge_dc(args):
    ir = _load_ir(args.ir)
    prev = None
    if args.prev_word:
        prev = np.load(args.prev_word)
    care = None
    from xaglab.synth.dc_merge import merge_dc

    res = merge_dc(ir, prev, valid_rows=args.valid_rows, care_mask=care)
    if args.out:
        res.ir.to_json(args.out)
    report = res.to_report()
    if getattr(args, "emit_kmb", None):
        from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

        cfg = PebbleConfig(max_live=args.max_live, valid_rows=args.valid_rows)
        pr = pebble(res.ir, cfg)
        sched = apply_schedule(res.ir, pr, cfg)
        emit(sched, args.emit_kmb)
        if args.out:
            sched.to_json(args.out)
        report["emitted_ccx"] = pr.ccx_count
        report["emitted_peak_live"] = pr.peak_live
        report["emitted_mode"] = pr.mode
        report["emitted_kmb"] = args.emit_kmb
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


def cmd_schedule(args):
    ir = _load_ir(args.ir)
    from xaglab.synth.schedule import schedule_with_pressure

    sched, res = schedule_with_pressure(
        ir,
        max_live=args.max_live,
        strategy=args.strategy,
        trace_path=args.trace,
        valid_rows=args.valid_rows,
    )
    if args.out:
        sched.to_json(args.out)
    summary = res.summary()
    summary["out"] = args.out
    summary["trace"] = args.trace
    print(json.dumps(summary, indent=2))
    return 0


def cmd_cse(args):
    from xaglab.synth.cse import cse_slots

    irs = [_load_ir(p) for p in args.irs]
    res = cse_slots(irs, valid_rows=args.valid_rows)
    outd = Path(args.out_dir) if args.out_dir else None
    emitted = []
    if args.emit_dir:
        from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

        emd = Path(args.emit_dir)
        emd.mkdir(parents=True, exist_ok=True)
        for i, ir in enumerate(res.irs):
            cfg = PebbleConfig(max_live=args.max_live, valid_rows=args.valid_rows)
            pr = pebble(ir, cfg)
            sched = apply_schedule(ir, pr, cfg)
            emit(sched, str(emd / f"slot_{i}.kmb"))
            emitted.append(
                {"slot": i, "mode": pr.mode, "ccx": pr.ccx_count, "peak_live": pr.peak_live}
            )
    if outd:
        outd.mkdir(parents=True, exist_ok=True)
        for i, ir in enumerate(res.irs):
            ir.to_json(str(outd / f"slot_{i}.ir.json"))
    summary = res.summary()
    if emitted:
        summary["emitted"] = emitted
        summary["total_emitted_ccx"] = sum(e["ccx"] for e in emitted)
    if args.report:
        Path(args.report).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def cmd_analyze_carry(args):
    from xaglab.synth.carry import analyze_carry

    ir = _load_ir(args.ir)
    rep = analyze_carry(ir)
    d = rep.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(d, indent=2))
    print(json.dumps(d, indent=2))
    return 0


def cmd_ablate(args):
    from xaglab.synth.ablate import ablate

    path = Path(args.ir)
    if path.is_dir():
        paths = sorted(path.glob("*.ir.json"))
        irs = [XAGIR.from_json(path=str(p)) for p in paths]
    else:
        irs = [_load_ir(str(path))]
    toggles = [t.strip() for t in args.toggles.split(",") if t.strip()]
    rows = ablate(
        irs,
        toggles=toggles,
        valid_rows=args.valid_rows,
        max_live=args.max_live,
    )
    table = [r.to_dict() for r in rows]
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=2))
    print(json.dumps(table, indent=2))
    return 0


def cmd_package(args):
    from xaglab.synth.package import package_slots

    irs_arg = args.irs
    res = package_slots(
        irs_arg,
        args.out,
        factorization=args.factorization,
        seed=args.seed,
        shots=args.shots,
        max_live=args.max_live,
        verify_official=not args.no_official,
        allow_fail=args.allow_fail,
    )
    print(json.dumps({
        "passed": res.passed,
        "out_zip": res.out_zip,
        "reasons": res.reasons,
        "total_ccx": res.manifest.get("total_ccx"),
        "score": res.manifest.get("score"),
    }, indent=2))
    return 0 if res.passed else 1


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
    p.add_argument("--incremental", action="store_true")
    p.add_argument("--cache-dir", default=".xaglab_cache")
    p.set_defaults(func=cmd_emit)
    p = sub.add_parser("replay-family")
    p.add_argument("circuits_dir")
    p.add_argument("--factorization", default=None)
    p.add_argument("--num-valid", type=int, default=1219)
    p.add_argument("--shots", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_replay_family)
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
    p.add_argument("--Q", type=int, default=None)
    p.add_argument("--Trest", type=float, default=None)
    p.add_argument("--L", type=float, default=None)
    p.add_argument("--lambda", dest="lam", type=float, default=None)
    p.add_argument("--target-score", type=float, default=None)
    p.add_argument("--dL", type=float, default=None)
    p.add_argument("--dLambda", type=float, default=None)
    p.add_argument("--from-verify", default=None)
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
    p.add_argument("--log", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    p.add_argument("--valid-rows", type=int, default=1219)
    p.add_argument("--max-its", type=int, default=None)
    p.add_argument("--move-classes", default=None)
    p.add_argument("--validate-replay", action="store_true")
    p.add_argument("--enforce-d0", dest="enforce_d0", action="store_true", default=True)
    p.add_argument("--allow-d-gt0", dest="enforce_d0", action="store_false")
    p.set_defaults(func=cmd_search)
    p = sub.add_parser("synth")
    p.add_argument("--table", required=True)
    p.add_argument("--mask", required=True)
    p.set_defaults(func=cmd_synth)
    p = sub.add_parser("pebble")
    p.add_argument("ir")
    p.add_argument("--max-live", type=int, default=82)
    p.add_argument("--remat", choices=["auto", "none"], default="auto")
    p.add_argument("--strategy", default="su")
    p.add_argument("--valid-rows", type=int, default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_pebble)
    p = sub.add_parser("merge-dc")
    p.add_argument("ir")
    p.add_argument("--prev-word", default=None)
    p.add_argument("--valid-rows", type=int, default=1219)
    p.add_argument("--out", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--emit-kmb", default=None)
    p.add_argument("--max-live", type=int, default=82)
    p.set_defaults(func=cmd_merge_dc)
    p = sub.add_parser("schedule")
    p.add_argument("ir")
    p.add_argument("--max-live", type=int, default=82)
    p.add_argument("--strategy", default="su")
    p.add_argument("--valid-rows", type=int, default=None)
    p.add_argument("--trace", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_schedule)
    p = sub.add_parser("cse")
    p.add_argument("irs", nargs="+")
    p.add_argument("--valid-rows", type=int, default=1219)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--emit-dir", default=None)
    p.add_argument("--max-live", type=int, default=82)
    p.add_argument("--report", default=None)
    p.set_defaults(func=cmd_cse)
    p = sub.add_parser("analyze-carry")
    p.add_argument("ir")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_analyze_carry)
    p = sub.add_parser("ablate")
    p.add_argument("ir")
    p.add_argument("--toggles", default="remat,dc_merge,cse,su_order")
    p.add_argument("--valid-rows", type=int, default=1219)
    p.add_argument("--max-live", type=int, default=82)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_ablate)
    p = sub.add_parser("package")
    p.add_argument("--irs", required=True)
    p.add_argument("--factorization", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--shots", type=int, default=64)
    p.add_argument("--max-live", type=int, default=82)
    p.add_argument("--no-official", action="store_true")
    p.add_argument("--allow-fail", action="store_true")
    p.set_defaults(func=cmd_package)
    p = sub.add_parser("bench")
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("gauge")
    p.set_defaults(func=cmd_gauge)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
