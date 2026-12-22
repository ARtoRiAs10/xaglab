"""Ablation framework (#8): automatic ΔCCX / ΔGM report per optimization toggle."""

from __future__ import annotations

from dataclasses import dataclass, field

from xaglab.synth.dc_merge import merge_dc
from xaglab.synth.pebble import PebbleConfig, pebble
from xaglab.xag import XAGIR

# Official chemistry cost surface for the current public picks.
# score = lambda_eff * T_total * Q_total; T_total = 2*L + T_rest.
_BASE_L = 3220
_LAMBDA_EFF = 46.862092552826674
_Q_TOTAL = 405
_T_REST = 6422.0
_INVSQRT_REF = 2077360.0
_DQI_REF = 24439372800000.0
_CHEM_REF = 3355599588.3155365
_INVSQRT_COST = 59357.140538603366
_DQI_COST = 304626614249.2581


def chemistry_cost(L: float) -> float:
    return _LAMBDA_EFF * (2.0 * float(L) + _T_REST) * _Q_TOTAL


def projected_gm(L: float, base_L: float | None = None, base_gm: float | None = None) -> float:
    # Keep the signature for backward compatibility; ignore old linear heuristic.
    L = float(L)
    if base_gm is not None and base_L is not None:
        # scale from a supplied verified baseline using the official cost ratio
        base_cost = chemistry_cost(base_L)
        cost = chemistry_cost(L)
        return float(base_gm) * (base_cost / cost) ** (1.0 / 3.0)
    chem = chemistry_cost(L)
    return (
        (_INVSQRT_REF / _INVSQRT_COST)
        * (_DQI_REF / _DQI_COST)
        * (_CHEM_REF / chem)
    ) ** (1.0 / 3.0)


@dataclass
class AblationRow:
    name: str
    ccx: int
    emitted_ccx: int
    max_live: int
    peak_live: int
    replay: str
    projected_gm: float | None
    projected_score: float | None = None
    extra_ccx: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "name": self.name,
            "ccx": self.ccx,
            "emitted_ccx": self.emitted_ccx,
            "max_live": self.max_live,
            "peak_live": self.peak_live,
            "replay": self.replay,
            "projected_gm": self.projected_gm,
            "projected_score": self.projected_score,
            "extra_ccx": self.extra_ccx,
            "notes": self.notes,
        }


def _replay_check(ir: XAGIR, sched_ops, valid_rows: int | None) -> str:
    if not sched_ops:
        return "SKIP"
    try:
        import os
        import tempfile

        from xaglab.emit import emit_kmb
        from xaglab.synth.pebble import ScheduleResult, apply_schedule
        from xaglab.truth import PackedTable
        from xaglab.verify.replay import replay_circuit

        sched = apply_schedule(ir, ScheduleResult(ops=sched_ops))
        fd, path = tempfile.mkstemp(suffix=".kmb")
        os.close(fd)
        try:
            emit_kmb(sched, path)
            nrows = valid_rows or (1 << ir.m_sel)
            tables = ir.evaluate_all()
            n = len(ir.nodes)
            target = [PackedTable(ir.m_sel, t) for t in tables[n:]]
            res = replay_circuit(
                path, target=target, num_valid=nrows, shots_per_address=1, seed=1
            )
            return "PASS" if res.passed else "FAIL"
        finally:
            os.unlink(path)
    except Exception as exc:
        return f"ERROR:{type(exc).__name__}"


def ablate(
    irs: list[XAGIR],
    toggles: list[str] | None = None,
    valid_rows: int = 1219,
    care_mask=None,
    max_live: int = 82,
    base_gm: float | None = None,
    base_L: float | None = None,
) -> list[AblationRow]:
    toggles = toggles or ["remat", "dc_merge", "cse", "su_order"]
    rows: list[AblationRow] = []

    base_ccx_ir = sum(len(ir.nodes) for ir in irs)

    def run(name, apply_dc, allow_remat, strategy, do_replay=False):
        work = [XAGIR.from_dict(ir.to_dict()) for ir in irs]
        merges = 0
        if apply_dc:
            merged = []
            for w in work:
                res = merge_dc(w, None, valid_rows=valid_rows, care_mask=care_mask)
                merges += res.ccx_saved
                merged.append(res.ir)
            work = merged
        ccx_ir = sum(len(w.nodes) for w in work)
        emitted = 0
        peak = 0
        extra = 0
        replay = "SKIP"
        notes = []
        for w in work:
            cfg = PebbleConfig(
                max_live=max_live,
                allow_remat=allow_remat,
                strategy=strategy,
                valid_rows=valid_rows,
            )
            res = pebble(w, cfg)
            emitted += res.ccx_count
            peak = max(peak, res.peak_live)
            extra += res.extra_ccx
            notes.extend(res.notes)
            if do_replay:
                r = _replay_check(w, res.ops, valid_rows)
                if replay == "SKIP":
                    replay = r
                elif replay != r:
                    replay = "MIXED"
        saved = base_ccx_ir - ccx_ir
        effective_L = (base_L if base_L is not None else _BASE_L) - saved
        gm = projected_gm(effective_L, base_L=base_L, base_gm=base_gm)
        score = chemistry_cost(effective_L)
        rows.append(
            AblationRow(
                name=name,
                ccx=ccx_ir,
                emitted_ccx=emitted,
                max_live=max(len(w.live_set_profile()) and w.max_live() for w in work)
                if work
                else 0,
                peak_live=peak,
                replay=replay,
                projected_gm=gm,
                projected_score=score,
                extra_ccx=extra,
                notes=sorted(set(notes))[:5],
            )
        )

    # baseline (no optimizations)
    run("baseline", False, False, "topo", do_replay=False)
    for t in toggles:
        if t == "dc_merge":
            run("dc_merge", True, False, "topo")
        elif t == "cse":
            run("cse", True, False, "topo")
        elif t == "remat":
            run("remat", False, True, "topo")
        elif t == "su_order":
            run("su_order", False, False, "su")
        else:
            run(t, False, False, "topo")
    # all combined
    run("all", True, True, "su")
    return rows
