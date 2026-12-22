"""Tests for the improvement-suite features (#1-#11)."""

import json
import os
import tempfile
import zipfile

import numpy as np
import pytest

from xaglab.emit import emit_kmb
from xaglab.synth.ablate import ablate
from xaglab.synth.cache import CompileCache, cache_key
from xaglab.synth.carry import analyze_carry
from xaglab.synth.cse import cse_slots
from xaglab.synth.dc_merge import merge_dc
from xaglab.synth.lns import LNS, LNSConfig
from xaglab.synth.package import package_slots
from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble
from xaglab.synth.phase import (
    AffinePhaseTracker,
    synthesize_phase_corrections,
)
from xaglab.synth.signflip import generate
from xaglab.truth import CareMask, MultiTable, PackedTable
from xaglab.verify.cost import cost_from_verify, score_impact
from xaglab.verify.phase import check_phase_ir
from xaglab.verify.replay import replay_circuit
from xaglab.xag import XAGIR, AffineForm

SLOT0 = "/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb"


def _small_ir():
    ir = XAGIR(m_sel=3, n_output_bits=35)
    ir.add_node(AffineForm(addr_mask=1), AffineForm(addr_mask=2))
    ir.add_node(AffineForm(addr_mask=1), AffineForm(addr_mask=2))  # duplicate
    ir.add_node(AffineForm(addr_mask=1), AffineForm(addr_mask=4))
    ir.add_node(AffineForm(node_mask=1), AffineForm(node_mask=2))  # a0&a1&a2
    ir.set_output(0, AffineForm(node_mask=8))
    ir.set_output(1, AffineForm(node_mask=3))
    return ir


def test_dc_merge_duplicate_idempotent():
    ir = _small_ir()
    before = ir.evaluate_all()[len(ir.nodes):]
    r = merge_dc(ir, None, valid_rows=8)
    assert r.ccx_saved >= 1
    assert not r.ir.validate()
    after = r.ir.evaluate_all()[len(r.ir.nodes):]
    for a, b in zip(before, after):
        assert np.array_equal(a, b)
    r2 = merge_dc(r.ir, None, valid_rows=8)
    assert r2.ccx_saved == 0


def test_pebble_fresh_compiles_and_replays():
    ir = _small_ir()
    cfg = PebbleConfig(max_live=12)
    res = pebble(ir, cfg)
    assert res.mode == "fresh"
    assert res.peak_live <= 12
    sched = apply_schedule(ir, res, cfg)
    fd, path = tempfile.mkstemp(suffix=".kmb")
    os.close(fd)
    try:
        emit_kmb(sched, path)
        tables = ir.evaluate_all()
        n = len(ir.nodes)
        target = [PackedTable(ir.m_sel, t) for t in tables[n:]]
        rep = replay_circuit(path, target=target, num_valid=8, seed=1)
        assert rep.passed, rep.reason
    finally:
        os.unlink(path)


@pytest.mark.skipif(not os.path.exists(SLOT0), reason="public circuits unavailable")
def test_pebble_preserves_public_slot0():
    from xaglab.extract import lift_circuit

    ir = lift_circuit(SLOT0)
    res = pebble(ir, PebbleConfig(max_live=82))
    assert res.mode == "preserved"
    assert res.ccx_count == 244
    assert res.peak_live <= 82


def test_schedule_pressure_trace(tmp_path):
    from xaglab.synth.schedule import schedule_with_pressure

    ir = _small_ir()
    tp = tmp_path / "trace.json"
    sched, res = schedule_with_pressure(ir, max_live=12, trace_path=str(tp))
    assert res.peak_live <= 12
    data = json.loads(tp.read_text())
    assert data["max_live"] == 12
    assert "trace" in data and sched.ops


def test_cost_from_verify_and_impact():
    payload = {
        "status": "PASS",
        "score": 1.0 * 6440.0 * 128,
        "lambda_eff": 1.0,
        "resources": {
            "toffoli": 6440.0,
            "qubits": 128,
            "angles_toffoli_per_pass": 3220,
        },
        "metrics": {"Lambda": 1.0, "E_gap": 1.0},
    }
    parsed = cost_from_verify(payload)
    assert parsed["reproduced_score"] == pytest.approx(0.0, abs=1e-6)
    imp = score_impact(100.0, 1.0, 128, 0.0, 2.0)
    assert imp["delta_score"] == pytest.approx(2.0 * 2.0 * 128)


def test_cse_slots():
    a = _small_ir()
    b = _small_ir()
    res = cse_slots([a, b], valid_rows=8)
    assert res.total_nodes_after < res.total_nodes_before
    assert all(not ir.validate() for ir in res.irs)


def test_analyze_carry_reports():
    ir = _small_ir()
    rep = analyze_carry(ir)
    d = rep.to_dict()
    assert d["enabled_by_default"] is False
    assert "shared_subexpression_candidates" in d


def test_incremental_cache(tmp_path):
    ir = _small_ir()
    cache = CompileCache(str(tmp_path / "cache"))
    out = tmp_path / "a.kmb"
    emit_kmb(ir, str(out))
    key = cache.store(ir, str(out), extra=".kmb")
    assert cache.lookup(key) is not None
    assert cache_key(ir, ".kmb") == key
    # second identical run should be a cache hit
    assert cache.lookup(cache_key(ir, ".kmb")) is not None


def test_ablation_baseline_row():
    ir = _small_ir()
    rows = ablate([ir], toggles=["dc_merge", "su_order"], valid_rows=8, max_live=12)
    assert rows[0].name == "baseline"
    assert rows[0].ccx == len(ir.nodes)
    assert any(r.name == "all" for r in rows)


def test_package_single_slot(tmp_path):
    ir = _small_ir()
    out = tmp_path / "sub.zip"
    res = package_slots([ir], str(out), verify_official=False)
    assert res.passed, res.reasons
    assert out.exists()
    with zipfile.ZipFile(out) as zf:
        assert "manifest.json" in zf.namelist()
        assert "angle_k_0.kmb" in zf.namelist()


def test_lns_enforces_d0_and_deletes_redundant_node(tmp_path):
    ir = _small_ir()
    # target = current semantics on all 8 rows
    tables = ir.evaluate_all()
    n = len(ir.nodes)
    target = [PackedTable(ir.m_sel, t) for t in tables[n:]]
    care = CareMask.all_cared(ir.m_sel, ir.n_output_bits)
    cfg = LNSConfig(
        seed=1,
        max_its=25,
        budget_cpu_hours=1.0,
        checkpoint_path=str(tmp_path / "ckpt.json"),
        log_path=str(tmp_path / "log.json"),
        ledger_path=str(tmp_path / "ledger.jsonl"),
        num_workers=1,
        enforce_d0=True,
    )
    lns = LNS(ir, target, care, cfg)
    assert lns.objective(ir)[1] == 0
    best, obj = lns.run()
    assert obj[1] == 0
    assert len(best.nodes) < len(ir.nodes)
    assert lns._tables_match_target(best)


def test_phase_checker_and_fixups():
    ir = XAGIR(m_sel=3, n_output_bits=1)
    ir.add_node(AffineForm(addr_mask=1), AffineForm(const=1))
    ir.set_output(0, AffineForm(node_mask=1))
    tr = AffinePhaseTracker(ir)
    form, ok = tr.node_affine_representation(0)
    assert ok and form.addr_mask == 1
    ops, notes = synthesize_phase_corrections(ir, [0], [0])
    assert notes[0]["ok"]
    assert ops and ops[0]["kind"] == "Z"


@pytest.mark.skipif(not os.path.exists(SLOT0), reason="public circuits unavailable")
def test_symbolic_phase_checker_catches_missing_fixup():
    from xaglab.extract import lift_circuit

    ir = lift_circuit(SLOT0)
    assert check_phase_ir(ir, valid_rows=1219).passed
    for i, o in enumerate(ir.ops):
        if o["kind"] == "Z" and o.get("b") is not None:
            del ir.ops[i]
            break
    assert not check_phase_ir(ir, valid_rows=1219).passed


@pytest.mark.skipif(
    not os.path.exists("/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_2.kmb"),
    reason="public circuits unavailable",
)
def test_fresh_pebble_real_merged_ir_phase_and_live():
    from xaglab.extract import lift_circuit

    ir = lift_circuit("/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_2.kmb")
    r = merge_dc(ir, None, valid_rows=1219)
    assert r.ccx_saved == 1
    assert r.ir.ops == []  # merged IR must not carry stale gate ops
    res = pebble(r.ir, PebbleConfig(max_live=82))
    assert res.mode == "fresh"
    assert res.peak_live <= 82
    sched = apply_schedule(r.ir, res)
    assert not sched.validate(width=128)
    assert check_phase_ir(sched, valid_rows=1219).passed


def test_dc_merge_clears_stale_ops():
    ir = _small_ir()
    ir.ops = [{"kind": "CCX", "q": [0, 1, 46], "b": None, "step": 0, "node": 0}]
    r = merge_dc(ir, None, valid_rows=8)
    assert r.ccx_saved >= 1
    assert r.ir.ops == []


def test_longer_d0_lns_budget(tmp_path):
    ir = _small_ir()
    tables = ir.evaluate_all()
    n = len(ir.nodes)
    target = [PackedTable(ir.m_sel, t) for t in tables[n:]]
    care = CareMask.all_cared(ir.m_sel, ir.n_output_bits)
    cfg = LNSConfig(
        seed=7,
        max_its=100,
        budget_cpu_hours=1.0,
        checkpoint_path=str(tmp_path / "ckpt2.json"),
        log_path=str(tmp_path / "log2.json"),
        ledger_path=str(tmp_path / "ledger2.jsonl"),
        num_workers=1,
        enforce_d0=True,
    )
    lns = LNS(ir, target, care, cfg)
    best, obj = lns.run()
    assert obj[1] == 0
    assert lns._tables_match_target(best)
    assert len(best.nodes) < len(ir.nodes)


def test_signflip_generate_small():
    m = 3
    d0 = np.zeros(8, dtype=bool)
    d1 = np.zeros(8, dtype=bool)
    for a in range(8):
        d0[a] = bool(((a >> 0) & 1) & ((a >> 1) & 1))
        d1[a] = bool(((a >> 0) & 1) & ((a >> 1) & 1) & ((a >> 2) & 1))
    F = MultiTable([PackedTable.from_dense(m, d0), PackedTable.from_dense(m, d1)])
    res = generate(F, care=CareMask.all_cared(m, 2))
    assert not res.ir.validate()
    tables = res.ir.evaluate_all()
    n = len(res.ir.nodes)
    for b in range(2):
        got = np.array(
            [bool(int((tables[n + b][a >> 6] >> (a & 63)) & 1)) for a in range(8)]
        )
        assert np.array_equal(got, F.tables[b].to_dense())


@pytest.mark.skipif(not os.path.exists("/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb"), reason="public circuits unavailable")
def test_replay_family_sequential_public():
    from xaglab.verify.replay import replay_family

    d = "/tmp/qcc_newout/cur_extract/dfthcsos"
    res = replay_family(d, shots_per_address=1, num_valid=256, seed=1)
    assert res.passed, res.reason
    assert res.details["n_circuits"] == 15


@pytest.mark.skipif(not os.path.exists("/tmp/exp_zero_ccx/angle_k_0.kmb"), reason="experiment family unavailable")
def test_replay_family_catches_bad_phase():
    from xaglab.verify.replay import replay_family

    res = replay_family("/tmp/exp_zero_ccx", shots_per_address=2, num_valid=1219, seed=1)
    assert not res.passed
    assert "phase" in (res.reason or "").lower() or "uncorrected" in (res.reason or "").lower()


def test_word_symbolic_zero_detection():
    from xaglab.synth.symbolic import (
        WordForm,
        product_identically_zero,
    )

    assert product_identically_zero(WordForm(0, 1), WordForm(1, 1))  # a & !a
    assert product_identically_zero(WordForm(0, 0), WordForm(0, 1))  # 0 & a
    assert not product_identically_zero(WordForm(0, 1), WordForm(0, 2))


def test_nullspace_cascade_synthetic_duplicate():
    from xaglab.synth.nullspace import cascade_nullspace, find_linear_rewrites

    ir = _small_ir()
    rw = find_linear_rewrites(ir, valid_rows=8)
    assert rw
    res = cascade_nullspace(ir, valid_rows=8, max_rewrites=1)
    assert res.n_after < res.n_before
    assert res.ccx_saved >= 1


def test_phase_aware_zero_gadget_removal_synthetic():
    from xaglab.synth.gadget import find_zero_gadgets, phase_aware_simplify

    ir = XAGIR(m_sel=1, n_output_bits=1)
    ir.add_node(AffineForm(addr_mask=1), AffineForm(addr_mask=1, const=1))
    ir.ops = [{"kind": "CCX", "q": [0, 1, 2], "b": None, "step": 0, "node": 0}]
    assert find_zero_gadgets(ir) == [0]
    res = phase_aware_simplify(ir)
    assert res.removed_nodes == [0]
    assert res.removed_ops == 1


def test_other_tasks_score_models():
    from xaglab.verify.other_tasks import (
        dqi_repetition_factor,
        dqi_score,
        gm_from_costs,
        invsqrt_score,
    )

    assert invsqrt_score(36, 1668.0) == pytest.approx(36 * 1668.0)
    assert dqi_repetition_factor(0.0) == 1.0
    assert dqi_repetition_factor(1 / 64) > 1.0
    assert dqi_score(900, 318000.0, 0.0) == pytest.approx(900**2 * 318000.0)
    assert gm_from_costs(60000.0, 3.0e11, 2.44e8) > 0
