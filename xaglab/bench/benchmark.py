"""Benchmark: full public round-trip + timings.

Runs extract -> emit -> replay -> official verify on all 15 public slots and
reports measured timings and CCX counts.  Used by ``xaglab bench``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from xaglab.emit import emit_kmb
from xaglab.extract import lift_kmb
from xaglab.verify import (
    gate,
    replay_circuit,
    target_table_from_kickmix,
)


@dataclass
class SlotResult:
    slot: int
    ccx: int
    extract_ms: float
    emit_ms: float
    replay_ms: float
    replay_passed: bool
    official_passed: bool
    official_score: float | None = None


@dataclass
class BenchmarkReport:
    total_ccx: int
    expected_ccx: int
    pass_ccx: bool
    total_wall_ms: float
    per_slot: list[SlotResult] = field(default_factory=list)
    official_summary: dict | None = None


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def run_benchmark(
    circuits_dir: str = "/tmp/qcc_newout/cur_extract/dfthcsos",
    factorization: str | None = None,
    seed: int = 1,
    shots: int = 64,
    num_valid: int = 1219,
) -> BenchmarkReport | None:
    """Run the full public round-trip benchmark on all slots."""
    if factorization is None:
        factorization = f"{circuits_dir}/submission.npz"

    if not os.path.isdir(circuits_dir):
        return None

    t_total = _now_ms()
    per_slot: list[SlotResult] = []
    total_ccx = 0

    # Precompute kickmix reference targets once per slot (trusted behaviour)
    targets = {}
    for k in range(15):
        src = f"{circuits_dir}/angle_k_{k}.kmb"
        if not os.path.exists(src):
            return None
        targets[k] = target_table_from_kickmix(src, seed=seed, num_valid=num_valid)

    for k in range(15):
        src = f"{circuits_dir}/angle_k_{k}.kmb"
        if not os.path.exists(src):
            return None

        # --- extract ---
        t0 = _now_ms()
        ir = lift_kmb(src)
        extract_ms = _now_ms() - t0

        ccx = sum(1 for o in ir.ops if o["kind"] == "CCX")
        total_ccx += ccx

        # --- emit ---
        t0 = _now_ms()
        out_kmb = f"/tmp/bench_slot_{k}.kmb"
        emit_kmb(ir, out_kmb)
        emit_ms = _now_ms() - t0

        # --- replay ---
        t0 = _now_ms()
        res = replay_circuit(
            out_kmb, target=targets[k], num_valid=num_valid, shots_per_address=1, seed=seed
        )
        replay_ms = _now_ms() - t0

        per_slot.append(
            SlotResult(
                slot=k,
                ccx=ccx,
                extract_ms=extract_ms,
                emit_ms=emit_ms,
                replay_ms=replay_ms,
                replay_passed=res.passed,
                official_passed=False,
            )
        )

    # --- official verify on the round-tripped directory ---
    t0 = _now_ms()
    # Re-emit all slots into a temp dir for official verify
    import tempfile

    tmpdir = tempfile.mkdtemp(prefix="xaglab_bench_")
    for k in range(15):
        ir = lift_kmb(f"{circuits_dir}/angle_k_{k}.kmb")
        emit_kmb(ir, f"{tmpdir}/angle_k_{k}.kmb")
    # copy factorization
    import shutil

    shutil.copy(factorization, f"{tmpdir}/submission.npz")

    passed, reasons, rec = gate(
        tmpdir, factorization=f"{tmpdir}/submission.npz", seed=seed, shots_per_address=shots
    )
    official_ms = _now_ms() - t0

    for s in per_slot:
        s.official_passed = passed
        s.official_score = rec.score

    total_wall_ms = _now_ms() - t_total
    expected_ccx = 3220

    return BenchmarkReport(
        total_ccx=total_ccx,
        expected_ccx=expected_ccx,
        pass_ccx=(total_ccx == expected_ccx) and all(s.replay_passed for s in per_slot),
        total_wall_ms=total_wall_ms,
        per_slot=per_slot,
        official_summary={
            "passed": passed,
            "score": rec.score,
            "reasons": reasons,
            "official_ms": official_ms,
        }
        if rec
        else None,
    )


def format_report(report: BenchmarkReport) -> str:
    lines = [
        "=== xaglab benchmark (public round-trip) ===",
        f"total CCX: {report.total_ccx} (expected {report.expected_ccx})"
        f" -> {'PASS' if report.pass_ccx else 'FAIL'}",
        f"total wall: {report.total_wall_ms:.1f} ms",
        f"official verify: {'PASS' if (report.official_summary or {}).get('passed') else 'FAIL'}",
        f"official score: {(report.official_summary or {}).get('score')}",
        "",
        f"{'slot':>4} {'CCX':>6} {'extract(ms)':>12} {'emit(ms)':>10} {'replay(ms)':>12} {'replay':>8}",
    ]
    for s in report.per_slot:
        lines.append(
            f"{s.slot:>4} {s.ccx:>6} {s.extract_ms:>12.2f} {s.emit_ms:>10.2f} "
            f"{s.replay_ms:>12.2f} {str(s.replay_passed):>8}"
        )
    return "\n".join(lines)


def main() -> int:
    report = run_benchmark()
    if report is None:
        print("circuit files not found; skipping benchmark")
        return 0
    print(format_report(report))
    return 0 if report.pass_ccx else 1
