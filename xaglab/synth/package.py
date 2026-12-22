"""Submission packager + pre-verify (#9).

Emits 15 .kmb files, checks width/live/workspace constraints, runs replay and
(optionally) the official verifier, writes a manifest, and refuses to package
if any check fails.  Never submits to Kaggle.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from xaglab.emit import emit_kmb
from xaglab.xag import XAGIR


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def circuit_level_peak_live(ops: list[dict], workspace: range | set | None = None) -> int:
    if workspace is None:
        workspace = range(46, 128)
    ws = set(workspace)
    active = set()
    peak = 0
    for op in ops:
        kind = op.get("kind")
        q = op.get("q", [])
        if kind == "CCX" and len(q) >= 3 and q[2] in ws:
            active.add(q[2])
        elif kind == "HMR" and q and q[0] in ws:
            active.discard(q[0])
        elif kind == "X" and q and q[0] in ws:
            active.add(q[0])
        peak = max(peak, len(active))
    return peak


def check_ir_circuit(ir: XAGIR, kmb_path: str, max_live: int = 82, width_cap: int = 128):
    checks = {}
    reasons = []
    # width from layout / ops
    maxq = -1
    for qs in ir.register_layout.values():
        for q in qs:
            maxq = max(maxq, q)
    for op in ir.ops:
        for q in op.get("q", []):
            maxq = max(maxq, q)
    width = maxq + 1 if maxq >= 0 else 0
    checks["width"] = width
    if width > width_cap:
        reasons.append(f"width {width} > {width_cap}")
    if not ir.ops:
        live = ir.max_live()
        checks["max_live"] = live
    else:
        live = circuit_level_peak_live(ir.ops)
        checks["max_live"] = live
        # Also record naive IR profile for diagnostics
        checks["ir_naive_live"] = ir.max_live()
    if live > max_live:
        reasons.append(f"max_live {live} > {max_live}")
    # syntax validation
    val = ir.validate(width=width_cap)
    if val:
        reasons.extend(val[:5])
    # replay self-consistency (workspace clean, selection unchanged, phase)
    try:
        from xaglab.verify.replay import replay_circuit

        res = replay_circuit(kmb_path, target=None, num_valid=min(1219, 1 << ir.m_sel), seed=1)
        checks["replay"] = bool(res.passed)
        if not res.passed:
            reasons.append(f"replay: {res.reason}")
    except Exception as exc:
        checks["replay"] = False
        reasons.append(f"replay error: {type(exc).__name__}: {exc}")
    return checks, reasons


@dataclass
class PackageResult:
    passed: bool = False
    out_zip: str | None = None
    manifest: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def package_slots(
    irs,
    out_zip: str,
    factorization: str | None = None,
    *,
    workdir: str | None = None,
    seed: int = 1,
    shots: int = 64,
    max_live: int = 82,
    verify_official: bool = True,
    allow_fail: bool = False,
    num_valid: int = 1219,
) -> PackageResult:
    if isinstance(irs, (str, Path)):
        d = Path(irs)
        if d.is_file():
            loaded = [XAGIR.from_json(path=str(d))]
        else:
            import re

            def _slot_key(path):
                m = re.search(r"(\d+)(?=\.ir\.json$)", path.name)
                return (int(m.group(1)) if m else 1 << 30, path.name)

            paths = sorted(d.glob("angle_k_*.ir.json"), key=_slot_key) or sorted(
                d.glob("*.ir.json"), key=_slot_key
            )
            loaded = [XAGIR.from_json(path=str(p)) for p in paths]
    else:
        loaded = list(irs)
    if not loaded:
        return PackageResult(passed=False, reasons=["no input IRs"])

    tmp = Path(workdir or tempfile.mkdtemp(prefix="xaglab_pkg_"))
    tmp.mkdir(parents=True, exist_ok=True)
    reasons: list[str] = []
    slots = []
    from xaglab.synth.pebble import PebbleConfig, apply_schedule, pebble

    for idx, ir in enumerate(loaded):
        kmb = tmp / f"angle_k_{idx}.kmb"
        if not ir.ops:
            try:
                cfg = PebbleConfig(max_live=max_live)
                res = pebble(ir, cfg)
                ir = apply_schedule(ir, res, cfg)
            except Exception as exc:
                reasons.append(f"slot {idx}: schedule failed: {type(exc).__name__}: {exc}")
                slots.append({"slot": idx, "passed": False, "error": str(exc)})
                continue
        loaded[idx] = ir
        try:
            emit_kmb(ir, str(kmb))
        except Exception as exc:
            reasons.append(f"slot {idx}: emit failed: {exc}")
            slots.append({"slot": idx, "passed": False, "error": str(exc)})
            continue
        checks, creasons = check_ir_circuit(ir, str(kmb), max_live=max_live)
        rec = {
            "slot": idx,
            "file": kmb.name,
            "sha256": _file_sha256(kmb),
            "ccx": sum(1 for o in ir.ops if o.get("kind") == "CCX"),
            "checks": checks,
            "passed": len(creasons) == 0,
            "reasons": creasons,
        }
        if creasons:
            reasons.extend(f"slot {idx}: {r}" for r in creasons)
        slots.append(rec)

    # Sequential family replay (forward+reverse, word registers carried)
    family_replay = None
    if len(slots) == 15:
        try:
            from xaglab.verify.replay import replay_family

            angle_words = None
            if factorization and Path(factorization).exists():
                import numpy as _np

                d = _np.load(factorization)
                if "angle_words" in d.files:
                    angle_words = d["angle_words"]
            fr = replay_family(
                str(tmp),
                angle_words=angle_words,
                num_valid=num_valid,
                shots_per_address=min(int(shots), 4),
                seed=seed,
            )
            family_replay = {"passed": bool(fr.passed), "reason": fr.reason}
            if not fr.passed:
                reasons.append(f"replay_family: {fr.reason}")
        except Exception as exc:
            family_replay = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            reasons.append(f"replay_family error: {type(exc).__name__}: {exc}")

    official = None
    if verify_official and factorization and Path(factorization).exists():
        try:
            shutil.copy2(factorization, tmp / "submission.npz")
            from xaglab.verify.official import gate

            passed, greasons, record = gate(
                str(tmp),
                factorization=str(tmp / "submission.npz"),
                seed=seed,
                shots_per_address=shots,
            )
            official = {
                "passed": bool(passed),
                "reasons": greasons,
                "status": record.status,
                "score": record.score,
                "lambda_eff": record.lambda_eff,
                "T_total": record.T_total,
                "Q_total": record.Q_total,
                "per_slot_L": record.per_slot_L,
                "circuit_sha256": record.circuit_sha256,
                "error": record.error,
            }
            if not passed:
                reasons.extend(f"official: {r}" for r in greasons)
                if record.error:
                    reasons.append(f"official error: {record.error}")
        except Exception as exc:
            official = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            reasons.append(f"official verify error: {type(exc).__name__}: {exc}")

    total_ccx = sum(s.get("ccx", 0) for s in slots)
    manifest = {
        "tool": "xaglab",
        "version": "0.1.0",
        "num_slots": len(loaded),
        "total_ccx": total_ccx,
        "score": (official or {}).get("score"),
        "slots": slots,
        "family_replay": family_replay,
        "official": official,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
    passed = len(reasons) == 0
    if passed or allow_fail:
        out = Path(out_zip)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for s in slots:
                p = tmp / s["file"]
                if p.exists():
                    zf.write(p, arcname=s["file"])
            zf.write(tmp / "manifest.json", arcname="manifest.json")
        return PackageResult(passed=passed, out_zip=str(out), manifest=manifest, reasons=reasons)
    return PackageResult(passed=False, out_zip=None, manifest=manifest, reasons=reasons)
