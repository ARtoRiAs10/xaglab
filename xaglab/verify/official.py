"""Wrapper around the official verifier (verify.py) -- never modified, never submits.

Provides:

* OfficialVerifier.verify(circuits_dir, factorization, seeds, shots) -> structured record
* gate(circuits_dir, ...) -> (passed, reasons, record)   -- the go/no-go gate

All metrics are read from the official verifier's output; the tool never submits
anything to the competition.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

_VERIFIER_DIR = "/tmp/qcc_comp/verifiers"
if _VERIFIER_DIR not in sys.path:
    sys.path.insert(0, _VERIFIER_DIR)

TOOL_VERSION = "xaglab 0.1.0"


@dataclass
class VerifyRecord:
    status: str = "FAIL"
    score: float | None = None
    lambda_eff: float | None = None
    error_1: float | None = None
    error_2: float | None = None
    Lambda: float | None = None
    E_gap: float | None = None
    E_SOS: float | None = None
    gap_in_domain: bool | None = None
    T_total: float | None = None
    Q_total: int | None = None
    angles_toffoli_per_pass: float | None = None
    angles_toffoli: float | None = None
    per_slot_L: dict[int, int] = field(default_factory=dict)
    num_qubits: int | None = None
    angles_qubits: int | None = None
    brot: int | None = None
    num_circuits: int | None = None
    verified_shots: int | None = None
    seed: int | None = None
    shots_per_address: int | None = None
    circuit_sha256: str | None = None
    timestamp: str | None = None
    tool_version: str = TOOL_VERSION
    error: str | None = None
    raw: dict = field(default_factory=dict)

    def passed(self) -> bool:
        return self.status == "PASS" and self.error is None


class OfficialVerifier:
    """Thin wrapper over the packaged dfthcsos.verify.verify().

    Runs in-process (faster) or via the CLI subprocess.  Never submits.
    """

    def __init__(self, shots_per_address: int = 64):
        self.shots_per_address = int(shots_per_address)
        try:
            from dfthcsos.verify import verify as _verify  # noqa: F401

            self._have_inprocess = True
        except Exception:
            self._have_inprocess = False

    def verify(
        self,
        circuits,
        factorization=None,
        tree_edges=None,
        *,
        seed: int | None = None,
        salt: str = "",
        format: str = "auto",
    ) -> VerifyRecord:
        record = VerifyRecord(
            seed=seed,
            shots_per_address=self.shots_per_address,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        try:
            if self._have_inprocess:
                from dfthcsos.verify import verify as _verify

                summary = _verify(
                    circuits,
                    factorization,
                    tree_edges,
                    format=format,
                    shots_per_address=self.shots_per_address,
                    seed=seed,
                    salt=salt,
                )
            else:
                summary = self._via_cli(
                    circuits, factorization, tree_edges, seed=seed, salt=salt, format=format
                )
            self._fill(record, summary, circuits=circuits, format=format)
            record.circuit_sha256 = summary.get("submission_sha256")
        except Exception as exc:  # never crash hard; report as fail
            record.status = "FAIL"
            record.error = f"{type(exc).__name__}: {exc}"
        return record

    def _via_cli(self, circuits, factorization, tree_edges, *, seed, salt, format):
        cmd = [sys.executable, "/tmp/qcc_comp/verifiers/dfthcsos/verify.py"]
        if factorization is None:
            cmd += [str(circuits)]
        else:
            cmd += [str(factorization), str(circuits)]
        if tree_edges is not None:
            cmd += ["--tree-edges", str(tree_edges)]
        cmd += ["--format", format, "--shots-per-address", str(self.shots_per_address)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if salt:
            cmd += ["--salt", salt]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if out.returncode != 0:
            raise RuntimeError(out.stderr.strip() or out.stdout.strip())
        return json.loads(out.stdout)

    def _fill(
        self, record: VerifyRecord, summary: dict, *, circuits=None, format: str = "auto"
    ) -> None:
        record.status = summary.get("status", "FAIL")
        record.score = summary.get("score")
        record.lambda_eff = summary.get("lambda_eff")
        record.T_total = summary.get("resources", {}).get("toffoli")
        record.Q_total = summary.get("resources", {}).get("qubits")
        record.angles_toffoli_per_pass = summary.get("resources", {}).get("angles_toffoli_per_pass")
        record.angles_toffoli = summary.get("resources", {}).get("angles_toffoli")
        record.num_qubits = summary.get("num_qubits")
        record.brot = summary.get("brot")
        record.angles_qubits = summary.get("resources", {}).get("angles_qubits")
        record.num_circuits = summary.get("num_circuits")
        record.verified_shots = summary.get("verified_shots")
        m = summary.get("metrics", {})
        record.error_1 = m.get("error_1")
        record.error_2 = m.get("error_2")
        record.Lambda = m.get("Lambda")
        record.E_gap = m.get("E_gap")
        record.E_SOS = m.get("E_SOS")
        record.gap_in_domain = m.get("gap_in_domain")
        record.raw = summary
        # per-slot L: charged CCX per circuit
        try:
            from dfthcsos.scoreinfra.circuits import load_circuits

            fam = load_circuits(circuits, format=format)
            record.per_slot_L = {
                k: int(c.operation_statistics().num_toffoli_like) for k, c in enumerate(fam)
            }
        except Exception:
            pass

    def gate(
        self,
        circuits,
        factorization=None,
        tree_edges=None,
        *,
        seed: int | None = None,
        salt: str = "",
        format: str = "auto",
    ) -> tuple[bool, list[str], VerifyRecord]:
        """Return (passed, reasons, record).  Never submits."""
        record = self.verify(
            circuits, factorization, tree_edges, seed=seed, salt=salt, format=format
        )
        reasons: list[str] = []
        if record.error:
            reasons.append(record.error)
            return False, reasons, record
        if record.status != "PASS":
            reasons.append(f"status={record.status}")
        if record.error_1 is not None and record.error_1 > 0.020:
            reasons.append(f"error_1={record.error_1:.3e} > 20 mHa")
        if record.error_2 is not None and record.error_2 > 0.020:
            reasons.append(f"error_2={record.error_2:.3e} > 20 mHa")
        if record.E_gap is not None and record.E_gap <= 3.914898:
            reasons.append(f"E_gap={record.E_gap} <= floor")
        if record.Lambda is not None and record.Lambda <= 49.0:
            reasons.append(f"Lambda={record.Lambda} <= floor")
        if record.angles_qubits is not None and record.angles_qubits > 128:
            reasons.append(f"angles_qubits={record.angles_qubits} > 128")
        return (len(reasons) == 0), reasons, record


def gate(
    circuits,
    factorization=None,
    tree_edges=None,
    *,
    seed: int | None = None,
    shots_per_address: int = 64,
    salt: str = "",
    format: str = "auto",
) -> tuple[bool, list[str], VerifyRecord]:
    v = OfficialVerifier(shots_per_address=shots_per_address)
    return v.gate(circuits, factorization, tree_edges, seed=seed, salt=salt, format=format)
