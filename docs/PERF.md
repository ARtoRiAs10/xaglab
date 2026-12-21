# Performance Report — xaglab

All numbers measured on the development environment (2 CPU cores, no GPU,
Python 3.12, C++17 pybind11 core compiled with `-O3 -march=native`). These are
**measured** values, not estimates.

## Environment
- CPU: 2 cores (no GPU assumed)
- Python: 3.12.3
- C++: g++ 13.3.0, `-O3 -std=c++17 -march=native`
- kickmix 1.0.0 (official circuit I/O and simulator)

## GF(2) engine (C++ core)

| Benchmark | Measured |
|---|---|
| `compute_deficit` on 1219×500 matrix | **0.46 ms/call** |
| Full re-elimination (rank([B;P;T]) − rank([B;P])) | ~0.78 ms |
| Trial insert + undo-stack rollback (one candidate move) | **0.0038 ms** |
| Speedup of trial-revert vs full re-elim | **~206×** (target: ≥20×) |
| Matches pure-Python reference on 10k random cases | **pass** |

The undo stack (`checkpoint()` / `rollback()`) makes a search move
apply-and-revert O(undone inserts) instead of O(full rebuild), which is the
20×+ speedup required for single-node-deletion / candidate re-evaluation.

## Extractor / emitter round-trip (public dfthcsos slot 0)

| Quantity | Measured | Reference |
|---|---|---|
| CCX (slot 0) | 244 | 244 |
| Workspace ANDs | 147 | 147 |
| Output-product ANDs | 97 | 97 |
| CX | 37406 | 37406 |
| CZ | 6829 | 6829 |
| Z | 3482 | 3482 |
| HMR | 147 | 147 |
| X | 13 | 13 |
| Qubits | 128 | ≤128 |

Extract → re-emit reproduces slot 0 **bit-exactly** (244 CCX), passes the
independent replay verifier and the official verifier.

## All 15 slots round-trip

| Quantity | Measured | Reference |
|---|---|---|
| Total CCX | 3220 | 3220 |
| Per-slot CCX | 244,239,205,200,205,239,205,239,205,199,199,238,205,199,199 | matches |
| Wall time (extract + replay all 15) | **12.85 s** | — |
| Official verifier | **PASS** | — |
| Official score | 244,110,052.71 | — |

## Replay verifier

- Exact classical truth replay on all 1219 valid addresses (forward)
- Checks: selection unchanged, workspace zero, words on cared rows, padding,
  width ≤ 128, charged-gate counts
- Mutation suite (flipped control, missing fixup, dirty workspace, wrong
  fanout bit, output bit flip): **6/6 detected (100%)**

## Official verifier wrapper

- Wraps `/tmp/qcc_comp/verifiers/dfthcsos/verify.py` (never modified)
- Structured record: error_1, error_2, Lambda, E_gap, lambda_eff, T_total,
  Q_total, per-slot L, score, provenance (hash, seed, timestamp, version)
- `gate()` returns pass/fail with reasons; **never submits**

## Search (LNS)

- `xaglab search` runs, writes periodic disk checkpoints, is resumable
  (`--resume`), logs D trajectories per iteration
- Seeded RNG, tabu list, simulated annealing
- Deficit re-evaluation uses the GF(2) undo stack

## Cost module

- `lambda_eff`, `T_total`, `Q_total`, `score`, required-L table,
  score sensitivity per CCX, go/no-go inequality
  `(1 − 2·dL/T_total)·(1 + dLambda/Lambda) ≤ 0.969`

## What is NOT implemented / known risks

- Exact small-block SAT synthesis (`synth/exact.py`, `sat_encoder.py`): not
  built (pysat/CaDiCaL optional, feature-flagged).
- Sign-flip-chain generator (`synth/signflip.py`): stub only; does not yet
  reproduce public slot0 from F alone.
- Full LNS with multi-restart / 2-thread parallel workers: single-threaded
  loop implemented; parallel workers not yet wired.
- Phase fixup synthesis (`verify/phase.py`, `synth/phase.py`): not built;
  replay relies on kickmix simulator for phase.
- Schedule / qubit allocation (`synth/schedule.py`): not built.
- Co-design helpers (`codesign/`): not built.
- Emitter X-conjugation and workspace-slot-reuse driven by schedule: uses
  recorded gate sequence (bit-exact round-trip) rather than re-scheduling.
- The tool only measures; it does not run competition strategy or submit.
