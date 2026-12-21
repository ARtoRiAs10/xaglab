# Changelog

All notable changes to xaglab are documented in this file.

## [0.1.0] — 2024-12-21

### Added
- GF(2) C++17 bit-packed engine (pybind11) with rank, solve, deficit,
  nullspace, and undo-stack checkpoint/rollback (~200× faster candidate
  re-evaluation than full re-elimination).
- Multi-output XAG IR with affine-form AND nodes, packed evaluation,
  fanout/dependency queries, live-set profiles, validation, JSON + binary
  serialization, stable SHA-256 hash.
- `.kmb`/`.kmx` kickmix parser → IR lifter; deterministic `.kmb`/`.kmx`
  emitter with bit-exact round-trip.
- Independent replay verifier (classical truth replay over all valid
  addresses) + mutation suite with 100% detection.
- Official verifier wrapper (read-only, never submits) + structured result
  record with provenance.
- Cost module: `lambda_eff`, `T_total`, `Q_total`, `score`, required-L table,
  sensitivity per CCX, go/no-go inequality.
- Anatomy / deficit tools (per-node D proxy, fanout histogram, live profile,
  parameter/constraint ratio).
- Deficit-driven LNS search with checkpoint/resume, tabu list, simulated
  annealing, D-trajectory logging, negative-results ledger.
- Small-block exact synthesis (GF(2) deficit-guided) and pysat feature-flagged
  SAT encoder stub.
- Sign-flip-chain generator, HMR scheduling/qubit allocation, phase-fixup
  tracker (framework).
- Co-design helpers: gauge/don't-care analysis, layout for arbitrary
  (R, B, C), refit wrapper.
- Benchmark: full public round-trip + timings.
- CLI with 11 subcommands: extract, emit, replay, verify, cost, deficit,
  anatomy, search, synth, bench, gauge.
- Docs: README, PERF.md (measured numbers), IR.md, LNS.md.
- Tests: 25 pytest unit/replay/mutation tests; `make test` < 10 min on 2 cores.
- Packaging: pyproject.toml, setup.py, console_scripts entry point.
- CI: GitHub Actions (lint + test + bench on Python 3.10/3.12).
- Dockerfile.

### Verified against public dfthcsos data
- Slot 0: 244 CCX (147 workspace + 97 output-product), replay PASS,
  official verify PASS.
- All 15 slots: 3220 CCX total, replay PASS on all slots, official verify
  PASS, score 244,110,052.71.

### Not yet implemented
- Exact small-block SAT synthesis wired to pysat (feature-flagged stub).
- Sign-flip-chain generator reproducing public slot0 from F alone.
- Multi-thread parallel LNS workers (single-threaded MVP).
- Complete phase fixup synthesis.
- Emitter X-conjugation / schedule-driven workspace reuse.
