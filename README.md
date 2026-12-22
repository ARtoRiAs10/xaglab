# xaglab

[![CI](https://github.com/ARtoRiAs10/xaglab/actions/workflows/ci.yml/badge.svg)](https://github.com/ARtoRiAs10/xaglab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://isocpp.org/)

A standalone XOR-AND-graph (XAG) loader-compiler toolkit for designing,
searching, emitting, and verifying 7-bit angle loaders for the Kaggle
competition **google-verifiable-quantum-circuit-compilation** (task **dfthcsos**).

> ⚠️ **This tool only measures.** It does **not** run competition strategy and
> never submits anything to Kaggle or any external service.

## What it does

xaglab is a working environment for XAG circuits implementing
`ANGLE_k: |a>|z> → |a>|z XOR delta[k,a]>`, where `delta[0]=batch[0]` and
`delta[k]=batch[k]^batch[k-1]`.

It provides:

- **GF(2) C++ engine** (pybind11) — bit-packed `uint64` matrices up to ~2048×600,
  incremental row insertion, rank, solve, nullspace, and an undo-stack for
  checkpoint/rollback so search moves can be applied and reverted cheaply.
- **Multi-output XAG IR** — ordered AND nodes with affine forms, packed
  evaluation over all addresses, fanout/dependency queries, live-set profiles,
  validation, and JSON + binary serialization with a stable SHA-256 hash.
- **Extractor + emitter** — parses public `.kmb`/`.kmx` kickmix circuits,
  lifts them to IR, and re-emits bit-exactly. Reproduces public slot0
  (**244 CCX**, 147 workspace + 97 output-product ANDs) and all 15 slots
  (**3220 CCX total**).
- **Independent replay verifier** — classical truth replay on all valid
  addresses, checks selection/workspace/padding/width/charged-gate counts.
- **Official verifier wrapper** — runs the packaged `verify.py` read-only,
  parses structured results (`error_1`, `error_2`, `Lambda`, `E_gap`,
  `lambda_eff`, `T_total`, `Q_total`, per-slot `L`, `score`), never submits.
- **Cost module** — `lambda_eff`, `T_total`, `Q_total`, `score`, required-L
  table, score sensitivity per CCX saved, go/no-go inequality.
- **LNS search** — deficit-driven large-neighborhood search with checkpoint /
  resume, tabu list, simulated annealing, D-trajectory logging, and a
  negative-results ledger.
- **Co-design helpers** — gauge/don't-care analysis, layout utilities for
  arbitrary `(R, B, C)`, and a thin wrapper around official refit weights.
- **CLI** — `extract`, `emit`, `replay`, `verify`, `cost`, `deficit`,
  `anatomy`, `search`, `synth`, `bench`, `gauge`.

## Package layout

```
xaglab/
  truth.py       packed truth tables, care masks, ANF/Mobius, Walsh, Hamming
  gf2.py         Python wrapper over the C++ GF(2) engine
  xag.py         multi-output XAG IR
  extract/       .kmb/.kmx parser -> IR lifter
  synth/         exact.py, sat_encoder.py, signflip.py, lns.py,
                 schedule.py, phase.py
  emit/kickmix.py deterministic .kmb/.kmx emitter
  verify/        replay.py, official.py, cost.py, phase.py
  codesign/{gauge.py, table.py, refit.py}
  bench/benchmark.py
  cpp/gf2_core.cpp C++17 GF(2) bit-packed core
  cli.py, tests/, docs/
```

## Problem contract (encoded exactly)

- `J=5` word registers of `brot=7` bits (35 word qubits).
- Selection register: `ceil(log2(A))` qubits, `A = 76 + R*B`
  (public: `R=9, B=127, C=45 → A=1219`, 11 selection qubits).
- `Wmax = 128 − m_sel − 35 = 82` for the public table.
- `delta[0]=batch[0]`, `delta[k]=batch[k]^batch[k-1]`.
- Workspace starts/ends `|0>`, selection unchanged, padding words zero.
- Charged: `CCX`, `CCZ`, `CSWAP` (conditioned charged only when condition set).
  Free: `X`, `CX`, `CZ`, `Z`, `HMR`, `NEG`, conditioned diagonal.
  `Z_POW` forbidden.
- Rows `0..A-1` valid; rows `A..2^m_sel-1` don't-care
  (public table has 2,329 free entries).
- Cost: `L = charged CCX/pass`, `T_angles = 2L`,
  `T_total = T_angles + T_rest`, `score = lambda_eff * T_total * Q_total`.
- Reference: slot0 = 244 CCX; all 15 slots = 3220 CCX.

## Quick start

### Install

```bash
# Clone
git clone git@github-ARtoRiAs10:ARtoRiAs10/xaglab.git
cd xaglab

# Install (builds the C++ GF(2) core)
make install        # pip install --break-system-packages -e .

# Or build only
make build          # python3 setup.py build_ext --inplace
```

### Benchmark (full public round-trip)

```bash
make bench
# total CCX: 3220 (expected 3220) -> PASS
# official verify: PASS
# official score: 244110052.71...
```

This extracts all 15 public slots, re-emits them, replays each against the
kickmix reference, and runs the official verifier.

### CLI

```bash
xaglab extract   <kmb>              -> ir.json + anatomy report
xaglab emit      <ir.json>          -> .kmb
xaglab replay    <kmb|ir> --table <table.npz>
xaglab verify    <kmb|ir> --official --seeds N
xaglab cost      --Q --Trest --L --lambda ...
xaglab deficit   <ir.json> --delete <node>
xaglab anatomy   <ir.json>
xaglab search    <ir.json> --mode lns --budget-cpu-hours X --resume
xaglab synth     --table F.npy --mask M.npy
xaglab bench
xaglab gauge
```

Example — extract slot0 and verify:

```bash
xaglab extract /tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb --out /tmp/slot0.ir.json
xaglab verify /tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb \
    --factorization /tmp/qcc_newout/cur_extract/dfthcsos/submission.npz --seed 1
```

## Testing

```bash
make test        # pytest, < 10 min on 2 cores
```

25 unit / replay / mutation tests pass. The mutation suite catches flipped
controls, missing fixups, dirty workspaces, wrong fanout bits, and output bit
flips with **100% detection**.

## Performance

See [`docs/PERF.md`](docs/PERF.md) for measured numbers (not estimates).

Key results:
- `compute_deficit` on 1219×500: **0.46 ms/call**
- Trial-insert + undo-stack rollback vs full re-elim: **~200× speedup**
- Slot0 round-trip: **244 CCX** (reference match)
- All 15 slots: **3220 CCX** (reference match), official verifier **PASS**

## Determinism

Every run takes a seed. Identical seed + inputs → identical output hash
(`ir.stable_hash()` uses canonical JSON + SHA-256). The LNS search uses a
seeded RNG and writes periodic checkpoints to disk for resumability.

## Negative-results ledger

Search runs that end without improvement append a ledger entry
(config, budget, best D, hash) automatically — configurable via
`--ledger-path`.

## What is NOT implemented

See [`docs/PERF.md`](docs/PERF.md) "What is NOT implemented / known risks":

- Exact small-block SAT synthesis (pysat feature-flagged stub)
- Sign-flip-chain generator reproducing public slot0 from F alone
- Multi-thread parallel LNS workers (worker skeleton present)
- Complete phase fixup synthesis
- Emitter X-conjugation / schedule-driven workspace reuse

These are tracked as known gaps, not bugs. See
[`IMPROVEMENT_SUGGESTIONS.md`](IMPROVEMENT_SUGGESTIONS.md) for the full
prioritized improvement proposal, specifications, CLI sketches, and acceptance
tests for closing them.

## Project status

| Area | Status |
|------|--------|
| GF(2) C++ engine | ✅ complete + tested |
| XAG IR + evaluator + validator | ✅ complete + tested |
| Extractor + emitter | ✅ complete, bit-exact round-trip |
| Replay verifier + mutation tests | ✅ complete, 100% detection |
| Official verifier wrapper | ✅ complete, never submits |
| Cost module | ✅ complete |
| Anatomy / deficit tools | ✅ complete |
| LNS search (MVP) | ✅ checkpoint/resume + D logging |
| CLI | ✅ all 11 subcommands |
| Docs | ✅ README, PERF.md, IR.md, LNS.md |
| CI (GitHub Actions) | ✅ lint + test + bench |
| Packaging (pyproject + setup.py) | ✅ |
| Docker | ✅ |

## License

MIT — see [`LICENSE`](LICENSE).

## Citation

If you use xaglab in research, please cite the repository:
https://github.com/ARtoRiAs10/xaglab
