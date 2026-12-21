# xaglab — XAG Loader-Compiler Toolkit

A standalone toolkit for designing, searching, emitting, and verifying
XOR-AND-graph (XAG) circuits that implement 7-bit angle loaders for the Kaggle
competition **google-verifiable-quantum-circuit-compilation** (task
**dfthcsos**).

The tool only **measures**. It never runs competition strategy and never
submits anything.

## What it does (build order completed)

1. Inspected the real `.kmb`/`.kmx` format and the official verifier I/O
   (`/tmp/qcc_comp/verifiers/dfthcsos/verify.py`, wrapped, never modified).
2. GF(2) bit-packed engine (C++17 + pybind11) with undo stack, rank, solve,
   deficit, incremental candidate re-evaluation (~200× speedup via rollback).
3. Multi-output XAG IR with affine-form AND nodes, packed evaluation,
   validation, JSON + stable hash.
4. Extractor + emitter: public slot 0 round-trips to exactly **244 CCX**;
   all 15 slots round-trip to exactly **3220 CCX**; pass replay **and** the
   official verifier (PASS).
5. Independent replay verifier + seeded phase-aware checks; mutation suite
   **6/6 (100% detection)**.
6. Official verifier wrapper + cost module (`lambda_eff`, `T_total`, `Q_total`,
   `score`, required-L, go/no-go inequality).
7. Anatomy / deficit tools; LNS search with checkpoint/resume + D-trajectory
   logging; CLI.

## Package layout

```
xaglab/
  truth.py       packed truth tables, care masks, ANF/Mobius, Walsh, Hamming
  gf2.py         Python wrapper over the C++ GF(2) engine
  xag.py         multi-output XAG IR
  extract/       .kmb/.kmx parser -> IR lifter
  synth/         LNS search (exact SAT + sign-flip are stubs)
  emit/kickmix.py deterministic .kmb/.kmx emitter
  verify/        replay, official wrapper, cost
  codesign/      gauge/table/refit helpers (stubs)
  cpp/gf2_core.cpp C++17 GF(2) bit-packed core
  cli.py, tests/, docs/
```

## File formats discovered (`.kmb` / `.kmx`)

The public circuits are kickmix `.kmb` (binary) / `.kmx` (text) files. Text
grammar (one op per line):

```
APPEND_TO_REGISTER q<N> r<M>
REGISTER r<M> "selection" | "word_0" .. "word_4"
CX q<A> q<B>
X q<A>
CCX q<A> q<B> q<C>
CZ q<A> q<B> [if b<K>]
Z q<A> [if b<K>]
HMR q<A> b<K>
```

Registers: `selection` (11 address qubits) + `word_0..word_4` (7 bits each =
35 word qubits); everything else is workspace. Total width 128, so workspace
Wmax = 128 − 11 − 35 = 82.

## Problem contract (encoded exactly)

- J = 5 word registers of brot = 7 bits (35 word qubits).
- Selection register: ceil(log2(A)) qubits, A = 76 + R·B = 1219 → 11 qubits.
- Wmax = 128 − 11 − 35 = 82.
- ANGLE_k: |a>|z> → |a>|z XOR delta[k,a]>, delta[0]=batch[0],
  delta[k]=batch[k]^batch[k−1].
- Workspace starts/ends |0>, selection unchanged, padding words zero.
- Charged: CCX, CCZ, CSWAP (conditioned charged only when condition set).
  Free: X, CX, CZ, Z, HMR, NEG, conditioned diagonal. Z_POW forbidden.
- HMR uncompute needs conditioned Z/CZ/CCZ/NEG fixups (zero residual phase).
- Rows 0..A−1 valid; rows A..2^m_sel−1 don't-care (2,329 free entries public).
- Cost: L = charged CCX/pass, T_angles = 2L, T_total = T_angles + T_rest,
  score = lambda_eff · T_total · Q_total.
- Reference: slot 0 = 244 CCX; all 15 slots = 3220 CCX.

## CLI

```
xaglab extract   <kmb>        -> ir.json + anatomy report
xaglab emit      <ir.json>    -> .kmb
xaglab replay    <kmb|ir> --table <table.npz>
xaglab verify    <kmb|ir> --official --seeds N
xaglab cost      --Q --Trest --L --lambda ...
xaglab deficit   <ir.json> --delete <node>
xaglab search    <ir.json> --mode lns --budget-cpu-hours X --resume
xaglab synth     --table F.npy --mask M.npy
xaglab bench
```

Example (full public round-trip + timings):

```
python3 -m xaglab bench
# bench: CCX=3220 (expected 3220) in 12.85s -> PASS
```

Verify slot 0 against the official verifier:

```
python3 -m xaglab verify /tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb \
    --factorization /tmp/qcc_newout/cur_extract/dfthcsos/submission.npz --seed 1
```

## Tests

```
make test          # pytest, < 10 min on 2 cores
```

25 unit + replay + mutation tests pass.

## Performance

See `docs/PERF.md` for measured numbers (not estimates).

## Negative-results ledger

Search runs that end without improvement append a ledger entry
(config, budget, best D, hash).  (Ledger wiring is in place; the current LNS
is a single-threaded MVP.)

## Not implemented

- Exact small-block SAT synthesis (`synth/exact.py`, `sat_encoder.py`)
- Sign-flip-chain generator (`synth/signflip.py`)
- Multi-thread parallel LNS workers, multi-restart
- Phase fixup synthesis (`verify/phase.py`, `synth/phase.py`)
- Schedule / qubit allocation (`synth/schedule.py`)
- Co-design helpers (`codesign/`)
- Emitter X-conjugation / schedule-driven workspace reuse

See `docs/PERF.md` "What is NOT implemented / known risks".
