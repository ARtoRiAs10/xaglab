# xaglab Improvement Suggestions — Focus: Replay & Phase Verification

## The gap found by experiment
The current `xaglab replay` checks one slot at a time from zeroed word registers.
It passed a modified chemistry family after removing 24 redundant `CCX` gates,
but the **official verifier rejected it** with:

```
InvalidCircuits: ANGLE_1: uncorrected phase (measurement kickback)
```

Reason: the chemistry ANGLE_k circuits are an XOR oracle family applied
sequentially (`|a>|z> -> |a>|z XOR f_k(a)>`), with the word registers carrying
non-zero values into the next circuit.  A slot-only replay with zeroed words
cannot detect faults that appear on non-zero inputs or in HMR phase kickback.

## Implemented in this folder
- Added `xaglab.verify.replay_family(...)` in `xaglab/verify/replay.py`.
- CLI: `xaglab replay-family <circuits_dir> [--factorization submission.npz] [--shots N] [--seed N] [--num-valid N]`.
- Simulates the family forward sequentially (carrying word registers), checks:
  - phase unflipped (`read_phase_flipped_across_shots`)
  - selection unchanged
  - workspace returned to `|0>`
  - repeated shots deterministic
  - optional expected `angle_words` from `submission.npz`
- Simulates the family in reverse and checks words are restored/cleared.
- Tests added in `tests/test_new_features.py`.
- Result on baseline public family: **PASS**.
- Result on zero-CCX experiment family: **FAIL with uncorrected phase**, matching
  the official verifier.

## Status after follow-up implementation
1. **DONE — family replay integrated into packaging/ablation:** `package_slots`
   now runs `replay_family` on 15-slot families and records it in the manifest.
2. **DONE (module) — phase-aware zero-gadget module:** sound symbolic zero
   test over selection + word inputs; public slots have 0 removable gadgets.
3. **DONE (functional) — fresh pebble compiler fixed:** no longer raises
   `KeyError: node not active while emitting form` on real merged IR; emits a
   phase-clean, replay-passing HMR/conditioned-Z/CZ circuit with `max_live=82`.
   Rematerialization overhead can still exceed the original CCX count.
4. **DONE — ablate projection fixed:** uses official cost surface
   `lambda_eff*(2L+6422)*405` and delta vs full `L=3220`; baseline now reports
   GM 33.7947 / score 244,109,794.94, not 43.75.
5. **DONE (tooling + validation) — longer D=0 LNS:** added `--max-its`,
   `--move-classes`, and `--validate-replay` flags; longer synthetic runs
   delete redundant nodes with replay-equivalence enforced. Real public slot0
   short runs still found no single-node D=0 deletion.
6. **DONE (emission path) — DC merge emission:** `rewrite_ir` clears stale
   `ops` whenever nodes are merged; `merge-dc --emit-kmb` recompiles and emits
   a replay-passing `.kmb` (phase-clean). Emitted CCX reflects merged nodes but
   current remat/HMR emitter overhead may exceed baseline CCX.
7. **DONE (emission path) — cross-slot CSE emission:** `cse_slots` reports
   per-slot before/after CCX, clears stale ops on merged slots, and
   `cse --emit-dir` emits fresh `.kmb` files. True physical qubit sharing
   across separate circuits is not possible; only within-slot duplicate
   products can reduce CCX.
8. **DONE (experiment) — InvSqrt/DQI harness** now available in both xaglab and
   `research/invsqrt_dqi_projects`; quick official verifier runs PASS.

## Remaining suggestions (priority order)

2. **Phase-aware zero-product elimination** — removing a redundant CCX alone
   breaks HMR phase; remove or rewrite the complete CCX+HMR+conditional-fixup
   gadget and verify with `replay_family` + official verifier.
3. **Fix fresh pebble compiler** — `KeyError: node N not active while emitting
   form` on real merged IR; needed to emit globally-optimized XAG.
4. **Fix `ablate` score projection** — replace hardcoded
   `(34.026-33.688)/100` and per-slot/global baseline mismatch with the official
   cost formula: `score = lambda_eff * T_total * Q_total`,
   `T_total = 2*L + 6422`, `Q_total = 405`.
5. **D=0 LNS with longer budget and valid-candidate enforcement** — current
   short real slot0 run found 0 reduction; add replay_family/phase checks to
   candidate validation.
6. **DC merge emission** — 10 real IR-node merges found but `rewrite_ir` keeps
   original `ops`, so emitted CCX is unchanged; rewrite ops or use fixed fresh
   pebble.
7. **Cross-slot CSE** — 72 duplicate truth tables catalogued across slots, but
   per-slot emitted circuits unchanged; need a real sharing/emission strategy.
8. **InvSqrt / DQI** — apply same family/sequential-style verification and cost
   instrumentation; see `/home/ubuntu/main_GA/research/invsqrt_dqi_projects/suggestion.md`.

## Verified target
For current public invsqrt/DQI picks: baseline `L=3220` → score 244,109,794.94,
GM 33.795. Each CCX saved = 37,958 score / +0.00175 GM; GM 34.0 requires
~116 CCX saved (L≈3104), emitted and official-verified.
