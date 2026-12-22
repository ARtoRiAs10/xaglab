# Circuit Improvement Experiments (xaglab)

## Harness
- `pytest -q`: **41 passed**
- New verifier: `xaglab replay-family <dir> --factorization submission.npz`
  (sequential forward+reverse ANGLE_k replay, phase/workspace/word checks).

## E1 — Zero-product CCX removal (local simplification)
- Found 24 XAG nodes with zero truth table on valid rows when word registers
  are zeroed (slot-only lift).
- Removed those 24 CCX gates: 3220 -> 3196 CCX.
- `xaglab replay` (slot-only, zero words): all 15 PASS.
- `xaglab replay-family` (sequential, carried words): **FAIL** at ANGLE_1:
  `uncorrected phase (measurement kickback)` + word mismatches.
- Official verifier: **FAIL** (`ANGLE_1: uncorrected phase (measurement kickback)`).
- Conclusion: slot-only lift/replay is invalid for the chemistry XOR-oracle
  family; word registers must be treated as non-zero inputs in later slots.
  Public 3220-CCX loader notebook independently reports 0 local/peephole
  redundancies across 15/15 circuits.

## E2 — Baseline verification
- `replay-family` on public baseline: PASS (15 circuits, phase/workspace clean).
- Official verifier: PASS, 3220 CCX, score 244,110,052.71 (64 shots, seed 1).

## Next experiments
1. Re-lift XAG with word registers as symbolic free inputs and rerun LNS/DC
   with `replay-family` as mandatory acceptance gate.
2. Global GF(2) nullspace cascade (public `N_v2 P=95` method) for k=0,1,5,7,11.
3. Phase-aware multi-gate gadget rewrites verified by `replay-family` + official.
4. Try same harness on invsqrt/DQI `.kmb` circuits.

## E3 — Free-word symbolic lift (sound full-family zero detection)
- Added `xaglab/synth/symbolic.py` (`identify_zero_nodes`,
  `product_identically_zero`) which treats the 35 word-register qubits as free
  symbolic inputs instead of zero.
- Scanned all 15 public slots: **0 identically-zero CCX nodes** (previous 24
  zero nodes were only zero under the incorrect zero-word lift).
- Tests added; `pytest -q` passes.

## E4 — GF(2) nullspace-cascade candidates
- Added `xaglab/synth/nullspace.py` with `find_linear_rewrites`,
  `cascade_nullspace`, and `simulate_node_samples` (validates relations over
  random word-register inputs).
- Zero-word scan produced 282 candidates across slots (many spurious).
- After validating on address × random word samples: **0 valid rewrites** on
  all 15 public slots.

## E5 — Phase-aware gadget simplification
- Added `xaglab/synth/gadget.py` (`find_zero_gadgets`,
  `phase_aware_simplify`) using the sound full-family symbolic zero test.
- Real slots: **0 removable CCX gadgets**.
- Synthetic test proves a genuine `a & !a` gadget is detected and removed.

## E6 — InvSqrt / DQI harness
- Added `xaglab/verify/other_tasks.py` (official verifier wrappers, cost
  formulas, GM helper).
- Quick InvSqrt run (`max_x=1024`, 1 shot/x): **PASS**, Q=36,
  Toffoli-equivalent=1668.35, score≈60060.5 (subset; not full benchmark).
- Quick DQI run (`2048` shots): **PASS**, Q=900, T=316041.6,
  0 value/phase errors, score inflated by reduced-shot epsilon bound
  (effective eps=0.0424, R=7.51) — use default 102400 shots for comparable cost.

## E7 — InvSqrt/DQI toolkit audit (research/invsqrt_dqi_projects)
- `pytest`: 35 tests pass.
- InvSqrt `analyze`: 35,555 gates, 1,700 CCX + 28 CCZ + 54 CSWAP
  (static Toffoli 1,782), 46 Z_POW (5 exact, 33 rotation, 8 T), Q=36
  (22 public x + 14 private), 343 duplicate-CCX upper bound.
- InvSqrt `gf2`: one cross-target carrier-reuse pair (controls 2,17 -> targets
  22 and 34) and many duplicate CCX pairs; conservative `rewrite` finds 0 safe
  local cancellations.
- DQI `info/analyze`: ~132M gates, Q=900; duplicate CCX groups found; bounded
  `rewrite` scan (2M gates) found 0 safe local cancellations.
- DQI cost sensitivity: Q is squared; 1 qubit at Q=900 saves ~0.222% score
  (~0.074% GM ≈ +0.025 GM at GM 33.795); 1 Toffoli ~1.6e-5 GM.
- Candidate next artifact: global GF(2) carrier/coset rewrite for InvSqrt
  duplicate pairs and DQI region-targeted rewrites; no claim until official
  verifier PASS on default + alternate salt.
