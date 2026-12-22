# xaglab — Improvement Suggestions

Completed proposal based on the chemistry-loader (`dfthcsos`) campaign and the
measured state of the repository. This document turns the previously listed
"features needed" into concrete specifications: what is missing, why it
matters, the proposed API/CLI, algorithm sketch, acceptance tests, and
dependencies.

**Baselines (measured, current repository)**

| Metric | Current | Target |
|--------|---------|--------|
| Public chemistry CCX (15 slots) | 3220 | ≤ 3022 (GM 34.0) / ≤ 2755 (GM 34.5) |
| LNS-reachable CCX | 3120 (−100, 3.1%) | ≤ 3022 |
| Projected GM at 3120 CCX | 34.026 | ≥ 34.0 |
| Emitted circuit `max_live` | 244 | ≤ 82 |
| Official verifier | PASS (unmodified) | PASS (optimized) |
| Workspace budget | 82 qubits (q46–127) | hard cap |

A circuit with `max_live > 82` is **rejected by the verifier**, so the emitter /
scheduler gap is a hard blocker; the don't-care merger is the main score lever.

---

## Priority overview

| # | Feature | Tier | Effort | Impact |
|---|---------|------|--------|--------|
| 1 | True pebbling compiler with rematerialization | 🔴 Blocker | High | Makes optimized circuits submittable |
| 2 | Truth-table don't-care merger | 🔴 Score driver | Medium | 147→~80 WS products; possibly zero remat; GM 33.68→34.14 |
| 3 | Sethi–Ullman scheduler with pressure-aware ordering | 🔴 Blocker | High | Integrates live-range control with #1 |
| 4 | Exact CCX/Toffoli cost model integration | 🟡 Multiplier | Low | Guides every optimization decision |
| 5 | Multi-slot workspace sharing / CSE | 🟡 Multiplier | Medium | Free CCX savings across 15 slots |
| 6 | Carry-reuse / temporary-AND detection | 🟡 Multiplier | High | Reduces Toffoli in high-degree products |
| 7 | Incremental compilation | 🟢 Velocity | Low | Sub-second rebuilds after single-slot edits |
| 8 | Ablation framework | 🟢 Velocity | Low | Automatic ΔCCX/ΔGM reports per toggle |
| 9 | Submission packager + pre-verify | 🟢 Velocity | Low | One-command `submission.zip` with gate checks |
| 10 | Extended LNS search + D=0 hard constraint | 🔴 Score driver | Medium | Push reduction from 100 to >198 CCX |
| 11 | Phase-gate/sign-flip synthesis completion | 🟡 Correctness | High | Emitting modified forms requires phase fixups |

---

## 🔴 Tier 1 — Must-have for 34.0+ (current blockers)

### 1. True pebbling compiler with rematerialization

**Gap.** `xaglab/synth/compile.py` and `pebbling.py` exist as prototypes, but
the emitter iterates `IR.ops` (raw extracted gate sequence). A circuit emitted
from `IR.nodes` currently reaches `max_live = 244` because all workspace nodes
are kept alive. `pebbling_result.json` already marks 65 nodes for
rematerialization; nothing consumes that decision yet.

**Goal.** Compile an optimized `XAGIR` (including deleted/modified nodes) into a
valid gate sequence with `max_live ≤ 82`, workspace clean at start/end, and
selection qubits untouched.

**Proposed module.** `xaglab/synth/pebble.py` (replacing the prototype logic in
`compile.py` / `pebbling.py`).

```python
@dataclass
class PebbleConfig:
    layout: Layout            # sel/word/workspace qubit ranges
    max_live: int = 82
    allow_remat: bool = True
    remat_penalty: int = 1    # extra CCX cost per rematerialized node
    emit_hmr: bool = True

def pebble(ir: XAGIR, cfg: PebbleConfig) -> ScheduleResult:
    """Return ops[], remat_set, peak_live, extra_ccx, qubit_map."""
```

**Algorithm.**
1. Compute direct users and last-use step for every node from optimised DAG.
2. Choose a pebbling order (see #3) and allocate workspace qubits q46–127.
3. At each node: build affine forms into two scratch qubits (X/CX), emit
   `CCX(scratch_A, scratch_B, target)`, release scratches.
4. When a node reaches last use, emit `HMR` and free its qubit.
5. If peak live would exceed `max_live`, pick a node whose recomputation cost is
   minimal (`popcount(node.A)+popcount(node.B)+1` CCX) from the active set:
   HMR it, record it in `remat_set`, and re-synthesize it at each consumer.
6. Emit output fixups (CX/X/CZ/Z) and phase corrections.
7. Validate: `ir.validate(Wmax=82, width=128)`, `replay_circuit`, and
   `gate(...)`.

**CLI.**
```bash
xaglab pebble <ir.json> --max-live 82 --remat auto --out <scheduled.ir.json>
xaglab emit <scheduled.ir.json> out.kmb
xaglab verify out.kmb --factorization submission.npz --seed 1
```

**Acceptance tests.**
- Round-trip unmodified slot0: replay PASS, 244 CCX unchanged, `max_live ≤ 82`.
- Modified slot0 with 1 deleted node: replay PASS, `max_live ≤ 82`.
- Deterministic: same IR + seed → identical stable hash.
- Mutation suite still 100% detection.

---

### 2. Truth-table don't-care merger

**Gap.** `dontcare_minimizer.py` compares structural forms only; all 147
workspace products look unique. The 2,329 don't-care entries (addresses
1219..2047, i.e. 829 rows × 35 bits) were never used for functional merging.
Evaluating on valid rows can expose equivalent products whose differences lie
only in don't-care rows.

**Goal.** Evaluate the 75 output products / 147 WS products over the 1,219 valid
addresses and merge products with identical truth tables. Target 147→~80 WS
products, eliminating the need for rematerialization and saving ~120 CCX.

**Proposed module.** `xaglab/synth/dc_merge.py`.

```python
@dataclass
class DCMergeResult:
    ir: XAGIR
    merges: list[tuple[int, int]]   # (kept_node, merged_node)
    n_before: int
    n_after: int
    ccx_saved: int

def merge_dc(ir: XAGIR, prev_word: np.ndarray, valid_rows: int = 1219,
             care_mask: CareMask | None = None) -> DCMergeResult:
    """Group nodes by packed truth table on valid rows and rewrite forms."""
```

**Data needed.**
- `prev_word[1219][35]` (or derived from `factorization.npz` / `gauge` table).
- Care mask (valid rows `0..1218`; rows `≥1219` are don't-care).
- `target_table_for_slot(...)` from `xaglab.verify`.

**Algorithm.**
1. Pack each node's truth table over valid rows as `np.uint64` bitsets.
2. Group by identical bitset (or by identical output contribution modulo care).
3. Union-find merge groups; pick representative with lowest qubit/live cost.
4. Rewrite every `AffineForm.node_mask` and each `XAGNode.A/B.node_mask`.
5. Drop merged-away nodes; revalidate DAG acyclicity and replay equivalence.
6. Re-run cost model and report ΔL.

**CLI.**
```bash
xaglab merge-dc <ir.json> --prev-word prev_word.npy --valid-rows 1219 \
    --out <merged.ir.json> --report merge_report.json
```

**Acceptance tests.**
- Truth-table equivalence on all valid rows (replay PASS).
- Output tables unchanged on care rows; don't-care rows ignored.
- Merge is idempotent (second run saves 0 CCX).
- Deterministic representative selection.

---

### 3. Sethi–Ullman scheduler with register pressure control

**Gap.** Reordering alone does not reduce liveness: `pebbling_scheduler.py`
still reports `max_live = 244`. True register-pressure scheduling requires
rematerialization decisions (see #1), not just topological reordering.

**Proposed module.** `xaglab/synth/schedule.py` (extend existing) +
`pebbling.py` helpers.

**Algorithm.**
1. Compute Sethi–Ullman numbers on the optimized DAG.
2. Traverse children in descending SU order; keep all but the last child's
   scratch results live only as long as needed.
3. At each step, if allocation would exceed `max_live`, trigger the cheapest
   rematerialization (or spill to an unused output/ancilla if allowed).
4. Track live ranges incrementally and emit HMR at last-use.
5. Expose `schedule_with_pressure(ir, max_live)` returning both op list and
   pressure trace for diagnostics.

**CLI.**
```bash
xaglab schedule <ir.json> --max-live 82 --strategy su --trace pressure.json
```

**Acceptance tests.**
- Peak live never exceeds cap on all 15 slots.
- Pressure trace sums match live-set profile from `ir.live_profile()`.
- Replay PASS and official verifier PASS.

---

### 10. Extended LNS search with D=0 hard constraint

**Gap.** Current LNS log shows the lexicographic objective accepting deletions
that increase `D` (trivial moves). The campaign target (>120–198 CCX) needs
only moves preserving functional equivalence (`D = 0`).

**Changes.**
- Add `enforce_d0: bool = True` to `LNSConfig`; reject candidates with `D > 0`.
- Add move classes: paired-node deletion, control-bit flip preserving form,
  output-product restructuring.
- Add multi-seed aggregation script `tasks/A3_aggregate.py`.
- Record per-slot deletable-node lists and best IR artifacts.

**CLI.**
```bash
xaglab search <ir.json> --mode lns --enforce-d0 --budget-cpu-hours 1.5 \
    --seed 42 --out best.ir.json
```

**Acceptance tests.**
- Every accepted move has `D == 0` and replay PASS.
- Deterministic seed reproducibility.
- Ledger records non-improving runs.

---

### 11. Phase-gate / sign-flip synthesis completion

**Gap.** XAG IR models only XOR/AND; CZ/Z/HMR phase gates are not represented.
Modified forms can invalidate phase fixups. `signflip.py` and `phase.py` are
frameworks, not complete generators.

**Changes.**
- Extend IR with optional `phase_ops` or a `PhaseTracker` sidecar.
- Track parity of each node's affine form to derive required Z/CZ corrections.
- Add phase replay verifier (`xaglab.verify.phase` integration in `gate`).
- Implement sign-flip-chain generator reproducing public slot0 from `F` alone.

**Acceptance tests.**
- Phase-aware replay passes on all 15 slots.
- Modified node with changed form produces correct phase fixup.
- Round-trip stable hash unchanged for unmodified circuits.

---

## 🟡 Tier 2 — Score multipliers

### 4. Exact CCX/Toffoli cost model integration

**Current.** `xaglab/verify/cost.py` has the closed-form score model, but it is
not wired into search/compilation reports and does not read costs directly from
`SpinFreeData_V1` / official verifier output.

**Proposed.**
- `xaglab cost --from-verify <result.json>` parses official verifier JSON and
  computes exact Δscore per CCX and the go/no-go inequality.
- Add `score_impact(L, dL, Q, T_rest, lambda_eff)` to reports from LNS,
  scheduler, and emitter.
- Add optimizer priority heuristic: always rank moves by Δscore, not ΔCCX.

**Acceptance test.** `xaglab cost --from-verify slot0_verify.json` reproduces
the official score to floating-point tolerance.

### 5. Multi-slot workspace sharing / CSE

**Observation.** All 15 slots share the same 82-qubit workspace sequentially and
often compute identical low-degree products from the same 11 selection bits.

**Proposed.**
- Build a global product catalog across slots: canonical key = packed truth
  table on valid rows (tie-in with #2).
- Per slot, replace local products with shared representatives where the
  schedule permits (workspace clean at slot boundaries).
- Report unique products before/after.

**CLI.** `xaglab cse <ir0.json> ... <ir14.json> --out-dir shared/`.

**Acceptance test.** Each slot still replays PASS and official verifier passes;
total unique products strictly decreases (or report why not).

### 6. Carry-reuse / temporary-AND detection

**Observation.** High-degree products (deg 9–11) dominate cost; Gidney-style
temporary logical ANDs / carry chains can share intermediate computations.

**Proposed.**
- Pattern-match affine-form pairs sharing large common subexpressions.
- Detect half/full-adder carry structures in HMR chains.
- Propose rewrite templates with cost estimate before applying.

**CLI.** `xaglab analyze-carry <ir.json> --out carry_candidates.json`.

**Acceptance test.** Candidate rewrites validated by replay; cost delta
reported; disabled by default until verified.

---

## 🟢 Tier 3 — Velocity & workflow

### 7. Incremental compilation

**Goal.** Editing one slot must not rebuild all 15.

**Proposed.**
- Content-address IR/emit artifacts by `stable_hash()`.
- Cache extracted IRs, merged tables, and emitted `.kmb` per slot.
- `xaglab emit --incremental --cache-dir .xaglab_cache` emits only changed slots.

**Acceptance test.** Second identical run is a cache hit (zero compiles); a
one-slot change rebuilds exactly one slot.

### 8. Ablation framework

**Goal.** Quantify each optimization toggle's ΔCCX / ΔGM automatically.

**Proposed.** `xaglab ablate <ir.json> --toggles remat,dc_merge,cse,su_order`:
run each configuration, emit a table (CCX, max_live, replay, projected GM).

**Acceptance test.** Baseline row matches current measured 3220 CCX / GM 33.688.

### 9. Submission packager + pre-verify

**Goal.** One reproducible command from 15 IRs to a checked `submission.zip`.

**Proposed.** `xaglab package --irs <dir> --factorization submission.npz --out submission.zip`
that:
1. Emits 15 `.kmb` files, checks `max_live ≤ 82`, workspace cleanliness, width.
2. Runs replay + official verifier (never submits).
3. Writes a manifest with hashes, per-slot L, score, and PASS/FAIL.
4. Refuses to package on any failure.

**Acceptance test.** Packaging unmodified public slots reproduces 3220 CCX,
official PASS, score 244,110,052.71.

---

## Data / inputs required

| Input | Used by | Source |
|-------|---------|--------|
| `factorization.npz` / `prev_word[1219][35]` | #2, #5 | competition data / `gauge` |
| Care mask (valid rows `0..1218`) | #2, #10 | `CareMask` / `target_table_for_slot` |
| Per-node liveness + qubit map | #1, #3 | `pebbling_result.json`, IR |
| Official verifier result JSON | #4, #9 | `xaglab verify --official` |
| LNS checkpoint / best IRs | #10, #11 | `artifacts/lns/` |

## Suggested implementation order

1. **#4 cost integration + #10 D=0 constraint** (fast, unblocks measurement).
2. **#2 DC merger** (highest score-per-effort; may remove need for remat).
3. **#1 + #3 pebbling/remat compiler** (hard blocker; use #2 result if it
   reduces WS count enough).
4. **#11 phase completion**, then **#9 packager**.
5. **#5 / #6** multipliers, then **#7 / #8** workflow polish.

## Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Rematerialization adds CCX, erasing LNS gains | Prefer DC merger (#2); minimize extra CCX with cost model (#4) |
| Phase gates invalid after form changes | Complete #11 and gate every emission on official verifier |
| LNS accepts D>0 moves | Enforce D=0 (#10) and replay every candidate |
| Cross-slot CSE breaks workspace contract | Keep workspace clean per slot; verify each slot independently |
| Determinism drift | Seed every RNG; use `stable_hash()` in acceptance tests |

---

*Status: proposal complete. Items #1–#3 and #10–#11 are required to convert the
current 3120-CCX LNS result into a valid, submittable ≥34.0 GM circuit.*
