# Multi-Agent Implementation Plan: Beating 33.685 → 34.0+

## What We've Achieved (VERIFIED)
| Component | Status | Details |
|-----------|--------|---------|
| **xaglab GF(2) Engine** | ✅ Working | C++ bit-packed, 200x speedup with undo-stack |
| **XAG IR + Extract/Emit** | ✅ Working | Bit-exact round-trip: 3220 CCX, all 15 slots PASS |
| **LNS Search** | ✅ Working | Found 100 CCX reduction (3.1%) across 15 slots |
| **Replay Verifier** | ✅ Working | Validates logical correctness on 1219 valid addresses |
| **Official Verifier** | ✅ Working | Reads exact metrics (error_1,2, Lambda, E_gap, score) |
| **Cost Model** | ✅ Working | 3120 CCX → 34.026 GM (BEATS 34.0) |

## The Blocker: Emission Gap
```
LNS optimizes:  IR.nodes (XAG AND nodes)  → 3120 total ✅
Emitter uses:   IR.ops   (raw gate seq)    → 3220 CCX ❌
```
The LNS best IR is logically correct (replay passes) but has broken `target_qubit`/`hmr_delete_index` for newly created nodes. The emitter iterates `ir.ops` (original 48k gates), not the optimized nodes.

## Multi-Agent Division

### 🤖 AGENT A: LNS Search & Analysis (Colab/Remote GPU)
**Mission**: Maximize CCX reduction across all 15 slots
```bash
# Per slot: 1-2 CPU hours, 5 seeds each
# Target: >120 CCX total reduction (margin for 34.0)
# Output: best_ir.json + deletable analysis per slot
```
**Deliverables**: 
- `artifacts/lns/slot_{0..14}_best_ir.json`
- `artifacts/lns/slot_{0..14}_deletable_nodes.json`
- `artifacts/lns/summary.json` (total reduction, per-slot CCX)

### 🤖 AGENT B: XAG Scheduler/Compiler (Local - THIS SESSION)
**Mission**: Build pebbling register allocator XAG → valid gate sequence
**Core Algorithm** (in `xaglab/synth/schedule.py`):
```
1. Topological sort of XAG nodes
2. Sethi-Ullman numbering for register pressure
3. Workspace allocation: 82 qubits (q46-127), max live ≤ 82
4. For each node in order:
   a. Compute A form → temp qubit (XOR of selection bits + node deps)
   b. Compute B form → temp qubit
   c. CCX temp_A, temp_B → target_qubit
   d. Track live ranges, free temps after last use
5. Insert HMR at last use of each workspace qubit
6. Output fixups: move results to word qubits (q11-45)
7. Phase fixups: Z/CZ/CX for sign-flip chains
```
**Constraints**:
- 128 qubits total: 11 sel + 35 word + 82 workspace
- Selection qubits (q0-10): read-only
- Workspace starts/ends |0⟩
- Max 82 live workspace qubits
- Output on word qubits 11-45

**Deliverable**: `schedule_xag(ir) → ops` that passes:
- `validate_schedule()` (qubit constraints)
- `replay_circuit()` (logical correctness)
- `gate()` official verify (error_1,2 ≤ 20mHa, Λ>49, E_gap>3.914898)

### 🤖 AGENT C: Verification & Iteration (Colab/Remote)
**Mission**: Test emitted circuits, report metrics, iterate
```bash
# For each candidate from Agent B:
xaglab verify circuit.kmb --factorization sub.npz --seed 1 --shots 64
# Check: passed, score, per-slot L
# If fail: analyze mismatch → feedback to Agent B
# If pass: build submission.zip
```

## Immediate Next Steps (Agent B - Starting Now)

### Step 1: Proper XAG Compilation (Week 1)
The key insight: each XAG node computes `A ∧ B` where A,B are AffineForms (XOR of selection bits + node deps). Need to:
1. Allocate temp qubits for A and B evaluation
2. Emit CX/X gates to compute A and B into temps
3. CCX temps → target
4. Free temps after last use

### Step 2: Integration Test (Week 1)
```python
# Test on slot 0
ir = lift_kmb('angle_k_0.kmb')
best_ir, _ = run_lns(ir, target, care, budget=0.5hr)
schedule_xag(best_ir)  # populate best_ir.ops
emit_kmb(best_ir, 'opt.kmb')
verify opt.kmb  # must PASS official
```

### Step 3: All 15 Slots (Week 2)
- Run Agent A extended LNS in parallel
- Agent B compiles each best IR
- Agent C verifies each
- Build submission.zip with 15 optimized slots

## Quick Win: Hybrid Surgical Removal
Since full compiler is complex, a faster interim approach:
1. LNS identifies redundant node *patterns* (not just single nodes)
2. Map LNS moves back to original ops
3. Surgically remove CCX+HMR pairs from original ops
4. Preserve original schedule structure

This avoids full recompilation but requires move tracing in LNS.

## GPU Budget
- **0 GPU hours needed** for LNS/Scheduler (CPU-only)
- 25.30h GPU quota preserved for chemistry retraining IF scheduler works
- Daily pipeline auto-submitting public picks (33.685 current best)

## Success Criteria
- [ ] Scheduler emits valid ops for slot 0 (replay PASS + official PASS)
- [ ] Per-slot CCX ≤ 232 (12 reduction on slot 0)
- [ ] Total 15-slot CCX ≤ 3120
- [ ] Official verify PASS with score ≥ 34.0
- [ ] submission.zip submitted

## Files to Modify/Create
```
/home/ubuntu/main_GA/xaglab/
├── xaglab/synth/schedule.py      # ← AGENT B MAIN WORK
├── xaglab/synth/pebbling.py      # Register allocation helpers
├── xaglab/synth/compile.py       # AffineForm → gates
└── artifacts/                    # Shared with Agents A,C
```

## Communication Protocol
```
Agent A (Colab)          Agent B (Local)          Agent C (Colab)
     │                        │                        │
     ├─ best_ir.json ──────►│                        │
     ├─ deletable.json ────►│                        │
     │                        ├─ scheduled.kmb ─────►│
     │                        │◄── verify results ────┤
     │                        │                        │
     └────────────── submission.zip ────────────────►│
```

---

**Bottom Line**: The 34.0 target is **mathematically reachable** (3120 CCX → 34.026 GM). The engineering task is the XAG→gates scheduler (~1-2 weeks focused work). Agent B (this session) owns the scheduler. Agents A/C can run in parallel on Colab/remote.
