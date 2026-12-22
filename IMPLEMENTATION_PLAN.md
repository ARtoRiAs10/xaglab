# XAG Scheduler Implementation Plan
## Multi-Agent Task Division

### What xaglab Provided (VERIFIED USEFUL)
✅ C++ GF(2) bit-packed engine (rank/solve/nullspace ~200x faster with undo-stack)  
✅ XAG IR: exact extract/emit round-trip (3220 CCX, all 15 slots PASS)  
✅ LNS search: 100 CCX reduction found (3.1%), functionally verified via replay  
✅ Deficit computation: identifies deletable nodes (D=0)  
✅ Official verifier wrapper: never submits, reads exact metrics  
✅ Cost model: projected 34.026 GM with 3120 CCX  

### The Gap
LNS optimizes `IR.nodes` (XAG AND nodes) but emitter uses `IR.ops` (48,121 raw gates).  
Need: **Scheduler** that converts optimized XAG DAG → valid gate sequence under 128q cap.

---

## AGENT ASSIGNMENTS

### AGENT A: LNS Search & Deficit Analysis (Colab/Remote)
**Role**: Find maximum deletable nodes per slot, multiple seeds, extended budgets  
**Deliverable**: JSON with per-slot deletable node lists + best XAG IRs

```python
# Tasks for Agent A:
# 1. Run 1-2 CPU hour LNS per slot with 5 seeds each
# 2. Run deficit analysis on original IRs to find D=0 nodes
# 3. Export best IRs + deletable node IDs per slot
# 4. Save to shared location (GCS/GitHub artifacts)
```

### AGENT B: Scheduler Implementation (Local - THIS SESSION)
**Role**: Build pebbling register allocator XAG → ops  
**Deliverable**: `xaglab/synth/schedule.py` with `schedule_xag(ir, layout) -> ops`

```python
# Core algorithm:
# 1. Topological sort of XAG nodes
# 2. Sethi-Ullman numbering for register pressure
# 3. Workspace allocation: 82 qubits (q46-127), max live ≤ 82
# 4. Insert HMR at last fanout use (clean uncomputation)
# 5. Selection qubits (q0-10): read-only
# 6. Word qubits (q11-45): input/output
# 7. Emit ordered ops list compatible with ir_to_kmx_text
```

### AGENT C: Verification & Iteration (Colab/Remote)
**Role**: Test emitted circuits, run official verify, report metrics  
**Deliverable**: Pass/Fail + score for each candidate

```python
# Tasks for Agent C:
# 1. Receive emitted .kmb from Agent B
# 2. Run xaglab verify with official verifier
# 3. Check: passed, error_1,2 ≤ 20mHa, Lambda>49, E_gap>3.914898
# 4. If fail: analyze mismatch, feed back to Agent B
# 5. If pass: compute GM score, prepare submission.zip
```

---

## SCHEDULER SPECIFICATION (Agent B)

### Input
- `XAGIR` with optimized `nodes` (AND DAG), `outputs` (AffineForms), `m_sel=11`, `n_output_bits=35`
- `register_layout`: selection=[0..10], word_0..4=[11..45], workspace=[46..127]

### Constraints
- 128 qubits total, max 82 live workspace
- Workspace starts/ends in |0⟩
- HMR after last fanout use of workspace node
- Selection qubits never modified
- Output on word qubits 11-45

### Algorithm: Sethi-Ullman Pebbling
```
1. Compute topological order of nodes
2. For each node in order:
   a. Allocate workspace qubit for result
   b. Emit CCX for node.A ∧ node.B
   c. Track live ranges (fanout_mask → last use)
   d. When node's last fanout consumed: emit HMR, free qubit
3. After all nodes: emit fixup CX/CZ/Z for phase
4. Verify max live ≤ 82
```

### Output
- `ops` list compatible with `ir_to_kmx_text` (CX, CCX, X, CZ, Z, HMR)
- Updated `IR.ops` that emitter will use

---

## IMMEDIATE NEXT STEPS (Agent B - Starting Now)

### Step 1: Analyze Current IR Structure
```bash
# Examine node dependencies, fanout, live ranges
python -c "
from xaglab.extract import lift_kmb
ir = lift_kmb('/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb')
for n in ir.nodes[:5]:
    print(f'Node {n.node_id}: fanout={bin(n.fanout_mask).count(\"1\")}, kind={n.kind}, A={n.A.node_mask}, B={n.B.node_mask}')
"
```

### Step 2: Build schedule.py
Location: `/home/ubuntu/main_GA/xaglab/xaglab/synth/schedule.py`

### Step 3: Integrate with IR
Add `ir.schedule()` method that populates `ir.ops` from optimized `ir.nodes`

### Step 4: Test Round-Trip
```python
ir = lift_kmb(...)
best_ir, _ = run_lns(...)
schedule_xag(best_ir, layout)  # populates best_ir.ops
emit_kmb(best_ir, 'test.kmb')
verify test.kmb
```

---

## COMMUNICATION PROTOCOL

### Shared Artifacts (via GitHub repo or GCS)
```
xaglab-artifacts/
├── lns_results/
│   ├── slot_0_best_ir.json
│   ├── slot_0_deletable_nodes.json
│   └── ...
├── scheduler/
│   └── schedule.py (Agent B pushes)
└── verification/
    └── results.json (Agent C pushes)
```

### Sync Points
1. Agent A → B: Best IRs + deletable nodes (JSON)
2. Agent B → C: Emitted .kmb files
3. Agent C → B: Verification results + mismatch analysis
4. All → Main: Final submission.zip when PASS + score ≥ 34.0

---

## TIMEBOXING
- **Agent B (Scheduler)**: 3-5 days focused implementation
- **Agent A (LNS)**: Can run in parallel (Colab, 15 slots × 1hr = 15 CPU hrs)
- **Agent C (Verify)**: Immediate feedback loop once scheduler emits

---

## SUCCESS CRITERIA
- [ ] Scheduler emits valid ops for slot 0 (244→<244 CCX, replay PASS)
- [ ] Official verifier PASS on optimized slot 0
- [ ] All 15 slots optimized + verified
- [ ] Total CCX ≤ 3120 (target 34.0)
- [ ] submission.zip built and submitted
