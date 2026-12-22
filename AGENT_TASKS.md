# Multi-Agent Task Assignment System

## Agent Roles & Responsibilities

| Agent | Role | Primary Task | Location |
|-------|------|--------------|----------|
| **Agent A** | LNS Search | Find max CCX reductions across 15 slots | Colab/Remote GPU |
| **Agent B** | Scheduler/Compiler | Build pebbling register allocator XAG → valid gate sequence | Local |
| **Agent C** | Verification | Test emitted circuits, run official verify, report metrics | Colab/Remote |

---

## Task Queue (Priority Ordered)

### 🔴 HIGH PRIORITY - Start Immediately

#### Task A1: Extended LNS Search (Agent A)
**File**: `tasks/A1_lns_search.py`
**Description**: Run LNS on all 15 slots with multiple seeds to find deletable nodes
**Target**: >120 CCX total reduction (3220 → ≤3022 for 34.0)
**Outputs**: 
- `artifacts/lns/slot_{0..14}_seed_{1..5}_best.ir.json`
- `artifacts/lns/slot_{0..14}_deletable_nodes.json`
- `artifacts/lns/summary.json`

```bash
# Run on Colab (can parallelize 15 slots × 5 seeds = 75 runs)
# Each: 1-2 CPU hours, budget_cpu_hours=1.5
python tasks/A1_lns_search.py --slot 0 --seeds 42,123,456,789,999 --hours 1.5
```

#### Task B1: Factorization-Based Pebbling Scheduler (Agent B)
**File**: `xaglab/synth/schedule.py` (function: `schedule_with_factorization`)
**Description**: Compile optimized XAG DAG → valid gate sequence with proper qubit allocation
**Key Algorithm**:
```
1. Filter original CCX order → evaluation order for best_ir nodes
2. Compute last_use including OUTPUT WRITES at each node's step (5010 incremental writes)
3. Allocate workspace qubits (82 max), HMR when refcount=0
4. Compile modified nodes' new forms; copy unmodified nodes' forms
5. Insert phase gates (CZ/Z) from original schedule template
```
**Test**: `python -m xaglab.synth.schedule test_factorization`

#### Task C1: Verification Loop (Agent C)
**File**: `tasks/C1_verify.py`
**Description**: Test compiled circuits, run official verify, report pass/fail + score
**Input**: `.kmb` circuits from Agent B
**Output**: `artifacts/verify/slot_{0..14}_result.json`

```bash
xaglab verify circuit.kmb --factorization sub.npz --seed 1 --shots 64
```

---

### 🟡 MEDIUM PRIORITY - After Core Pipeline Works

#### Task A2: Deficit Analysis (Agent A)
**File**: `tasks/A2_deficit.py`
**Description**: Compute exact deficit for each deletable node to confirm D=0

#### Task B2: Phase Gate Integration (Agent B)
**File**: `xaglab/synth/schedule.py`
**Description**: Properly handle CZ/Z/HMR phase gates in schedule

#### Task B3: All 15 Slots Batch Compile (Agent B)
**File**: `tasks/B3_batch_compile.py`
**Description**: Compile all 15 optimized slots → submission.zip

---

### 🟢 LOW PRIORITY - Optimization

#### Task A3: Multi-Seed Aggregation (Agent A)
**File**: `tasks/A3_aggregate.py`
**Description**: Combine best results across seeds per slot

#### Task C2: Score Projection (Agent C)
**File**: `tasks/C2_score.py`
**Description**: Compute projected GM score from per-slot L values

---

## Communication Protocol

### Shared Artifacts Directory
```
/home/ubuntu/main_GA/xaglab/artifacts/
├── lns/           # Agent A outputs
├── schedules/     # Agent B outputs (.kmb circuits)
├── verify/        # Agent C outputs
└── status/        # Coordination files
    ├── agent_a_status.json
    ├── agent_b_status.json
    ├── agent_c_status.json
    └── task_queue.json
```

### Status File Format
```json
{
  "agent": "A",
  "status": "running|idle|blocked|done",
  "current_task": "A1_lns_search",
  "progress": {"slot": 0, "seed": 42, "iteration": 5000, "best_obj": "(223, 1, 141)"},
  "last_update": "2024-12-28T10:30:00Z",
  "next_action": "continue|wait_for_B|handoff_to_C"
}
```

### Handoff Protocol
1. Agent A completes LNS → writes `artifacts/lns/slot_X_best.ir.json`
2. Agent A updates `status/agent_a_status.json` with `next_action: "handoff_to_B"`
3. Agent B polls status, picks up task, compiles → writes `artifacts/schedules/slot_X.kmb`
4. Agent B updates `status/agent_b_status.json` with `next_action: "handoff_to_C"`
5. Agent C verifies → writes `artifacts/verify/slot_X_result.json`
6. Agent C updates `status/agent_c_status.json` with result

---

## Quick Start Commands

### Agent A (Colab) - Start LNS Search
```bash
cd /home/ubuntu/main_GA/xaglab
# Run on specific slots
python tasks/A1_lns_search.py --slots 0,1,2 --seeds 42,123,456 --hours 1.0
# Or all slots
python tasks/A1_lns_search.py --all --hours 1.5
```

### Agent B (Local) - Build Scheduler
```bash
cd /home/ubuntu/main_GA/xaglab
# Test factorization scheduler
python -m xaglab.synth.schedule test_factorization
# Or implement in schedule.py
vim xaglab/synth/schedule.py
```

### Agent C (Colab) - Verify
```bash
cd /home/ubuntu/main_GA/xaglab
python tasks/C1_verify.py --input artifacts/schedules/slot_0.kmb
```

### Monitor All Agents
```bash
cd /home/ubuntu/main_GA/xaglab
python tasks/monitor.py  # Shows all agent status
```

---

## Current Blocker
**The pebbling scheduler (Task B1) is the critical path**. 
- Round-trip extract→emit works ✅
- LNS finds reductions ✅
- But deleted/modified nodes can't be compiled without B1

**Agent B should focus on B1 first**, while Agent A runs LNS in parallel.

---

## Success Criteria
| Metric | Current | Target |
|--------|---------|--------|
| Total CCX | 3,220 | ≤3,022 (34.0) / ≤2,755 (34.5) |
| Chemistry L/pass | 3,220 | ≤3,022 / ≤2,755 |
| Valid circuits | 0/15 | 15/15 |
| Official score | 33.685 | ≥34.0 |

---

## Emergency Fallback
If pebbling scheduler takes too long:
1. Agent A: Find *only* `flip_control` moves (no deletions) - these preserve schedule
2. Agent B: Use surgical schedule adapter for form-only changes
3. Agent C: Verify and submit

See `IMPLEMENTATION_PLAN.md` for surgical adapter approach.