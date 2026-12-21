# LNS search — how to add a new move class

The deficit-driven Large-Neighborhood Search lives in `xaglab/synth/lns.py`.
A move is a function that takes the current `XAGIR` and returns
`(new_ir, move_key)` where `move_key` is a string used for the tabu list.

## Steps to add a move class

1. **Add a move name** to the `self.rng.choice([...])` list in `LNS.propose()`.

2. **Implement the move** in the same `if/elif` chain:
   - `new = self._copy(ir)` — deep copy via `XAGIR.from_dict(ir.to_dict())`.
   - Mutate `new.nodes` / `new.outputs` / node `fanout_mask`.
   - When deleting/reordering nodes, **remap all `node_mask` bits** in
     remaining nodes and outputs so references stay valid (see the
     `delete_node` branch for the remap pattern).
   - `new._invalidate_cache()` so `evaluate_all()` recomputes.
   - Build a unique `key` (e.g. `f"my_move:{node_id}:{bit}"`) for tabu.

3. **Tabu** is checked in `LNS.run()`:
   ```
   if key in self.tabu and self.tabu[key] > iteration:
       continue
   ```
   Set `self.tabu[key] = iteration + self.cfg.tabu_tenure` on accept.

4. **Acceptance** is in `LNS.accept()`: lexicographic objective
   `(N_AND, D, live_violation)`; better always accepts, simulated-annealing
   accepts equal-N_AND/equal-D side moves.

5. **Validity gate**: every accepted candidate should pass
   `LNS.valid_candidate(ir)` (IR validation + replay against the target
   table) before being reported valid. Currently the MVP accepts on objective
   alone; wire `valid_candidate` into `run()` for strict checking.

6. **Checkpoint / resume**: `LNS._checkpoint(iteration)` writes
   `best_objective`, `iteration`, `history`, `tabu`, `best_hash` to disk;
   `run()` restores them when `cfg.resume` is set. D trajectories are logged
   to `cfg.log_path`.

## Objective

```
objective(ir) = (len(ir.nodes), _deficit(ir), max(0, ir.max_live() - Wmax))
```

D is computed with the GF(2) undo stack for fast candidate re-evaluation.
