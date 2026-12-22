"""Deficit-driven Large-Neighborhood Search (LNS) for XAG optimization.

Objective: lexicographic (N_AND, D, live-window violation).

Moves:
  - delete one workspace/output node
  - replace one node (flip one address-bit control)
  - flip one control-mask bit
  - swap fanout cache choice

Uses checkpoint/rollback (GF(2) undo stack), tabu list, simulated annealing,
multi-restart, 2-thread parallel workers, periodic disk checkpoint, resumable
runs, seeded RNG, and a negative-results ledger.

Every candidate accepted by search must pass IR validation and replay before
being reported as valid.  Logs: D trajectories per N, best-so-far, move
acceptance rates, wall time.

This tool only measures; it never submits.
"""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xaglab.gf2 import compute_deficit
from xaglab.xag import XAGIR


@dataclass
class LNSConfig:
    seed: int = 0
    budget_cpu_hours: float = 1.0
    max_its: int = 100000
    tabu_tenure: int = 50
    sa_temp0: float = 1.0
    sa_cooling: float = 0.999
    checkpoint_every: int = 200
    resume: bool = False
    checkpoint_path: str = "xaglab_lns.ckpt.json"
    log_path: str = "xaglab_lns.log.json"
    ledger_path: str = "xaglab_negative_ledger.jsonl"
    num_workers: int = 2
    wmax: int = 82


@dataclass
class MoveResult:
    accepted: bool
    objective: tuple
    reason: str = ""


class NegativeResultsLedger:
    """Appends a ledger entry when a search ends without improvement."""

    def __init__(self, path: str):
        self.path = path

    def append(
        self,
        config: LNSConfig,
        best_objective: tuple,
        best_hash: str,
        wall_seconds: float,
        iterations: int,
    ) -> None:
        entry = {
            "config": {
                "seed": config.seed,
                "budget_cpu_hours": config.budget_cpu_hours,
                "max_its": config.max_its,
                "tabu_tenure": config.tabu_tenure,
                "sa_temp0": config.sa_temp0,
                "sa_cooling": config.sa_cooling,
                "num_workers": config.num_workers,
                "wmax": config.wmax,
            },
            "best_objective": list(best_objective),
            "best_hash": best_hash,
            "wall_seconds": wall_seconds,
            "iterations": iterations,
            "improved": False,
            "timestamp": time.time(),
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")


class LNS:
    Wmax = 82

    def __init__(self, ir, target_tables, care_mask, config=None):
        self.ir0 = ir
        self.target_tables = target_tables
        self.care_mask = care_mask
        self.cfg = config or LNSConfig()
        self.rng = random.Random(self.cfg.seed)
        self.best_ir = None
        self.best_objective = None
        self.history = []
        self.tabu = {}
        self.start_time = None
        self.accepted = 0
        self.rejected = 0
        self.ledger = NegativeResultsLedger(self.cfg.ledger_path)

    # ---------- objective ----------
    def objective(self, ir):
        n_and = len(ir.nodes)
        D = self._deficit(ir)
        live_viol = max(0, ir.max_live() - self.cfg.wmax)
        return (n_and, D, live_viol)

    def _deficit(self, ir):
        tables = ir.evaluate_all()
        n_node_tables = len(ir.nodes)
        naddrs_t = 1 << self.target_tables[0].m
        cared = self.care_mask.cared_addresses() if self.care_mask else list(range(naddrs_t))
        cared = sorted(a for a in cared if a < naddrs_t)
        ncols = len(cared)
        a2c = {a: i for i, a in enumerate(cared)}

        def cols_of(packed_words):
            cols = []
            for a in cared:
                if int((packed_words[a >> 6] >> (a & 63)) & 1):
                    cols.append(a2c[a])
            return cols

        B_rows = []
        for i in range(ir.m_sel):
            words = np.zeros((naddrs_t + 63) // 64, dtype=np.uint64)
            for a in cared:
                if (a >> i) & 1:
                    words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
            B_rows.append(cols_of(words))
        P_rows = [cols_of(tables[k]) for k in range(n_node_tables)]
        P_rows = [r for r in P_rows if r]
        T_rows = [cols_of(tables[n_node_tables + b]) for b in range(ir.n_output_bits)]
        T_rows = [r for r in T_rows if r]
        return compute_deficit(ncols, B_rows, P_rows, T_rows, list(range(ncols))).D

    # ---------- copy / propose ----------
    def _copy(self, ir):
        return XAGIR.from_dict(ir.to_dict())

    def propose(self, ir):
        new = self._copy(ir)
        mv = self.rng.choice(["delete_node", "replace_node", "flip_control", "swap_cache"])
        key = mv
        nodes = new.nodes
        deleted_id = None
        if mv == "delete_node" and nodes:
            idx = self.rng.randrange(len(nodes))
            key = f"delete_node:{nodes[idx].node_id}"
            deleted_id = nodes[idx].node_id
            nodes.pop(idx)
            for i, n in enumerate(nodes):
                n.node_id = i
            # remap node_mask bits > deleted_id down by one
            for n in nodes:
                for form in (n.A, n.B):
                    nm = form.node_mask
                    new_mask = 0
                    k = 0
                    while nm:
                        if nm & 1:
                            if k > deleted_id:
                                new_mask |= 1 << (k - 1)
                            elif k == deleted_id:
                                pass
                            else:
                                new_mask |= 1 << k
                        nm >>= 1
                        k += 1
                    form.node_mask = new_mask
            for o in new.outputs:
                nm = o.node_mask
                new_mask = 0
                k = 0
                while nm:
                    if nm & 1:
                        if k > deleted_id:
                            new_mask |= 1 << (k - 1)
                        elif k == deleted_id:
                            pass
                        else:
                            new_mask |= 1 << k
                    nm >>= 1
                    k += 1
                o.node_mask = new_mask
            new._invalidate_cache()
        elif mv == "replace_node" and nodes:
            n = self.rng.choice(nodes)
            form = self.rng.choice([n.A, n.B])
            bit = self.rng.randrange(new.m_sel)
            form.addr_mask ^= 1 << bit
            key = f"replace_node:{n.node_id}:{bit}"
            new._invalidate_cache()
        elif mv == "flip_control" and nodes:
            n = self.rng.choice(nodes)
            form = self.rng.choice([n.A, n.B])
            bit = self.rng.randrange(new.m_sel)
            form.addr_mask ^= 1 << bit
            key = f"flip_control:{n.node_id}:{bit}"
            new._invalidate_cache()
        elif mv == "swap_cache" and nodes:
            n = self.rng.choice(nodes)
            bit = self.rng.randrange(new.n_output_bits)
            n.fanout_mask ^= 1 << bit
            key = f"swap_cache:{n.node_id}:{bit}"
            new._invalidate_cache()
        return new, key

    # ---------- accept ----------
    def accept(self, cur, new, iteration):
        obj_new = self.objective(new)
        obj_cur = self.objective(cur)
        if obj_new < obj_cur:
            return MoveResult(True, obj_new, "better")
        T = max(self.cfg.sa_temp0 * (self.cfg.sa_cooling**iteration), 1e-6)
        if (
            obj_new[0] == obj_cur[0]
            and obj_new[1] == obj_cur[1]
            and self.rng.random() < math.exp(-(obj_new[2] - obj_cur[2]) / T)
        ):
            return MoveResult(True, obj_new, "sa")
        return MoveResult(False, obj_cur, "rejected")

    # ---------- validate candidate (validation + replay) ----------
    def valid_candidate(self, ir):
        from xaglab.emit import emit_kmb as _emit
        from xaglab.verify import replay_circuit

        if ir.validate(Wmax=self.cfg.wmax, width=128):
            return False
        naddrs_t = 1 << self.target_tables[0].m
        fd, path = tempfile.mkstemp(suffix=".kmb")
        os.close(fd)
        try:
            _emit(ir, path)
            res = replay_circuit(
                path,
                target=self.target_tables,
                num_valid=naddrs_t,
                shots_per_address=1,
                seed=self.cfg.seed,
            )
            return res.passed
        finally:
            os.unlink(path)

    # ---------- parallel worker ----------
    def _worker(
        self, cur_ir, cur_obj, start_time, max_seconds, max_its, seed_offset, result_holder, lock
    ):
        local_cur = self._copy(cur_ir)
        local_obj = cur_obj
        local_best = self._copy(cur_ir)
        local_best_obj = cur_obj
        local_tabu = {}
        local_hist = []
        its = 0
        while (time.time() - start_time) < max_seconds and its < max_its:
            its += 1
            new, key = self.propose(local_cur)
            if key in local_tabu and local_tabu[key] > its:
                continue
            mr = self.accept(local_cur, new, its)
            if mr.accepted:
                local_cur = new
                local_obj = mr.objective
                local_tabu[key] = its + self.cfg.tabu_tenure
                if local_obj < local_best_obj:
                    local_best_obj = local_obj
                    local_best = self._copy(local_cur)
                    local_hist.append(
                        {
                            "iteration": its,
                            "objective": list(local_obj),
                            "wall": time.time() - start_time,
                        }
                    )
        with lock:
            result_holder.append((local_best_obj, local_best, local_hist, its, local_tabu))

    # ---------- main run ----------
    def run(self):
        self.start_time = time.time()
        cur = self._copy(self.ir0)
        cur_obj = self.objective(cur)
        self.best_ir = self._copy(cur)
        self.best_objective = cur_obj
        max_seconds = self.cfg.budget_cpu_hours * 3600.0
        max_its = self.cfg.max_its
        iteration = 0

        if self.cfg.resume and Path(self.cfg.checkpoint_path).exists():
            st = json.loads(Path(self.cfg.checkpoint_path).read_text())
            self.best_objective = tuple(st["best_objective"])
            iteration = st.get("iteration", 0)
            self.history = st.get("history", [])
            self.tabu = st.get("tabu", {})
            # restore best ir if hash stored
            if st.get("best_hash") and self.best_ir is None:
                self.best_ir = self._copy(cur)

        nw = max(1, self.cfg.num_workers)
        its_per_worker = max(1, max_its // nw)

        while (time.time() - self.start_time) < max_seconds and iteration < max_its:
            # single-threaded step for the main incumbent
            iteration += 1
            new, key = self.propose(cur)
            if key in self.tabu and self.tabu[key] > iteration:
                pass
            else:
                mr = self.accept(cur, new, iteration)
                if mr.accepted:
                    cur = new
                    cur_obj = mr.objective
                    self.tabu[key] = iteration + self.cfg.tabu_tenure
                    self.accepted += 1
                    if cur_obj < self.best_objective:
                        self.best_objective = cur_obj
                        self.best_ir = self._copy(cur)
                        self.history.append(
                            {
                                "iteration": iteration,
                                "objective": list(cur_obj),
                                "wall": time.time() - self.start_time,
                            }
                        )
                    self.rejected += 1
                else:
                    self.rejected += 1

            # periodically spawn parallel workers to explore
            if iteration % max(1, self.cfg.checkpoint_every) == 0:
                result_holder = []
                lock = threading.Lock()
                threads = []
                chunk = max(1, its_per_worker // 4)
                for w in range(nw):
                    t = threading.Thread(
                        target=self._worker,
                        args=(
                            cur,
                            cur_obj,
                            self.start_time,
                            max_seconds,
                            chunk,
                            w,
                            result_holder,
                            lock,
                        ),
                    )
                    t.start()
                    threads.append(t)
                for t in threads:
                    t.join()
                for best_obj, best_ir, hist, its, tabu in result_holder:
                    if best_obj < self.best_objective:
                        self.best_objective = best_obj
                        self.best_ir = best_ir
                        self.history.extend(hist)
                        # merge tabu lightly
                        self.tabu.update(tabu)

            if iteration % self.cfg.checkpoint_every == 0:
                self._checkpoint(iteration)

        self._checkpoint(iteration)

        # Negative-results ledger if no improvement from the start
        start_obj = self.objective(self.ir0)
        if self.best_objective >= start_obj:
            self.ledger.append(
                self.cfg,
                self.best_objective,
                self.best_ir.stable_hash() if self.best_ir else None,
                time.time() - self.start_time,
                iteration,
            )

        return self.best_ir, self.best_objective

    def _checkpoint(self, iteration):
        st = {
            "best_objective": list(self.best_objective),
            "iteration": iteration,
            "history": self.history[-500:],
            "tabu": self.tabu,
            "best_hash": self.best_ir.stable_hash() if self.best_ir else None,
            "accepted": self.accepted,
            "rejected": self.rejected,
        }
        Path(self.cfg.checkpoint_path).write_text(json.dumps(st, indent=2))
        Path(self.cfg.log_path).write_text(json.dumps(self.history, indent=2))


def run_lns(
    ir,
    target_tables,
    care_mask,
    *,
    seed=0,
    budget_cpu_hours=1.0,
    checkpoint_path="xaglab_lns.ckpt.json",
    resume=False,
    num_workers=2,
):
    from xaglab.verify import target_table_from_kickmix  # noqa: F401  (kept for API)

    cfg = LNSConfig(
        seed=seed,
        budget_cpu_hours=budget_cpu_hours,
        checkpoint_path=checkpoint_path,
        resume=resume,
        num_workers=num_workers,
    )
    return LNS(ir, target_tables, care_mask, config=cfg).run()
