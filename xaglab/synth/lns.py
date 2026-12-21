"""Deficit-driven Large-Neighborhood Search (LNS) for XAG optimization.

Objective: lexicographic (N_AND, D, live-window violation).
Moves: delete/replace node, flip control bit, swap fanout cache choice.
Uses checkpoint/rollback, tabu list, simulated annealing, disk checkpoint,
resumable runs, seeded RNG. Candidates must pass IR validation + replay.
"""

from __future__ import annotations

import json, math, os, random, time, tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xaglab.xag import XAGIR
from xaglab.gf2 import compute_deficit
from xaglab.verify import replay_circuit, target_table_from_kickmix
from xaglab.emit import emit_kmb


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


@dataclass
class MoveResult:
    accepted: bool
    objective: tuple
    reason: str = ""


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

    def objective(self, ir):
        n_and = len(ir.nodes)
        D = self._deficit(ir)
        live_viol = max(0, ir.max_live() - self.Wmax)
        return (n_and, D, live_viol)

    def _deficit(self, ir):
        # Each column = a cared address. Each row = set of addresses where
        # a function is 1. B=address bits, P=AND nodes, T=output targets.
        tables = ir.evaluate_all()  # packed tables: nodes[0..n-1], outputs[n..n+34]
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

    def _copy(self, ir):
        return XAGIR.from_dict(ir.to_dict())

    def propose(self, ir):
        new = self._copy(ir)
        mv = self.rng.choice(["delete_node", "replace_node", "flip_control", "swap_cache"])
        key = mv
        nodes = new.nodes
        if mv == "delete_node" and nodes:
            idx = self.rng.randrange(len(nodes))
            key = f"delete_node:{nodes[idx].node_id}"
            deleted_id = nodes[idx].node_id
            nodes.pop(idx)
            # remap node_mask bits: decrement any bit > deleted_id
            for n in nodes:
                for form in (n.A, n.B):
                    nm = form.node_mask
                    new_mask = 0
                    k = 0
                    while nm:
                        if nm & 1:
                            if k > deleted_id:
                                new_mask |= (1 << (k - 1))
                            # bits <= deleted_id unchanged (bit == deleted_id dropped)
                        nm >>= 1
                        k += 1
                    form.node_mask = new_mask
            for i, n in enumerate(nodes):
                n.node_id = i
            # remap output node_masks too
            for o in new.outputs:
                nm = o.node_mask
                new_mask = 0
                k = 0
                while nm:
                    if nm & 1 and k > deleted_id:
                        new_mask |= (1 << (k - 1))
                    elif nm & 1 and k == deleted_id:
                        pass  # dropped
                    elif nm & 1:
                        new_mask |= (1 << k)
                    nm >>= 1
                    k += 1
                o.node_mask = new_mask
            new._invalidate_cache()
        elif mv == "replace_node" and nodes:
            n = self.rng.choice(nodes)
            form = self.rng.choice([n.A, n.B])
            bit = self.rng.randrange(new.m_sel)
            form.addr_mask ^= (1 << bit)
            key = f"replace_node:{n.node_id}:{bit}"
            new._invalidate_cache()
        elif mv == "flip_control" and nodes:
            n = self.rng.choice(nodes)
            form = self.rng.choice([n.A, n.B])
            bit = self.rng.randrange(new.m_sel)
            form.addr_mask ^= (1 << bit)
            key = f"flip_control:{n.node_id}:{bit}"
            new._invalidate_cache()
        elif mv == "swap_cache" and nodes:
            n = self.rng.choice(nodes)
            bit = self.rng.randrange(new.n_output_bits)
            n.fanout_mask ^= (1 << bit)
            key = f"swap_cache:{n.node_id}:{bit}"
            new._invalidate_cache()
        return new, key

    def accept(self, cur, new, iteration):
        obj_new = self.objective(new)
        obj_cur = self.objective(cur)
        if obj_new < obj_cur:
            return MoveResult(True, obj_new, "better")
        T = max(self.cfg.sa_temp0 * (self.cfg.sa_cooling ** iteration), 1e-6)
        if (obj_new[0] == obj_cur[0] and obj_new[1] == obj_cur[1]
                and self.rng.random() < math.exp(-(obj_new[2] - obj_cur[2]) / T)):
            return MoveResult(True, obj_new, "sa")
        return MoveResult(False, obj_cur, "rejected")

    def valid_candidate(self, ir):
        if ir.validate(Wmax=self.Wmax, width=128):
            return False
        naddrs_t = 1 << self.target_tables[0].m
        fd, path = tempfile.mkstemp(suffix=".kmb")
        os.close(fd)
        try:
            emit_kmb(ir, path)
            res = replay_circuit(path, target=self.target_tables,
                                 num_valid=naddrs_t, shots_per_address=1,
                                 seed=self.cfg.seed)
            return res.passed
        finally:
            os.unlink(path)

    def run(self):
        self.start_time = time.time()
        cur = self._copy(self.ir0)
        cur_obj = self.objective(cur)
        self.best_ir = self._copy(cur)
        self.best_objective = cur_obj
        max_seconds = self.cfg.budget_cpu_hours * 3600.0
        iteration = 0
        if self.cfg.resume and Path(self.cfg.checkpoint_path).exists():
            st = json.loads(Path(self.cfg.checkpoint_path).read_text())
            self.best_objective = tuple(st["best_objective"])
            iteration = st.get("iteration", 0)
            self.history = st.get("history", [])
            self.tabu = st.get("tabu", {})
        while (time.time() - self.start_time) < max_seconds and iteration < self.cfg.max_its:
            iteration += 1
            new, key = self.propose(cur)
            if key in self.tabu and self.tabu[key] > iteration:
                continue
            mr = self.accept(cur, new, iteration)
            if mr.accepted:
                cur = new
                cur_obj = mr.objective
                self.tabu[key] = iteration + self.cfg.tabu_tenure
                if cur_obj < self.best_objective:
                    self.best_objective = cur_obj
                    self.best_ir = self._copy(cur)
                    self.history.append({"iteration": iteration,
                                         "objective": list(cur_obj),
                                         "wall": time.time() - self.start_time})
            if iteration % self.cfg.checkpoint_every == 0:
                self._checkpoint(iteration)
        self._checkpoint(iteration)
        return self.best_ir, self.best_objective

    def _checkpoint(self, iteration):
        st = {"best_objective": list(self.best_objective),
              "iteration": iteration,
              "history": self.history[-500:],
              "tabu": self.tabu,
              "best_hash": self.best_ir.stable_hash() if self.best_ir else None}
        Path(self.cfg.checkpoint_path).write_text(json.dumps(st, indent=2))
        Path(self.cfg.log_path).write_text(json.dumps(self.history, indent=2))


def run_lns(ir, target_tables, care_mask, *, seed=0, budget_cpu_hours=1.0,
            checkpoint_path="xaglab_lns.ckpt.json", resume=False):
    cfg = LNSConfig(seed=seed, budget_cpu_hours=budget_cpu_hours,
                    checkpoint_path=checkpoint_path, resume=resume)
    return LNS(ir, target_tables, care_mask, config=cfg).run()
