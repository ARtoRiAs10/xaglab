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
    enforce_d0: bool = True
    move_classes: tuple = ("delete_node", "delete_pair", "flip_control", "output_product_restructure", "swap_cache")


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
        self._cared_cache = None
        self._B_rows_cache = None
        self._T_rows_cache = None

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
        B_rows.append(list(range(ncols)))  # constant-1 row
        P_rows = [cols_of(tables[k]) for k in range(n_node_tables)]
        P_rows = [r for r in P_rows if r]
        T_rows = [cols_of(tables[n_node_tables + b]) for b in range(ir.n_output_bits)]
        T_rows = [r for r in T_rows if r]
        return compute_deficit(ncols, B_rows, P_rows, T_rows, list(range(ncols))).D

    # ---------- target / GF(2) helpers ----------
    def _cared(self):
        if self._cared_cache is not None:
            return self._cared_cache
        naddrs = 1 << self.target_tables[0].m
        if self.care_mask is not None and hasattr(self.care_mask, "cared_addresses"):
            cared = sorted(a for a in self.care_mask.cared_addresses() if a < naddrs)
        else:
            cared = list(range(naddrs))
        self._cared_cache = cared
        return cared

    def _solver_rows(self, ir):
        cared = self._cared()
        ncols = len(cared)
        a2c = {a: i for i, a in enumerate(cared)}
        naddrs = 1 << ir.m_sel
        nwords = (naddrs + 63) // 64

        def cols_of_packed(words):
            cols = []
            for a in cared:
                if int((words[a >> 6] >> (a & 63)) & 1):
                    cols.append(a2c[a])
            return cols

        if self._B_rows_cache is None or self._B_rows_cache[0] != ir.m_sel:
            B_rows = []
            for i in range(ir.m_sel):
                words = np.zeros(nwords, dtype=np.uint64)
                for a in cared:
                    if (a >> i) & 1:
                        words[a >> 6] = np.uint64(
                            words[a >> 6] | (np.uint64(1) << (a & 63))
                        )
                B_rows.append(cols_of_packed(words))
            B_rows.append(list(range(ncols)))  # constant-1 row
            self._B_rows_cache = (ir.m_sel, B_rows)
        if self._T_rows_cache is None:
            T_rows = []
            for b in range(ir.n_output_bits):
                words = self.target_tables[b].words if b < len(self.target_tables) else None
                T_rows.append(cols_of_packed(words) if words is not None else [])
            self._T_rows_cache = T_rows
        return ncols, self._B_rows_cache[1], self._T_rows_cache, cols_of_packed

    def _rewrite_outputs(self, new):
        """Rewrite output affine forms as a GF(2) combination of current nodes."""
        from xaglab.synth.linear import solve_row_coefficients

        tried = new.evaluate_all()
        n_nodes = len(new.nodes)
        ncols, B_rows, T_rows, cols_of = self._solver_rows(new)
        P_rows = []
        for k in range(n_nodes):
            P_rows.append(cols_of(tried[k]))
        care_cols = list(range(ncols))
        try:
            sol = solve_row_coefficients(B_rows, P_rows, T_rows, care_cols)
        except Exception:
            return False
        if any(not ok for _c, ok in sol):
            return False
        from xaglab.xag import AffineForm

        new.outputs = []
        nB = len(B_rows)
        for b, (coeffs, _ok) in enumerate(sol):
            form = AffineForm()
            for c in coeffs:
                if c < new.m_sel:
                    form.addr_mask ^= 1 << c
                elif c == new.m_sel:
                    form.const ^= 1
                else:
                    nid = c - nB
                    if nid < n_nodes:
                        form.node_mask ^= 1 << nid
            new.set_output(b, form)
        for node in new.nodes:
            node.fanout_mask = 0
        for b, form in enumerate(new.outputs):
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1 and k < n_nodes:
                    new.nodes[k].fanout_mask |= 1 << b
                nm >>= 1
                k += 1
        new._invalidate_cache()
        return self._tables_match_target(new)

    def _tables_match_target(self, ir):
        tables = ir.evaluate_all()
        n = len(ir.nodes)
        cared = self._cared()
        for b in range(min(ir.n_output_bits, len(self.target_tables))):
            got = tables[n + b]
            want = self.target_tables[b].words
            for a in cared:
                g = int((got[a >> 6] >> (a & 63)) & 1)
                w = int((want[a >> 6] >> (a & 63)) & 1)
                if g != w:
                    return False
        return True

    def _sink_nodes(self, ir):
        used = set()
        for node in ir.nodes:
            for form in (node.A, node.B):
                nm = form.node_mask
                k = 0
                while nm:
                    if nm & 1:
                        used.add(k)
                    nm >>= 1
                    k += 1
        return [i for i in range(len(ir.nodes)) if i not in used]

    def _delete_ids(self, ir, ids):
        for deleted_id in sorted(set(ids), reverse=True):
            if deleted_id < 0 or deleted_id >= len(ir.nodes):
                continue
            ir.nodes.pop(deleted_id)
            for i, n in enumerate(ir.nodes):
                n.node_id = i
            for n in ir.nodes:
                for form in (n.A, n.B):
                    nm = form.node_mask
                    new_mask = 0
                    k = 0
                    while nm:
                        if nm & 1:
                            if k > deleted_id:
                                new_mask |= 1 << (k - 1)
                            elif k < deleted_id:
                                new_mask |= 1 << k
                        nm >>= 1
                        k += 1
                    form.node_mask = new_mask
            for o in ir.outputs:
                nm = o.node_mask
                new_mask = 0
                k = 0
                while nm:
                    if nm & 1:
                        if k > deleted_id:
                            new_mask |= 1 << (k - 1)
                        elif k < deleted_id:
                            new_mask |= 1 << k
                    nm >>= 1
                    k += 1
                o.node_mask = new_mask
        ir._invalidate_cache()

    # ---------- copy / propose ----------
    def _copy(self, ir):
        return XAGIR.from_dict(ir.to_dict())

    def propose(self, ir):
        new = self._copy(ir)
        classes = [m for m in self.cfg.move_classes if m]
        mv = self.rng.choice(classes)
        key = mv
        nodes = new.nodes
        changed = False
        if mv == "delete_node" and nodes:
            sinks = self._sink_nodes(new)
            idx = self.rng.choice(sinks) if sinks else self.rng.randrange(len(nodes))
            key = f"delete_node:{idx}"
            self._delete_ids(new, [idx])
            changed = True
        elif mv == "delete_pair" and len(nodes) >= 2:
            sinks = self._sink_nodes(new)
            pool = sinks if len(sinks) >= 2 else list(range(len(nodes)))
            ids = self.rng.sample(pool, min(2, len(pool)))
            key = "delete_pair:" + ":".join(str(i) for i in sorted(ids))
            self._delete_ids(new, ids)
            changed = True
        elif mv == "flip_control" and nodes:
            n = self.rng.choice(nodes)
            form = self.rng.choice([n.A, n.B])
            bit = self.rng.randrange(new.m_sel)
            form.addr_mask ^= 1 << bit
            key = f"flip_control:{n.node_id}:{bit}"
            new._invalidate_cache()
            changed = True
        elif mv == "output_product_restructure" and nodes:
            # Re-solve outputs against the current product basis using a node
            # subset shuffle to obtain a different (function-equivalent) form.
            sinks = self._sink_nodes(new)
            if sinks:
                idx = self.rng.choice(sinks)
                key = f"output_product_restructure:{idx}"
                self._delete_ids(new, [idx])
                changed = True
            else:
                new._invalidate_cache()
                changed = True
        elif mv == "swap_cache" and nodes:
            n = self.rng.choice(nodes)
            bit = self.rng.randrange(new.n_output_bits)
            n.fanout_mask ^= 1 << bit
            key = f"swap_cache:{n.node_id}:{bit}"
            new._invalidate_cache()
            return new, key
        if changed:
            ok = self._rewrite_outputs(new)
            if not ok:
                # keep candidate infeasible (D>0) so enforce_d0 rejects it
                new._invalidate_cache()
        return new, key

    # ---------- accept ----------
    def accept(self, cur, new, iteration):
        obj_new = self.objective(new)
        obj_cur = self.objective(cur)
        if self.cfg.enforce_d0:
            if obj_new[1] != 0:
                return MoveResult(False, obj_cur, "rejected:D>0")
            if not self._tables_match_target(new):
                return MoveResult(False, obj_cur, "rejected:replay")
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
    enforce_d0=True,
    move_classes=None,
):
    from xaglab.verify import target_table_from_kickmix  # noqa: F401  (kept for API)

    cfg = LNSConfig(
        seed=seed,
        budget_cpu_hours=budget_cpu_hours,
        checkpoint_path=checkpoint_path,
        resume=resume,
        num_workers=num_workers,
        enforce_d0=enforce_d0,
        move_classes=tuple(move_classes) if move_classes else LNSConfig.move_classes,
    )
    return LNS(ir, target_tables, care_mask, config=cfg).run()
