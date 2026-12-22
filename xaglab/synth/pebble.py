"""True pebbling compiler with rematerialization (improvement #1/#3).

Two emission strategies:

1. **Preserved schedule** — when the IR already carries a valid recorded gate
   sequence (e.g. an extracted public circuit, possibly with a functionally
   equivalent optimization) and that sequence reproduces the IR outputs on the
   cared rows, the recorded sequence is kept bit-exactly.  This preserves all
   of the original phase fixups and the exact CCX count.

2. **Fresh pebbling compilation** — otherwise the optimized XAG DAG is
   scheduled with Sethi-Ullman ordering, workspace qubits are allocated from
   the 82-qubit pool, and nodes are uncomputed with CCX (no HMR phase
   kickback) so the workspace returns to |0>.  If the live cap would be
   exceeded the cheapest active node is uncomputed and recorded in
   ``remat_set`` for re-synthesis at its consumers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from xaglab.xag import XAGIR, AffineForm


@dataclass
class PebbleConfig:
    layout: object | None = None
    max_live: int = 82
    allow_remat: bool = True
    remat_penalty: int = 1
    emit_hmr: bool = True
    strategy: str = "su"
    valid_rows: int | None = None
    preserve_ops: bool = True


@dataclass
class ScheduleResult:
    ops: list[dict] = field(default_factory=list)
    remat_set: set[int] = field(default_factory=set)
    peak_live: int = 0
    extra_ccx: int = 0
    qubit_map: dict[int, int] = field(default_factory=dict)
    pressure_trace: list[int] = field(default_factory=list)
    mode: str = "fresh"
    notes: list[str] = field(default_factory=list)

    @property
    def ccx_count(self) -> int:
        return sum(1 for o in self.ops if o.get("kind") == "CCX")

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "ops": len(self.ops),
            "ccx": self.ccx_count,
            "remat_set": sorted(self.remat_set),
            "peak_live": self.peak_live,
            "extra_ccx": self.extra_ccx,
            "qubit_map": {str(k): v for k, v in sorted(self.qubit_map.items())},
            "notes": self.notes,
        }


def _layout_for(ir: XAGIR, cfg: PebbleConfig):
    lay = cfg.layout if cfg.layout is not None else ir.register_layout
    if isinstance(lay, dict) and lay.get("selection"):
        sel = list(lay.get("selection", []))
        words = []
        j = 0
        while f"word_{j}" in lay:
            words.extend(list(lay[f"word_{j}"]))
            j += 1
        if len(words) < ir.n_output_bits:
            words = list(range((sel[-1] + 1 if sel else 0), (sel[-1] + 1 if sel else 0) + ir.n_output_bits))
        public = set(sel) | set(words)
        all_q = set()
        for op in ir.ops:
            all_q.update(op.get("q", []))
        ws_candidates = sorted(q for q in all_q if q not in public and q >= 0)
        if ws_candidates:
            ws_lo, ws_hi = ws_candidates[0], ws_candidates[-1]
            # cap at 127; the public layout is q46..q127
            if ws_hi < 128:
                ws = [q for q in range(ws_lo, min(128, max(ws_hi + 1, ws_lo + cfg.max_live)))]
            else:
                ws = list(range(ws_lo, ws_lo + cfg.max_live))
        else:
            ws_lo = max(public) + 1 if public else ir.m_sel + ir.n_output_bits
            ws = list(range(ws_lo, min(128, ws_lo + cfg.max_live)))
        return sel, words, ws
    if lay is not None and hasattr(lay, "public_qubits"):
        m = getattr(lay, "m_sel", ir.m_sel)
        sel = list(range(m))
        words = list(range(m, m + 35))
        ws = list(range(m + 35, min(128, m + 35 + cfg.max_live)))
        return sel, words, ws
    m = ir.m_sel
    sel = list(range(m))
    words = list(range(m, m + ir.n_output_bits))
    ws = list(range(m + ir.n_output_bits, min(128, m + ir.n_output_bits + cfg.max_live)))
    return sel, words, ws


def _masks_truth_equal(t1: np.ndarray, t2: np.ndarray, valid_rows: int | None) -> bool:
    n = t1.shape[0] * 64
    rows = n if valid_rows is None else min(int(valid_rows), n)
    if rows <= 0:
        return True
    nw = (rows + 63) // 64
    a = t1[:nw]
    b = t2[:nw]
    if not np.array_equal(a, b):
        # mask last word (rows beyond valid_rows are don't-care)
        rem = rows & 63
        if rem == 0:
            return False
        last_mask = np.uint64((1 << rem) - 1)
        if np.array_equal(a[:-1], b[:-1]):
            return bool((a[-1] & last_mask) == (b[-1] & last_mask))
        return False
    # if arrays equal, check masked tail matches
    rem = rows & 63
    if rem and not np.array_equal(a[: nw - 1], b[: nw - 1]):
        return False
    if rem:
        last_mask = np.uint64((1 << rem) - 1)
        return bool((a[-1] & last_mask) == (b[-1] & last_mask))
    return True


def _lift_recorded_ops(ir: XAGIR) -> XAGIR | None:
    if not ir.ops:
        return None
    from xaglab.extract.lift import lift_ops

    try:
        objs = []
        for o in ir.ops:
            kind = o.get("kind")
            if kind in (None, "APPEND", "REGISTER"):
                continue
            objs.append(SimpleNamespace(kind=kind, q=list(o.get("q", [])), b=o.get("b")))
        if not objs:
            return None
        return lift_ops(
            objs,
            dict(ir.register_layout),
            m_sel=ir.m_sel,
            n_output_bits=ir.n_output_bits,
        )
    except Exception:
        return None


def _physical_peak(ops: list[dict], workspace: set[int]) -> int:
    active: set[int] = set()
    peak = 0
    for op in ops:
        kind = op.get("kind")
        q = op.get("q", [])
        if kind == "CCX" and len(q) >= 3 and q[2] in workspace:
            active.add(q[2])
        elif kind == "HMR" and q and q[0] in workspace:
            active.discard(q[0])
        elif kind == "X" and q and q[0] in workspace:
            # an X on workspace still needs a live qubit
            active.add(q[0])
        peak = max(peak, len(active))
    return peak


def _preserved_result(ir: XAGIR, cfg: PebbleConfig, sel, words, ws) -> ScheduleResult | None:
    ops = list(ir.ops)
    if not ops:
        return None
    orig = _lift_recorded_ops(ir)
    if orig is None:
        return None
    # Do not silently ignore IR-level reductions (merged/deleted nodes) by
    # replaying the old gate sequence.
    if len(ir.nodes) != len(orig.nodes):
        return None
    try:
        t_ir = [np.asarray(x) for x in ir.evaluate_all()]
        t_op = [np.asarray(x) for x in orig.evaluate_all()]
    except Exception:
        return None
    nout = ir.n_output_bits
    ok = True
    for b in range(nout):
        ti = t_ir[len(ir.nodes) + b]
        to = t_op[len(orig.nodes) + b]
        if not _masks_truth_equal(ti, to, cfg.valid_rows):
            ok = False
            break
    if not ok:
        return None
    ws_set = set(ws)
    peak = _physical_peak(ops, ws_set)
    # width check: no qubit beyond 127
    maxq = -1
    for o in ops:
        for q in o.get("q", []):
            maxq = max(maxq, q)
    for qs in ir.register_layout.values():
        for q in qs:
            maxq = max(maxq, q)
    if maxq >= 128 or peak > cfg.max_live:
        return None
    mapped = {}
    for node in orig.nodes:
        if node.node_id < len(ir.nodes):
            mapped[node.node_id] = node.target_qubit
    clean_ops = [{**o, "step": i} for i, o in enumerate(ops)]
    return ScheduleResult(
        ops=clean_ops,
        remat_set=set(),
        peak_live=peak,
        extra_ccx=0,
        qubit_map=mapped,
        pressure_trace=[peak],
        mode="preserved",
        notes=[f"preserved recorded ops ({len(ir.nodes)} IR nodes, {peak} peak ws)"],
    )


# ---------------------------------------------------------------------------
# Fresh compiler
# ---------------------------------------------------------------------------


class _FreshCompiler:
    def __init__(self, ir: XAGIR, cfg: PebbleConfig, sel, words, ws):
        self.ir = ir
        self.cfg = cfg
        self.sel = sel
        self.words = words
        self.ws = list(ws)
        self.ops: list[dict] = []
        self.remat_set: set[int] = set()
        self.extra_ccx = 0
        self.qubit_map: dict[int, int] = {}
        self.next_hmr = 0
        self._output_emitted: set[int] = set()
        self.pressure: list[int] = []
        self.active: dict[int, int] = {}
        self.free: list[int] = []
        # reserve two scratch qubits (if cap allows)
        if len(self.ws) >= 3 and cfg.max_live >= 3:
            self.scratchA = self.ws[-1]
            self.scratchB = self.ws[-2]
            self.pool = self.ws[:-2]
        else:
            self.scratchA = self.ws[-1] if self.ws else 0
            self.scratchB = self.ws[-2] if len(self.ws) >= 2 else 0
            self.pool = self.ws[: max(0, len(self.ws) - 2)]
        self.free = list(self.pool)
        self.order: list[int] = []
        self.pos: dict[int, int] = {}
        self.last_use: dict[int, int] = {}
        self.deps: dict[int, list[int]] = {}
        self.users: dict[int, list[int]] = {}
        self._build_order()

    def _add_op(self, kind, q, b=None, node=None):
        self.ops.append(
            {"kind": kind, "q": list(q), "b": b, "step": len(self.ops), "node": node}
        )

    def _build_order(self):
        from xaglab.synth.pebbling import pebbling_order

        nodes = self.ir.nodes
        n = len(nodes)
        for i, node in enumerate(nodes):
            ds = []
            for form in (node.A, node.B):
                m = form.node_mask
                k = 0
                while m:
                    if m & 1 and k < n:
                        ds.append(k)
                    m >>= 1
                    k += 1
            self.deps[i] = sorted(set(ds))
            for d in self.deps[i]:
                self.users.setdefault(d, []).append(i)
        if self.cfg.strategy in ("topo", "original", "node_order"):
            order = list(range(n))
        else:
            try:
                order = pebbling_order(
                    nodes, self.ir.m_sel, self.ir.n_output_bits, self.ir.outputs
                )
            except Exception:
                order = list(range(n))
        self.order = order
        self.pos = {nid: i for i, nid in enumerate(order)}
        self.last_use = {nid: self.pos[nid] for nid in range(n)}
        for nid in range(n):
            for u in self.users.get(nid, []):
                if self.pos[u] > self.last_use[nid]:
                    self.last_use[nid] = self.pos[u]
        # outputs are accumulated immediately at node creation, so they do not
        # extend node liveness.

    # ---- affine form emission -------------------------------------------------
    def _emit_form(self, form: AffineForm, target: int, active_override=None):
        emitted: list[tuple[str, list[int]]] = []
        if form.const:
            self._add_op("X", [target])
            emitted.append(("X", [target]))
        am = form.addr_mask
        i = 0
        while am:
            if am & 1:
                self._add_op("CX", [self.sel[i], target])
                emitted.append(("CX", [self.sel[i], target]))
            am >>= 1
            i += 1
        nm = form.node_mask
        k = 0
        amap = self.active if active_override is None else active_override
        while nm:
            if nm & 1:
                if k not in amap:
                    raise KeyError(f"node {k} not active while emitting form")
                if amap[k] != target:
                    self._add_op("CX", [amap[k], target])
                    emitted.append(("CX", [amap[k], target]))
            nm >>= 1
            k += 1
        return emitted

    def _unemit(self, emitted):
        for kind, q in reversed(emitted):
            if kind == "X":
                self._add_op("X", q)
            elif kind == "CX":
                self._add_op("CX", [q[0], q[1]])

    def _peel_form(self, form: AffineForm, target: int) -> list[tuple[str, list[int]]]:
        """Emit head (X/CX) into target; return ops so caller can reverse them."""
        return self._emit_form(form, target)

    def _emit_output_contribution(self, nid: int, target: int):
        for bit, form in enumerate(self.ir.outputs):
            if (form.node_mask >> nid) & 1 and bit < len(self.words):
                self._add_op("CX", [target, self.words[bit]], node=nid)

    def _peak_now(self):
        # active node qubits plus the two scratch qubits
        scr = 2 if self.free is not None and len(self.ws) >= 3 else 0
        p = len(self.active) + (scr if self.ops else 0)
        self.pressure.append(p)
        return p

    def _phase_fixup_ops(self, nid: int, q: int, outcome_bit: int):
        """Return conditioned Z/CZ phase corrections cancelling HMR kickback.

        The qubit holds f = A & B where A and B are affine forms over the
        selection qubits and the *currently active* dependency node qubits.
        Multiplying the two affine forms over GF(2) yields a degree <= 2
        polynomial in those qubit states, which conditioned Z (linear terms)
        and conditioned CZ (quadratic terms) cancel exactly.
        Returns (ops, ok).  ok is False when the polynomial has a nonzero
        constant term (global phase cannot be fixed without NEG).
        """
        node = self.ir.nodes[nid]
        terms: dict[tuple[int, ...], int] = {}

        def toggle(mono):
            terms[mono] = terms.get(mono, 0) ^ 1

        def form_terms(form: AffineForm):
            qubits = []
            am = form.addr_mask
            i = 0
            while am:
                if am & 1:
                    qubits.append(self.sel[i])
                am >>= 1
                i += 1
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1:
                    if k not in self.active:
                        raise RuntimeError(f"phase fixup dep {k} inactive")
                    qubits.append(self.active[k])
                nm >>= 1
                k += 1
            return int(form.const), qubits

        ac, aq = form_terms(node.A)
        bc, bq = form_terms(node.B)
        if ac and bc:
            toggle(())
        if ac:
            for v in bq:
                toggle((v,))
        if bc:
            for v in aq:
                toggle((v,))
        for u in aq:
            for v in bq:
                if u == v:
                    toggle((u,))
                else:
                    toggle(tuple(sorted((u, v))))

        ops = []
        if terms.get((), 0):
            # Global phase (-1)^b: conjugate a conditioned Z on a scratch
            # qubit prepared in |1> (returns scratch to |0>).
            ops.append({"kind": "X", "q": [self.scratchA]})
            ops.append({"kind": "Z", "q": [self.scratchA], "b": outcome_bit})
            ops.append({"kind": "X", "q": [self.scratchA]})
        for mono in sorted(terms):
            if not terms[mono] or len(mono) == 0:
                continue
            if len(mono) == 1:
                ops.append({"kind": "Z", "q": [mono[0]], "b": outcome_bit})
            elif len(mono) == 2:
                ops.append(
                    {"kind": "CZ", "q": [mono[0], mono[1]], "b": outcome_bit}
                )
            else:
                return [], False
        return ops, True

    def _free_node(self, nid: int):
        if nid not in self.active:
            return
        q = self.active[nid]
        if self.cfg.emit_hmr:
            deps = set(self.deps[nid])
            prot = set(deps) | {nid}
            for d in sorted(deps):
                if d not in self.active:
                    self.ensure(d, set(), prot)
            try:
                fixups, ok = self._phase_fixup_ops(nid, q, self.next_hmr)
            except Exception:
                ok = False
                fixups = []
            if ok:
                b = self.next_hmr
                self.next_hmr += 1
                self._add_op("HMR", [q], b=b, node=nid)
                for fx in fixups:
                    self._add_op(fx["kind"], fx["q"], b=fx.get("b"), node=nid)
                del self.active[nid]
                self.free.append(q)
                self.free.sort()
                return
        self._uncompute_node(nid)

    def _uncompute_node(self, nid: int):
        if nid not in self.active:
            return
        node = self.ir.nodes[nid]
        q = self.active[nid]
        deps = set(self.deps[nid])
        prot = set(deps) | {nid}
        for d in sorted(deps):
            if d not in self.active:
                self.ensure(d, set(), prot)
                if d not in self.active:
                    raise RuntimeError(
                        f"cannot rematerialize dep {d} to uncompute node {nid}"
                    )
        eA = self._peel_form(node.A, self.scratchA)
        eB = self._peel_form(node.B, self.scratchB)
        self._add_op("CCX", [self.scratchA, self.scratchB, q], node=nid)
        self.extra_ccx += 1
        self._unemit(eB)
        self._unemit(eA)
        del self.active[nid]
        self.free.append(q)
        self.free.sort()

    def _active_has_consumer(self, nid: int) -> bool:
        for u in self.users.get(nid, []):
            if u in self.active:
                return True
        return False

    def _evict_one(self, current_pos: int, protected: set[int]):
        if not self.cfg.allow_remat:
            raise RuntimeError("workspace exhausted and remat disabled")
        cands = []
        for nid in list(self.active):
            if nid in protected:
                continue
            # We can uncompute a node even if it has active consumers: those
            # consumers already hold their own value.  Its deps must be active
            # to uncompute it; if none qualifies we try to rematerialize deps
            # below.
            if any(d not in self.active for d in self.deps[nid]):
                continue
            node = self.ir.nodes[nid]
            cost = (
                bin(node.A.addr_mask).count("1")
                + bin(node.A.node_mask).count("1")
                + bin(node.B.addr_mask).count("1")
                + bin(node.B.node_mask).count("1")
                + 1
            )
            future = (
                self.last_use.get(nid, current_pos) > current_pos
                or self._active_has_consumer(nid)
            )
            cands.append((future, nid, cost))
        if not cands:
            # Try making an unprotected node's deps active first (recursive
            # rematerialization) and evict that node.
            for nid in sorted(self.active):
                if nid in protected:
                    continue
                prot = set(protected) | {nid} | set(self.deps[nid])
                try:
                    for d in sorted(self.deps[nid]):
                        if d not in self.active:
                            self.ensure(d, set(), prot)
                except Exception:
                    continue
                if all(d in self.active for d in self.deps[nid]):
                    future = (
                        self.last_use.get(nid, current_pos) > current_pos
                        or self._active_has_consumer(nid)
                    )
                    if future:
                        self.remat_set.add(nid)
                    self._free_node(nid)
                    return
            raise RuntimeError(
                "no evictable node (workspace cap too small or dependency cycle)"
            )
        # Prefer dead nodes (no remat), then Belady farthest-last-use, then
        # cheapest recomputation cost.
        cands.sort(
            key=lambda t: (
                1 if t[0] else 0,
                -(self.last_use.get(t[1], -1) if t[0] else 0),
                t[2],
                t[1],
            )
        )
        future, nid, _cost = cands[0]
        if future:
            self.remat_set.add(nid)
        self._free_node(nid)

    def ensure(
        self, nid: int, stack: set[int] | None = None, protect: set[int] | None = None
    ):
        stack = set() if stack is None else set(stack)
        if nid in self.active:
            return self.active[nid]
        if nid in stack:
            raise RuntimeError("cycle while pebbling")
        deps = set(self.deps[nid])
        stack.add(nid)
        prot = set(protect or ()) | stack | {nid} | deps
        for d in sorted(deps):
            if d not in self.active:
                self.ensure(d, stack, prot)
            if d not in self.active:
                raise RuntimeError(f"dependency {d} of node {nid} not active")
        if not self.free:
            self._evict_one(self.pos.get(nid, 0), prot)
        if not self.free:
            raise RuntimeError("no free workspace qubit after eviction")
        q = self.free.pop(0)
        node = self.ir.nodes[nid]
        eA = self._peel_form(node.A, self.scratchA)
        eB = self._peel_form(node.B, self.scratchB)
        self._add_op("CCX", [self.scratchA, self.scratchB, q], node=nid)
        self._unemit(eB)
        self._unemit(eA)
        self.active[nid] = q
        self.qubit_map[nid] = q
        if nid in self.remat_set:
            self.extra_ccx += 1
        if nid not in self._output_emitted:
            self._output_emitted.add(nid)
            self._emit_output_contribution(nid, q)
        self._peak_now()
        return q

    def compile(self) -> ScheduleResult:
        # constant and selection contributions to outputs
        for bit in range(min(self.ir.n_output_bits, len(self.words))):
            form = self.ir.outputs[bit] if bit < len(self.ir.outputs) else AffineForm()
            wq = self.words[bit]
            if form.const:
                self._add_op("X", [wq])
            am = form.addr_mask
            i = 0
            while am:
                if am & 1:
                    self._add_op("CX", [self.sel[i], wq])
                am >>= 1
                i += 1

        for step_pos, nid in enumerate(self.order):
            if nid not in self.active:
                self.ensure(nid)
            ready = [
                x
                for x in list(self.active)
                if self.last_use.get(x, 10**18) <= step_pos
            ]
            ready.sort(key=lambda x: (-self.pos.get(x, 0), -x))
            # Keep dead node values cached while there is headroom: freeing
            # deps eagerly forces them to be recomputed later for the HMR
            # phase fixup of their consumers.
            if len(self.active) >= max(1, len(self.pool)):
                for x in ready:
                    if x in self.active:
                        self._free_node(x)
            self._peak_now()

        # Final cleanup: repeatedly uncompute the highest-position active
        # node.  Uncomputing may rematerialize deps, so loop until empty.
        guard = 0
        while self.active:
            x = max(self.active, key=lambda nid: (self.pos.get(nid, 0), nid))
            self._free_node(x)
            guard += 1
            if guard > 200000:
                raise RuntimeError("pebble cleanup failed to converge")

        peak = max(self.pressure) if self.pressure else 0
        if peak > self.cfg.max_live:
            raise RuntimeError(f"peak live {peak} exceeds cap {self.cfg.max_live}")
        return ScheduleResult(
            ops=self.ops,
            remat_set=set(self.remat_set),
            peak_live=peak,
            extra_ccx=self.extra_ccx,
            qubit_map=dict(self.qubit_map),
            pressure_trace=self.pressure,
            mode="fresh",
            notes=[f"fresh pebbling compile order={self.cfg.strategy}"],
        )


def pebble(ir: XAGIR, cfg: PebbleConfig | None = None) -> ScheduleResult:
    cfg = cfg or PebbleConfig()
    sel, words, ws = _layout_for(ir, cfg)
    if cfg.preserve_ops:
        preserved = _preserved_result(ir, cfg, sel, words, ws)
        if preserved is not None:
            return preserved
    comp = _FreshCompiler(ir, cfg, sel, words, ws)
    return comp.compile()


def apply_schedule(ir: XAGIR, result: ScheduleResult, cfg: PebbleConfig | None = None) -> XAGIR:
    """Return a copy of ``ir`` with the scheduled ops and assignment attached."""
    out = XAGIR.from_dict(ir.to_dict())
    if not out.register_layout or not out.register_layout.get("selection"):
        cfg = cfg or PebbleConfig()
        sel, words, _ws = _layout_for(ir, cfg)
        layout = {"selection": list(sel)}
        per_word = max(1, len(words) // 5) if len(words) >= 5 else len(words)
        j = 0
        idx = 0
        while idx < len(words):
            chunk = list(words[idx : idx + (7 if len(words) >= 35 else per_word)])
            layout[f"word_{j}"] = chunk
            idx += len(chunk)
            j += 1
        out.register_layout = layout
    out.ops = [{**o, "step": i} for i, o in enumerate(result.ops)]
    for nid, q in result.qubit_map.items():
        if nid < len(out.nodes):
            out.nodes[nid].target_qubit = q
            out.nodes[nid].hmr_delete_index = None
    return out


__all__ = [
    "PebbleConfig",
    "ScheduleResult",
    "pebble",
    "apply_schedule",
]
