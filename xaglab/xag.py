"""Multi-output XAG IR (XOR-AND-graph).

An XAG is a sequence of ordered AND nodes:

    node k = A_k & B_k

where A_k and B_k are *affine forms* over:
  * the address (selection) bits a_0..a_{m-1},
  * the constant 1,
  * outputs of earlier AND nodes.

An affine form is (const_bit, addr_mask, node_mask) where addr_mask is an
m-bit int selecting address bits and node_mask is an int selecting earlier
node outputs; the value is const XOR (parity of selected addr bits) XOR
(parity of selected node outputs).

Per node we track:
  * kind: "workspace" (stored in a workspace qubit, can be deleted via HMR)
        or "streamed" (used immediately, not stored)
  * target_qubit: physical qubit index
  * creation_index: step at which the node was created
  * hmr_delete_index: step at which HMR frees its qubit (None if never)
  * fanout_mask: bit over output bits (35) that this node feeds

Each output bit = affine form over address bits + node outputs.

The IR supports packed evaluation over all addresses, fanout/dependency
queries, a live-set profile per step, validation, and JSON + binary
serialization with a stable hash.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Sequence
import hashlib
import json
import struct

import numpy as np

# Number of word-qubit outputs (J=5 words * brot=7 bits).
N_OUTPUT_BITS = 35


# ---------------------------------------------------------------------------
# Affine form: (const, addr_mask, node_mask)
# ---------------------------------------------------------------------------


@dataclass(eq=True)
class AffineForm:
    const: int = 0          # 0 or 1
    addr_mask: int = 0      # bit i => address bit i
    node_mask: int = 0      # bit k => output of AND node k

    def __post_init__(self):
        self.const = int(self.const) & 1

    def is_constant(self) -> bool:
        return self.addr_mask == 0 and self.node_mask == 0

    def clone(self) -> "AffineForm":
        return AffineForm(self.const, self.addr_mask, self.node_mask)

    def to_dict(self) -> dict:
        return {"const": self.const,
                "addr_mask": self.addr_mask,
                "node_mask": self.node_mask}

    @staticmethod
    def from_dict(d: dict) -> "AffineForm":
        return AffineForm(int(d.get("const", 0)),
                          int(d.get("addr_mask", 0)),
                          int(d.get("node_mask", 0)))

    def xor(self, other: "AffineForm") -> "AffineForm":
        return AffineForm(self.const ^ other.const,
                          self.addr_mask ^ other.addr_mask,
                          self.node_mask ^ other.node_mask)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


@dataclass(eq=True)
class XAGNode:
    node_id: int
    A: AffineForm
    B: AffineForm
    kind: str = "workspace"          # "workspace" or "streamed"
    target_qubit: int = -1
    creation_index: int = 0
    hmr_delete_index: int | None = None
    fanout_mask: int = 0             # bit over output bits

    def clone(self) -> "XAGNode":
        return XAGNode(self.node_id, self.A.clone(), self.B.clone(),
                       self.kind, self.target_qubit, self.creation_index,
                       self.hmr_delete_index, self.fanout_mask)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "A": self.A.to_dict(),
            "B": self.B.to_dict(),
            "kind": self.kind,
            "target_qubit": self.target_qubit,
            "creation_index": self.creation_index,
            "hmr_delete_index": self.hmr_delete_index,
            "fanout_mask": self.fanout_mask,
        }

    @staticmethod
    def from_dict(d: dict) -> "XAGNode":
        return XAGNode(int(d["node_id"]),
                       AffineForm.from_dict(d["A"]),
                       AffineForm.from_dict(d["B"]),
                       str(d.get("kind", "workspace")),
                       int(d.get("target_qubit", -1)),
                       int(d.get("creation_index", 0)),
                       (None if d.get("hmr_delete_index") is None
                        else int(d["hmr_delete_index"])),
                       int(d.get("fanout_mask", 0)))


# ---------------------------------------------------------------------------
# XAG IR
# ---------------------------------------------------------------------------


@dataclass
class XAGIR:
    """Multi-output XAG intermediate representation."""

    m_sel: int                       # number of address (selection) bits
    n_output_bits: int = N_OUTPUT_BITS
    nodes: list[XAGNode] = field(default_factory=list)
    outputs: list[AffineForm] = field(default_factory=list)  # one per output bit
    # metadata
    name: str = ""
    version: str = "1.0"
    # raw gate sequence (for bit-exact extract/emit round-trip)
    ops: list = field(default_factory=list)
    register_layout: dict = field(default_factory=dict)  # name -> [qubit ids]
    # derived / cached
    _node_tables: list[np.ndarray] | None = None  # packed node output tables

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def add_node(self, A: AffineForm, B: AffineForm, kind: str = "workspace",
                 target_qubit: int = -1, fanout_mask: int = 0) -> int:
        nid = len(self.nodes)
        node = XAGNode(node_id=nid, A=A, B=B, kind=kind,
                       target_qubit=target_qubit,
                       creation_index=nid,
                       hmr_delete_index=None,
                       fanout_mask=fanout_mask)
        self.nodes.append(node)
        self._invalidate_cache()
        return nid

    def _record_op(self, op: dict) -> None:
        self.ops.append(op)

    def set_output(self, out_bit: int, form: AffineForm) -> None:
        while len(self.outputs) <= out_bit:
            self.outputs.append(AffineForm())
        self.outputs[out_bit] = form
        self._invalidate_cache()

    def set_hmr_delete(self, node_id: int, delete_index: int | None) -> None:
        self.nodes[node_id].hmr_delete_index = delete_index

    def set_fanout(self, node_id: int, mask: int) -> None:
        self.nodes[node_id].fanout_mask = mask

    def _invalidate_cache(self) -> None:
        self._node_tables = None

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "m_sel": self.m_sel,
            "n_output_bits": self.n_output_bits,
            "nodes": [n.to_dict() for n in self.nodes],
            "outputs": [o.to_dict() for o in self.outputs],
            "ops": self.ops,
            "register_layout": self.register_layout,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "XAGIR":
        ir = cls(m_sel=int(d["m_sel"]),
                 n_output_bits=int(d.get("n_output_bits", N_OUTPUT_BITS)),
                 name=str(d.get("name", "")),
                 version=str(d.get("version", "1.0")))
        ir.nodes = [XAGNode.from_dict(nd) for nd in d.get("nodes", [])]
        ir.outputs = [AffineForm.from_dict(o) for o in d.get("outputs", [])]
        ir.ops = d.get("ops", [])
        ir.register_layout = d.get("register_layout", {})
        return ir

    def to_json(self, path: str | None = None) -> str:
        s = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        if path is not None:
            with open(path, "w") as f:
                f.write(s)
        return s

    @classmethod
    def from_json(cls, s: str | None = None, path: str | None = None) -> "XAGIR":
        if path is not None:
            with open(path) as f:
                s = f.read()
        return cls.from_dict(json.loads(s))

    def stable_hash(self) -> str:
        """SHA-256 over the canonical JSON serialization."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Packed evaluation over all addresses
    # ------------------------------------------------------------------
    def _addr_bit_tables(self) -> list[np.ndarray]:
        """Packed truth table of each address bit over all 2**m addresses."""
        naddrs = 1 << self.m_sel
        nwords = (naddrs + 63) // 64
        tables = []
        for i in range(self.m_sel):
            words = np.zeros(nwords, dtype=np.uint64)
            bit = np.uint64(1) << i  # not used directly; compute by address
            for a in range(naddrs):
                if (a >> i) & 1:
                    w = a >> 6
                    b = a & 63
                    words[w] = np.uint64(words[w] | (np.uint64(1) << b))
            tables.append(words)
        return tables

    def evaluate_all(self) -> list[np.ndarray]:
        """Packed truth tables of every node output and every output bit.

        Returns list of packed tables (np.ndarray uint64) of length
        num_nodes + n_output_bits. Entry k = table of node k output;
        entry num_nodes + o = table of output bit o.
        """
        m = self.m_sel
        naddrs = 1 << m
        nwords = (naddrs + 63) // 64
        zero = np.zeros(nwords, dtype=np.uint64)
        all_one = np.full(nwords, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

        addr_tables = self._addr_bit_tables()

        def eval_affine(form: AffineForm, node_tables: list[np.ndarray]) -> np.ndarray:
            # result = const_table XOR xor(addr tables selected) XOR xor(node tables selected)
            if form.const:
                acc = all_one.copy()
            else:
                acc = zero.copy()
            am = form.addr_mask
            i = 0
            while am:
                if am & 1:
                    acc = acc ^ addr_tables[i]
                am >>= 1
                i += 1
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1:
                    acc = acc ^ node_tables[k]
                nm >>= 1
                k += 1
            return acc

        node_tables: list[np.ndarray] = []
        for node in self.nodes:
            tA = eval_affine(node.A, node_tables)
            tB = eval_affine(node.B, node_tables)
            # AND bitwise
            node_tables.append(tA & tB)

        out_tables: list[np.ndarray] = []
        for o in range(self.n_output_bits):
            if o < len(self.outputs):
                out_tables.append(eval_affine(self.outputs[o], node_tables))
            else:
                out_tables.append(zero.copy())

        self._node_tables = node_tables
        return node_tables + out_tables

    def evaluate_address(self, addr: int) -> dict[int, int]:
        """Evaluate every node and output at a single address. Returns
        dict {node_id: bit} plus output entries keyed by ('out', o)."""
        # node values computed in order
        node_val: dict[int, int] = {}

        def eval_affine(form: AffineForm) -> int:
            v = form.const
            am = form.addr_mask
            i = 0
            while am:
                if am & 1:
                    v ^= (addr >> i) & 1
                am >>= 1
                i += 1
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1:
                    v ^= node_val[k]
                nm >>= 1
                k += 1
            return v

        for node in self.nodes:
            node_val[node.node_id] = eval_affine(node.A) & eval_affine(node.B)
        out_val = {("out", o): eval_affine(self.outputs[o])
                   for o in range(min(self.n_output_bits, len(self.outputs)))}
        return {"node": node_val, "out": out_val}

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def fanout_of(self, node_id: int) -> int:
        return self.nodes[node_id].fanout_mask

    def depends_on(self, node_id: int) -> tuple[set[int], set[int]]:
        """Return (address bit deps, node deps) of node's A and B combined."""
        node = self.nodes[node_id]
        addrs: set[int] = set()
        nodes: set[int] = set()
        for form in (node.A, node.B):
            m = form.addr_mask
            i = 0
            while m:
                if m & 1:
                    addrs.add(i)
                m >>= 1
                i += 1
            m = form.node_mask
            k = 0
            while m:
                if m & 1:
                    nodes.add(k)
                m >>= 1
                k += 1
        return addrs, nodes

    def live_set_profile(self) -> list[set[int]]:
        """Live-set of workspace nodes after each creation step.

        A workspace node is live from its creation until its last use (in a
        later node's A/B or in an output). hmr_delete_index, when set, marks
        the step at which its qubit is freed (must be >= last use).
        Returns a list (indexed by creation step) of sets of live node ids
        just after that step's creation.
        """
        n = len(self.nodes)
        # free_step[j]: the step just after which node j's qubit is released.
        # A node is at least live during its own creation step.
        last_use = {i: i for i in range(n)}
        for i, node in enumerate(self.nodes):
            for form in (node.A, node.B):
                mm = form.node_mask
                k = 0
                while mm:
                    if mm & 1:
                        if k < i:
                            last_use[k] = max(last_use[k], i)
                    mm >>= 1
                    k += 1
        for o, form in enumerate(self.outputs):
            mm = form.node_mask
            k = 0
            while mm:
                if mm & 1:
                    last_use[k] = max(last_use[k], n)  # used after all nodes
                mm >>= 1
                k += 1

        profile: list[set[int]] = []
        live: set[int] = set()
        for i, node in enumerate(self.nodes):
            if node.kind == "workspace":
                live.add(i)
            # A node occupies its workspace qubit from its creation step
            # through its last use (inclusive).  It is released just after.
            dead = [j for j in list(live) if last_use[j] < i]
            for j in dead:
                live.discard(j)
            profile.append(set(live))
        return profile

    def max_live(self) -> int:
        prof = self.live_set_profile()
        return max((len(s) for s in prof), default=0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate(self, Wmax: int | None = None,
                 width: int | None = None) -> list[str]:
        """Validate the IR. Returns list of human-readable error messages
        (empty if valid)."""
        errors: list[str] = []
        m = self.m_sel
        # nodes reference only earlier nodes / address bits
        for node in self.nodes:
            for label, form in (("A", node.A), ("B", node.B)):
                nm = form.node_mask
                k = 0
                while nm:
                    if nm & 1:
                        if k >= node.node_id:
                            errors.append(
                                f"node {node.node_id}: {label} references node {k} "
                                f"which is not earlier")
                    nm >>= 1
                    k += 1
                # address bits beyond m
                am = form.addr_mask
                if am >> m:
                    errors.append(
                        f"node {node.node_id}: {label} references address bit "
                        f">= m_sel={m}")
        # outputs reference only existing nodes
        for o, form in enumerate(self.outputs):
            nm = form.node_mask
            k = 0
            while nm:
                if nm & 1:
                    if k >= len(self.nodes):
                        errors.append(
                            f"output {o}: references node {k} which does not exist")
                nm >>= 1
                k += 1
            if form.addr_mask >> m:
                errors.append(f"output {o}: references address bit >= m_sel={m}")
        # live window
        if Wmax is not None:
            prof = self.live_set_profile()
            mx = max((len(s) for s in prof), default=0)
            if mx > Wmax:
                errors.append(f"live window {mx} exceeds Wmax={Wmax}")
        # width
        if width is not None:
            maxq = -1
            for node in self.nodes:
                if node.target_qubit >= 0:
                    maxq = max(maxq, node.target_qubit)
            if maxq + 1 > width:
                errors.append(f"width {maxq+1} exceeds cap {width}")
        return errors

    def is_valid(self, **kw) -> bool:
        return len(self.validate(**kw)) == 0
