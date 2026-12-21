"""Parser for kickmix .kmx text circuit files.

Grammar (one op per line)::

    APPEND_TO_REGISTER q<N> r<M>
    REGISTER r<M> "name"
    CX q<A> q<B>
    X q<A>
    CCX q<A> q<B> q<C>
    CZ q<A> q<B> [if b<K>]
    Z q<A> [if b<K>]
    HMR q<A> b<K>

Qubits are little-endian indexed by their global id. Registers map name ->
list of qubit ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

_Q = re.compile(r"q(\d+)")
_R = re.compile(r"r(\d+)")
_B = re.compile(r"b(\d+)")


@dataclass
class GateOp:
    kind: str  # 'CX','X','CCX','CZ','Z','HMR','REGISTER','APPEND'
    q: list[int] = field(default_factory=list)
    b: int | None = None
    reg: str | None = None
    reg_id: int | None = None
    raw: str = ""

    def __repr__(self) -> str:
        return self.raw


def _q_ids(text: str) -> list[int]:
    return [int(m.group(1)) for m in _Q.finditer(text)]


def parse_kmx_text(text: str):
    """Parse .kmx text into (ops, register_layout).

    register_layout: name -> list of qubit ids (in declaration order).
    """
    ops = []
    layout = {}

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("APPEND_TO_REGISTER"):
            qs = _q_ids(line)
            rid = int(_R.search(line).group(1))
            ops.append(GateOp("APPEND", q=qs, reg_id=rid, raw=line))
        elif line.startswith("REGISTER"):
            rid = int(_R.search(line).group(1))
            name = line.split('"')[1]
            layout[name] = []
            ops.append(GateOp("REGISTER", reg=name, reg_id=rid, raw=line))
        elif line.startswith("CX"):
            qs = _q_ids(line)
            ops.append(GateOp("CX", q=qs, raw=line))
        elif line.startswith("CCX"):
            qs = _q_ids(line)
            ops.append(GateOp("CCX", q=qs, raw=line))
        elif line.startswith("CZ"):
            qs = _q_ids(line)
            m = _B.search(line)
            b = int(m.group(1)) if m else None
            ops.append(GateOp("CZ", q=qs, b=b, raw=line))
        elif line.startswith("Z "):
            qs = _q_ids(line)
            m = _B.search(line)
            b = int(m.group(1)) if m else None
            ops.append(GateOp("Z", q=qs, b=b, raw=line))
        elif line.startswith("X "):
            qs = _q_ids(line)
            ops.append(GateOp("X", q=qs, raw=line))
        elif line.startswith("HMR"):
            qs = _q_ids(line)
            m = _B.search(line)
            b = int(m.group(1)) if m else None
            ops.append(GateOp("HMR", q=qs, b=b, raw=line))
        else:
            raise ValueError(f"unrecognized .kmx line: {raw!r}")

    # Resolve APPEND_TO_REGISTER qubit ids into register layout by reg_id.
    # Two passes: APPEND may precede REGISTER in the file, so first map reg_id->name.
    reg_id_to_name = {}
    for op in ops:
        if op.kind == "REGISTER":
            reg_id_to_name[op.reg_id] = op.reg
    resolved = {name: [] for name in layout}
    for op in ops:
        if op.kind == "APPEND":
            name = reg_id_to_name.get(op.reg_id)
            if name is None:
                raise ValueError(f"APPEND_TO_REGISTER without REGISTER: {op.raw}")
            resolved[name].extend(op.q)
    return ops, resolved


def gate_sequence_text(ops):
    """Serialize ops back to .kmx text (without APPEND/REGISTER preamble)."""
    return "\n".join(op.raw for op in ops if op.kind not in ("REGISTER", "APPEND")) + "\n"


def full_kmx_text(ops, layout):
    """Serialize ops including register preamble to a complete .kmx file."""
    lines = []
    rid = 0
    for name, qs in layout.items():
        lines.append(f'REGISTER r{rid} "{name}"')
        for q in qs:
            lines.append(f"APPEND_TO_REGISTER q{q} r{rid}")
        rid += 1
    for op in ops:
        if isinstance(op, str):
            lines.append(op)
            continue
        if op.kind in ("REGISTER", "APPEND"):
            continue
        lines.append(op.raw)
    return "\n".join(lines) + "\n"
