"""Phase-aware CCX/HMR gadget analysis and safe rewrites.

Removing a redundant CCX alone can leave measurement-kickback phase errors if
the circuit family is checked with non-zero word inputs.  This module only
removes CCX gates whose AND product is identically zero over **all** selection
and word inputs (sound full-family test via :mod:`xaglab.synth.symbolic`), and
keeps the HMR cleanup and conditional phase fixups intact (since a never-firing
CCX leaves the target state unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from xaglab.synth.symbolic import identify_zero_nodes
from xaglab.xag import XAGIR


@dataclass
class GadgetResult:
    ir: XAGIR
    removed_nodes: list[int] = field(default_factory=list)
    removed_ops: int = 0
    n_before: int = 0
    n_after: int = 0

    @property
    def ccx_saved(self) -> int:
        return self.n_before - self.n_after


def find_zero_gadgets(ir: XAGIR) -> list[int]:
    """Node ids whose CCX is provably a no-op for all (selection, word) inputs."""
    return identify_zero_nodes(ir)


def remove_ccx_nodes(ir: XAGIR, node_ids) -> GadgetResult:
    """Remove CCX ops for given node ids without disturbing HMR/fixup ops."""
    drop = set(int(x) for x in node_ids)
    ops = [o for o in ir.ops if not (o.get("kind") == "CCX" and o.get("node") in drop)]
    removed = len(ir.ops) - len(ops)
    new_ir = XAGIR.from_dict(ir.to_dict())
    new_ir.ops = ops
    return GadgetResult(
        ir=new_ir,
        removed_nodes=sorted(drop),
        removed_ops=removed,
        n_before=len(ir.nodes),
        n_after=len(ir.nodes),
    )


def phase_aware_simplify(ir: XAGIR) -> GadgetResult:
    """Apply only sound full-family zero-CCX removals."""
    zeros = find_zero_gadgets(ir)
    if not zeros:
        return GadgetResult(
            ir=XAGIR.from_dict(ir.to_dict()),
            n_before=len(ir.nodes),
            n_after=len(ir.nodes),
        )
    return remove_ccx_nodes(ir, zeros)
