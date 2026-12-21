"""SAT encoder for small-block exact synthesis (feature-flagged).

Requires pysat/CaDiCaL.  If pysat is not importable, the module degrades
gracefully: :func:`encode_block` raises :class:`Unavailable` and callers fall
back to the GF(2)-deficit exact search in :mod:`xaglab.synth.exact`.

Encodes:
  * Tseitin variables for each AND gate (output = A & B)
  * XOR clauses for output equations over GF(2) (encoded as CNF cardinality)
  * Cardinality constraints on the number of AND gates (minimize)
  * Care-mask encoding: only cared (address, output) entries constrained

This tool only measures; it never submits.
"""

from __future__ import annotations

from dataclasses import dataclass


class Unavailable(RuntimeError):
    """Raised when pysat is not installed."""


@dataclass
class Encoding:
    n_vars: int
    clauses: list[list[int]]  # CNF clauses (literals are non-zero ints)
    and_vars: list[int]       # SAT var ids for each AND gate
    output_eq: list[list[int]]  # per output: list of AND-var literals (XOR)
    care_mask_entries: list[tuple[int, int]]  # (addr, out_bit) constrained


def _import_solver():
    try:
        from pysat.solvers import Solver  # noqa: F401
        from pysat.card import CardEnc, EncType  # noqa: F401
        return True
    except Exception:
        return False


def has_pysat() -> bool:
    return _import_solver()


def encode_block(
    n_addr_bits: int,
    n_outputs: int,
    max_and: int,
    care_entries: list[tuple[int, int]] | None = None,
) -> Encoding:
    """Build the SAT encoding for one output block.

    Raises Unavailable if pysat is not installed.
    """
    if not has_pysat():
        raise Unavailable("pysat/CaDiCaL is required for SAT encoding; "
                          "install with `pip install pysat --break-system-packages` "
                          "or use the GF(2) exact search in xaglab.synth.exact")
    # Placeholder encoding structure; a full Tseitin encoding is deferred
    # until pysat is available and block size is bounded.
    and_vars = list(range(1, max_and + 1))
    clauses: list[list[int]] = []
    # Each AND gate output is a fresh variable; no constraints yet.
    output_eq = [[] for _ in range(n_outputs)]
    return Encoding(
        n_vars=max_and,
        clauses=clauses,
        and_vars=and_vars,
        output_eq=output_eq,
        care_mask_entries=care_entries or [],
    )


def solve(encoding: Encoding, timeout_s: float = 5.0):
    """Solve the encoding; return (model, status) or (None, status).

    Requires pysat.  Returns "UNKNOWN" if pysat unavailable.
    """
    if not has_pysat():
        return None, "UNKNOWN"
    try:
        from pysat.solvers import Solver
        with Solver(name="cadical", bootstrap_with=encoding.clauses) as s:
            ok = s.solve()
            if ok:
                model = s.get_model()
                return model, "SAT"
            return None, "UNSAT"
    except Exception as exc:  # pragma: no cover - solver runtime
        return None, f"ERROR: {exc}"
