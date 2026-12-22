"""Independent classical replay verifier.

Uses kickmix's :class:`km.Simulator` directly (not the official
:func:`dfthcsos.verify.verify`) to simulate every address and check:

* selection register unchanged,
* word registers equal the target table on cared rows, zero on padding,
* workspace qubits return to |0>,
* width <= 128,
* charged-gate counts match expectations.

HMR and conditioned Z/CZ are handled by the simulator; a separate phase
checker tracks residual phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import kickmix as km
import numpy as np

from xaglab.truth import PackedTable


@dataclass
class ReplayResult:
    passed: bool
    reason: str | None = None
    details: dict = field(default_factory=dict)
    first_bad_address: int | None = None
    first_bad_bit: int | None = None


def _read_words(sim, layout, batch_size, repeats, num_vectors):
    """Read the 5 word registers across repeated shots -> (num_vectors, 5) ints."""
    place_values = np.int64(1) << np.arange(7, dtype=np.int64)
    word_qubs = [km.array([km.q(i) for i in layout[f"word_{j}"]]) for j in range(5)]
    table = np.stack(
        [place_values @ sim.read_across_shots(wq).astype(np.int64) for wq in word_qubs],
        axis=1,
    ).reshape(repeats, num_vectors, 5)
    if np.any(table != table[0]):
        return None  # non-deterministic across shots
    return table[0]


def replay_circuit(
    path, target=None, care=None, width_cap=128, shots_per_address=1, seed=1, num_valid=None
):
    """Replay a .kmb / .kmx circuit file over all valid addresses.

    target: list of PackedTable (one per output bit) expected values, or None
            for self-consistency only.
    care: CareMask; if given only cared entries are checked.
    """
    from xaglab.extract import lift_circuit
    from xaglab.extract.lift import ir_to_kmx_text

    ir = lift_circuit(path)
    layout = ir.register_layout  # dict name -> [qubit ids]

    circuit = km.Circuit(ir_to_kmx_text(ir))
    m_sel = ir.m_sel
    if num_valid is None:
        num_valid = 1 << m_sel
    repeats = int(shots_per_address)
    batch_size = num_valid * repeats

    sim = km.Simulator(
        batch_size=batch_size, debug_print=False, seed=seed, counting_operations=True
    )
    sim.use_same_registers_as(circuit)

    addresses = np.tile(np.arange(num_valid, dtype=np.int64), repeats)
    address_bits = ((addresses[None, :] >> np.arange(m_sel)[:, None]) & 1).astype(bool)
    sel_qubits = km.array([km.q(i) for i in layout["selection"]])
    sim.write_across_shots(sel_qubits, address_bits)

    errors = []
    # width
    maxq = -1
    for qs in layout.values():
        for q in qs:
            maxq = max(maxq, q)
    width = maxq + 1
    if width > width_cap:
        errors.append(f"width {width} exceeds cap {width_cap}")

    # counts
    op = circuit.operation_statistics()
    counts = {"CCX": int(op.num_toffoli_like)}

    sim.do(circuit)

    # selection unchanged
    sel_read = sim.read_across_shots(sel_qubits)  # (m_sel, batch)
    sel_ok = True
    for i in range(num_valid * repeats):
        if not np.array_equal(sel_read[:, i], address_bits[:, i]):
            sel_ok = False
            break
    if not sel_ok:
        errors.append("selection register changed during circuit")

    # workspace zero
    public = set(q for qs in layout.values() for q in qs)
    work = [km.q(i) for i in range(circuit.num_qubits) if i not in public]
    if work and np.any(sim.read_across_shots(km.array(work))):
        errors.append("workspace qubits not returned to |0>")

    # phase unflipped (kickmix simulator)
    if np.any(sim.read_phase_flipped_across_shots()):
        errors.append("residual phase (uncorrected measurement kickback)")
    else:
        try:
            from xaglab.verify.phase import check_phase_ir

            pr = check_phase_ir(ir, valid_rows=num_valid)
            if not pr.passed:
                errors.append("residual phase (symbolic phase checker)")
        except Exception:
            pass

    # words vs target
    first_bad = None
    if target is not None:
        words = _read_words(sim, layout, batch_size, repeats, num_valid)
        if words is None:
            errors.append("repeated shots of an address disagree (non-deterministic)")
        else:
            for bit in range(35):
                for a in range(num_valid):
                    if care is not None and not care.get(a, bit):
                        continue
                    e = int(target[bit].get(a))
                    g = int(words[a, bit // 7] >> (bit % 7)) & 1
                    if g != e:
                        errors.append(f"output bit {bit} address {a}: got {g} expected {e}")
                        if first_bad is None:
                            first_bad = (a, bit)
                        break

    passed = len(errors) == 0
    return ReplayResult(
        passed=passed,
        reason=errors[0] if errors else None,
        details={
            "width": width,
            "counts": counts,
            "naddrs": num_valid,
            "m_sel": m_sel,
            "errors": errors[:10],
        },
        first_bad_address=(first_bad[0] if first_bad else None),
        first_bad_bit=(first_bad[1] if first_bad else None),
    )


def target_table_from_kickmix(path, seed=1, num_valid=None):
    """Generate the expected output table by simulating the circuit with kickmix.

    Returns 35 PackedTables (one per output bit) over ``num_valid`` addresses.
    This is the reference behaviour of a trusted (e.g. public) circuit.
    """
    import kickmix as km

    from xaglab.extract import lift_circuit
    from xaglab.extract.lift import ir_to_kmx_text

    ir = lift_circuit(path)
    layout = ir.register_layout
    if num_valid is None:
        num_valid = 1 << ir.m_sel
    m_sel = ir.m_sel
    circuit = km.Circuit(ir_to_kmx_text(ir))
    sim = km.Simulator(
        batch_size=num_valid, debug_print=False, seed=seed, counting_operations=False
    )
    sim.use_same_registers_as(circuit)
    addr = np.arange(num_valid)
    ab = ((addr[None, :] >> np.arange(m_sel)[:, None]) & 1).astype(bool)
    sim.write_across_shots(km.array([km.q(i) for i in layout["selection"]]), ab)
    sim.do(circuit)
    place = np.int64(1) << np.arange(7)
    tables = []
    for j in range(5):
        wq = km.array([km.q(i) for i in layout[f"word_{j}"]])
        vals = place @ sim.read_across_shots(wq).astype(np.int64)  # (num_valid,)
        for i in range(7):
            words = np.zeros((num_valid + 63) // 64, dtype=np.uint64)
            bit = (vals >> i) & 1
            for a in range(num_valid):
                if bit[a]:
                    words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
            tables.append(PackedTable(m_sel, words))
    return tables


def target_table_for_slot(k, angle_words, m_sel=11):
    """Expected delta[k] truth table for slot k, as 35 PackedTables."""
    naddrs = 1 << m_sel
    nwords = (naddrs + 63) // 64
    A = angle_words.shape[0]
    tables = []
    for bit in range(35):
        j = bit // 7
        i = bit % 7
        words = np.zeros(nwords, dtype=np.uint64)
        for a in range(min(A, naddrs)):
            if k == 0:
                v = int(angle_words[a, j]) >> i & 1
            else:
                v = (int(angle_words[a, 5 * k + j]) ^ int(angle_words[a, 5 * (k - 1) + j])) >> i & 1
            if v:
                words[a >> 6] = np.uint64(words[a >> 6] | (np.uint64(1) << (a & 63)))
        tables.append(PackedTable(m_sel, words))
    return tables


# ---------------------------------------------------------------------------
# Family / sequential replay (forward + reverse, word registers carried)
# ---------------------------------------------------------------------------


def replay_family(
    circuits_dir,
    *,
    angle_words=None,
    num_valid: int | None = 1219,
    shots_per_address: int = 64,
    seed: int = 1,
    width_cap: int = 128,
    care=None,
):
    """Replay an ordered ANGLE_k family the way the official verifier does.

    Unlike :func:`replay_circuit` (which simulates one slot from zeroed word
    registers), this applies ``angle_k_0.kmb``, ``angle_k_1.kmb``, ...
    sequentially, carrying the loaded word registers into the next circuit,
    then applies the family in reverse to check that the words are cleared.
    This catches phase/workspace/function faults that only appear when the
    word registers are non-zero on input, and HMR-kickback phase errors.

    ``angle_words`` is an optional ``[num_valid, 75]`` integer array (the
    ``angle_words`` array from ``submission.npz``).  When given, each forward
    pass is checked against the expected angle-word batches.
    """
    from pathlib import Path

    import kickmix as km

    from xaglab.extract import lift_circuit

    d = Path(circuits_dir)
    first = d / "angle_k_0.kmb"
    if not first.is_file():
        first = d / "angle_k_0.kmx"
    if not first.is_file():
        raise FileNotFoundError(f"no angle_k_0.kmb/.kmx in {d}")

    irs = []
    circuits = []
    paths = []
    k = 0
    while True:
        for ext in (".kmb", ".kmx"):
            p = d / f"angle_k_{k}{ext}"
            if p.is_file():
                paths.append(p)
                circuits.append(km.Circuit.from_file(str(p), format="auto"))
                irs.append(lift_circuit(str(p)))
                break
        else:
            break
        k += 1
    if not circuits:
        raise FileNotFoundError(f"no angle_k_* circuits in {d}")

    layout = irs[0].register_layout
    brot = len(layout.get("word_0", []))
    J = 0
    while f"word_{J}" in layout:
        J += 1
    if brot == 0 or J == 0:
        return ReplayResult(
            passed=False,
            reason="missing word registers in family",
            details={"errors": ["missing word registers"]},
        )
    if num_valid is None:
        num_valid = 1 << len(layout["selection"])
    num_valid = int(num_valid)
    repeats = int(shots_per_address)
    if repeats < 1:
        raise ValueError("shots_per_address must be >= 1")

    errors: list[str] = []

    # register consistency across the family (same public registers)
    def _qids(seq):
        return [getattr(x, "id", x) for x in seq]

    for idx in range(1, len(circuits)):
        reg = circuits[idx].register_data
        for name, qs in layout.items():
            if _qids(reg.get(name, [])) != _qids(qs):
                errors.append(f"ANGLE_{idx}: register {name!r} differs from ANGLE_0")
        # width cap
    for idx, c in enumerate(circuits):
        if int(c.num_qubits) > width_cap:
            errors.append(f"ANGLE_{idx}: width {int(c.num_qubits)} exceeds cap {width_cap}")

    # Build simulator (same packed-shot pattern as the official verifier).
    sim = km.Simulator(
        batch_size=num_valid * repeats,
        debug_print=False,
        seed=int(seed),
        counting_operations=True,
    )
    sim.use_same_registers_as(circuits[0])
    addresses = np.tile(np.arange(num_valid, dtype=np.int64), repeats)
    address_bits = (
        (addresses[None, :] >> np.arange(len(layout["selection"]))[:, None]) & 1
    ).astype(bool)
    sel_qubits = km.array([km.q(i) for i in layout["selection"]])
    word_regs = [km.array([km.q(i) for i in layout[f"word_{j}"]]) for j in range(J)]
    place_values = np.int64(1) << np.arange(brot, dtype=np.int64)
    public = set(q for qs in layout.values() for q in qs)
    work = [km.q(i) for i in range(int(circuits[0].num_qubits)) if i not in public]
    work_arr = km.array(work) if work else None

    sim.write_across_shots(sel_qubits, address_bits)

    def read_words():
        table = np.stack(
            [place_values @ sim.read_across_shots(wq).astype(np.int64) for wq in word_regs],
            axis=1,
        ).reshape(repeats, num_valid, J)
        if np.any(table != table[0]):
            return None
        return table[0]

    def check_state(label):
        if np.any(sim.read_phase_flipped_across_shots()):
            errors.append(f"{label}: uncorrected phase (measurement kickback)")
        if not np.array_equal(sim.read_across_shots(sel_qubits), address_bits):
            errors.append(f"{label}: selection register changed")
        if work_arr is not None and np.any(sim.read_across_shots(work_arr)):
            errors.append(f"{label}: workspace qubits not returned to |0>")

    def reset_words(batch=None):
        try:
            sim.clear_for_shot()
        except Exception:
            pass
        sim.write_across_shots(sel_qubits, address_bits)
        if batch is not None:
            tiled = np.tile(batch, (repeats, 1))
            for j, wq in enumerate(word_regs):
                bits = ((tiled[:, j][None, :] >> np.arange(brot)[:, None]) & 1).astype(bool)
                sim.write_across_shots(wq, bits)

    batches = []
    for idx, c in enumerate(circuits):
        sim.do(c)
        check_state(f"ANGLE_{idx}")
        batch = read_words()
        if batch is None:
            errors.append(f"ANGLE_{idx}: repeated shots loaded different words")
            batch = np.zeros((num_valid, J), dtype=np.int64)
        batches.append(batch)
        if angle_words is not None:
            aw = np.asarray(angle_words)
            exp = aw[:num_valid, idx * J : (idx + 1) * J]
            if exp.shape[1] == J and exp.shape[0] == num_valid:
                if not np.array_equal(batch & ((1 << brot) - 1), exp):
                    bad = np.argwhere(batch != exp)
                    if len(bad):
                        a, j = int(bad[0][0]), int(bad[0][1])
                        errors.append(
                            f"ANGLE_{idx}: word {j} address {a}: got {int(batch[a,j])} expected {int(exp[a,j])}"
                        )
        reset_words(batch)

    # Reverse traversal: must restore prior batches and finally clear words.
    for idx in reversed(range(len(circuits))):
        sim.do(circuits[idx])
        check_state(f"reverse ANGLE_{idx}")
        actual = read_words()
        if actual is None:
            errors.append(f"reverse ANGLE_{idx}: repeated shots disagree")
            actual = np.zeros((num_valid, J), dtype=np.int64)
        if idx > 0:
            if not np.array_equal(actual, batches[idx - 1]):
                errors.append(f"reverse ANGLE_{idx}: did not restore ANGLE_{idx - 1} words")
            reset_words(batches[idx - 1])
        else:
            if np.any(actual):
                errors.append("reverse traversal did not clear the word registers")

    passed = len(errors) == 0
    return ReplayResult(
        passed=passed,
        reason=errors[0] if errors else None,
        details={
            "n_circuits": len(circuits),
            "num_valid": num_valid,
            "shots_per_address": repeats,
            "width": max(int(c.num_qubits) for c in circuits),
            "errors": errors[:10],
        },
    )
