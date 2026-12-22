"""Mutation tests for the independent replay verifier.

Each mutation is applied to the public slot-0 circuit and the replay must
reject it with a clear reason.  Target = kickmix forward simulation of the
unmodified circuit (the trusted reference behaviour).
"""

import os
import tempfile

import pytest

from xaglab.emit import emit_kmb
from xaglab.extract import lift_kmb
from xaglab.verify.replay import (
    replay_circuit,
    target_table_from_kickmix,
)

SLOT0 = "/tmp/qcc_newout/cur_extract/dfthcsos/angle_k_0.kmb"

# Skip tests if public circuit files are not available
pytestmark = pytest.mark.skipif(
    not os.path.exists(SLOT0),
    reason="public circuit files not available"
)


def _emit_tmp(ir) -> str:
    fd, path = tempfile.mkstemp(suffix=".kmb")
    os.close(fd)
    emit_kmb(ir, path)
    return path


def _base_target():
    return target_table_from_kickmix(SLOT0, seed=1, num_valid=1219)


def test_replay_passes_on_unmodified():
    target = _base_target()
    res = replay_circuit(SLOT0, target=target, num_valid=1219, shots_per_address=1, seed=1)
    assert res.passed, res.reason


def _mutated_ir(mutate_fn):
    ir = lift_kmb(SLOT0)
    mutate_fn(ir)
    return ir


def test_mutation_dirty_workspace():
    # Append an X on a workspace qubit at the very end -> workspace not |0>.
    target = _base_target()

    def mutate(ir):
        # find a workspace qubit (not in public registers)
        public = set(q for qs in ir.register_layout.values() for q in qs)
        wq = None
        for op in ir.ops:
            for q in op.get("q", []):
                if q not in public:
                    wq = q
                    break
            if wq is not None:
                break
        assert wq is not None
        ir.ops.append({"kind": "X", "q": [wq], "b": None, "step": len(ir.ops)})

    ir = _mutated_ir(mutate)
    path = _emit_tmp(ir)
    try:
        res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert not res.passed
        assert "workspace" in (res.reason or ""), res.reason
    finally:
        os.unlink(path)


def test_mutation_output_bit_flip():
    # Append an X on a word-qubit at the very end -> output bit flipped.
    target = _base_target()

    def mutate(ir):
        q = ir.register_layout["word_0"][0]
        ir.ops.append({"kind": "X", "q": [q], "b": None, "step": len(ir.ops)})

    ir = _mutated_ir(mutate)
    path = _emit_tmp(ir)
    try:
        res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert not res.passed, res.reason
        assert res.first_bad_address is not None
    finally:
        os.unlink(path)


def test_mutation_flipped_control():
    # Change a CCX control qubit -> output changes on some addresses.
    target = _base_target()

    def mutate(ir):
        for op in ir.ops:
            if op["kind"] == "CCX":
                # flip the first control to a different valid selection bit (q2)
                op["q"][0] = 2
                break

    ir = _mutated_ir(mutate)
    path = _emit_tmp(ir)
    try:
        res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert not res.passed, res.reason
    finally:
        os.unlink(path)


def test_mutation_wrong_fanout():
    # Re-target a fanout CX (one that writes into a word register) to a
    # different word qubit -> output mismatch.
    target = _base_target()

    def mutate(ir):
        public = set(q for qs in ir.register_layout.values() for q in qs)
        word0 = ir.register_layout["word_0"]
        word1 = ir.register_layout["word_1"]
        for op in ir.ops:
            if op["kind"] == "CX" and op["q"][0] not in public and op["q"][1] in word0:
                # retarget this AND-fanout CX from word_0 to word_1
                op["q"][1] = word1[0]
                break

    ir = _mutated_ir(mutate)
    path = _emit_tmp(ir)
    try:
        res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert not res.passed, res.reason
    finally:
        os.unlink(path)


def test_mutation_missing_fixup():
    # Remove a conditioned Z fixup -> residual phase on some branch.
    target = _base_target()

    def mutate(ir):
        for i, op in enumerate(ir.ops):
            if op["kind"] == "Z" and op.get("b") is not None:
                del ir.ops[i]
                break

    ir = _mutated_ir(mutate)
    path = _emit_tmp(ir)
    try:
        res = replay_circuit(path, target=target, num_valid=1219, shots_per_address=1, seed=1)
        assert not res.passed, res.reason
    finally:
        os.unlink(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
