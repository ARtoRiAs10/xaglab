"""Unit tests for the XAG IR (xaglab.xag)."""

import pytest

from xaglab.xag import AffineForm, XAGNode, XAGIR


def test_affine_form():
    f = AffineForm(const=1, addr_mask=0b101, node_mask=0b10)
    assert f.const == 1
    assert f.addr_mask == 0b101
    assert f.node_mask == 0b10
    assert not f.is_constant()
    c = f.clone()
    assert c == f
    d = f.to_dict()
    assert AffineForm.from_dict(d) == f


def test_empty_ir():
    ir = XAGIR(m_sel=3)
    assert ir.m_sel == 3
    assert ir.nodes == []
    assert ir.outputs == []
    assert ir.validate() == []


def test_add_node_and_output():
    ir = XAGIR(m_sel=3)
    # node0 = a0 & a1
    n0 = ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010),
                     kind="workspace", target_qubit=20)
    assert n0 == 0
    # node1 = node0 & a2
    n1 = ir.add_node(AffineForm(node_mask=0b01), AffineForm(addr_mask=0b100),
                     kind="workspace", target_qubit=21)
    assert n1 == 1
    ir.set_output(0, AffineForm(node_mask=0b10))  # output0 = node1
    ir.set_output(1, AffineForm(const=1))          # output1 = 1
    assert ir.n_output_bits == 35
    errors = ir.validate(Wmax=82, width=128)
    assert errors == []


def test_node_dependency_ordering():
    ir = XAGIR(m_sel=3)
    ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010))
    # node1 references node 5 (not earlier) -> error
    ir.add_node(AffineForm(addr_mask=0b001), AffineForm(node_mask=0b101))  # bit 0 and bit 2
    errs = ir.validate()
    assert any("node 1" in e and "node 2" in e for e in errs)


def test_output_references_nonexistent_node():
    ir = XAGIR(m_sel=3)
    ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010))
    ir.set_output(0, AffineForm(node_mask=0b100))  # references node 2 which doesn't exist
    errs = ir.validate()
    assert any("output 0" in e for e in errs)


def test_live_set_profile():
    ir = XAGIR(m_sel=3)
    n0 = ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010), kind="workspace")
    n1 = ir.add_node(AffineForm(node_mask=0b01), AffineForm(addr_mask=0b100), kind="workspace")
    # node0 used by node1; node1 used by output0
    ir.set_output(0, AffineForm(node_mask=0b10))
    prof = ir.live_set_profile()
    assert len(prof) == 2
    assert n0 in prof[0]   # node0 live after its creation
    # during step 1 node0 is still needed (used by node1) and node1 is live:
    assert prof[0] == {0}
    assert prof[1] == {0, 1}
    assert ir.max_live() == 2


def test_live_window_exceeds_Wmax():
    ir = XAGIR(m_sel=3)
    # 5 workspace nodes none used until outputs -> live window 5
    for _ in range(5):
        ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010), kind="workspace")
    ir.set_output(0, AffineForm(node_mask=0b11111))
    errs = ir.validate(Wmax=3, width=128)
    assert any("live window" in e for e in errs)


def test_evaluate_address():
    ir = XAGIR(m_sel=2)
    # node0 = a0 & a1 ; output0 = node0
    ir.add_node(AffineForm(addr_mask=0b01), AffineForm(addr_mask=0b10), kind="workspace")
    ir.set_output(0, AffineForm(node_mask=0b01))
    for addr in range(4):
        res = ir.evaluate_address(addr)
        expected = ((addr >> 0) & 1) & ((addr >> 1) & 1)
        assert res["out"][("out", 0)] == expected, addr


def test_evaluate_all_packed():
    ir = XAGIR(m_sel=2)
    ir.add_node(AffineForm(addr_mask=0b01), AffineForm(addr_mask=0b10), kind="workspace")
    ir.set_output(0, AffineForm(node_mask=0b01))
    tables = ir.evaluate_all()
    # tables[0] = node0 table; tables[2] = output0 (num_nodes=1, nout=1 -> output at index 1)
    node_tab = tables[0]
    out_tab = tables[1]
    for a in range(4):
        exp = ((a >> 0) & 1) & ((a >> 1) & 1)
        assert ((node_tab[a >> 6] >> (a & 63)) & 1) == exp
        assert ((out_tab[a >> 6] >> (a & 63)) & 1) == exp


def test_serialization_hash():
    ir = XAGIR(m_sel=4, name="test")
    ir.add_node(AffineForm(addr_mask=0b0011), AffineForm(addr_mask=0b0100), kind="workspace")
    ir.set_output(0, AffineForm(node_mask=0b01))
    s = ir.to_json()
    ir2 = XAGIR.from_json(s)
    assert ir2.stable_hash() == ir.stable_hash()
    assert ir2.m_sel == 4
    assert ir2.nodes[0].A.addr_mask == 0b0011


def test_validation_errors_reasons():
    ir = XAGIR(m_sel=2)
    ir.add_node(AffineForm(addr_mask=0b001), AffineForm(addr_mask=0b010), kind="workspace")
    errs = ir.validate(Wmax=0, width=1)
    # live window max = 1 > Wmax=0 ; width (target_qubit=-1 -> no qubits) fine
    assert len(errs) == 1
    assert any('live window' in e for e in errs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
