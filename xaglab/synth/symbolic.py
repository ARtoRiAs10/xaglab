"""Symbolic XAG lifting with word-register inputs as free variables.

The default extractor initializes the 35 word-register qubits to |0>, which is
valid only for the first circuit of a family.  Chemistry ANGLE_k circuits are
XOR oracles ``|a>|z> -> |a>|z XOR f_k(a)>``; for k > 0 the word registers carry
non-zero values.  This module propagates affine forms over **both** selection
bits and word-input bits (plus node variables) so zero-product / relation
simplifications are sound for the full family.
"""

from __future__ import annotations

from dataclasses import dataclass

from xaglab.xag import XAGIR


@dataclass
class WordForm:
    const: int
    mask: int  # bit i = selection bit i; bit m+i = word-input bit i


def _get(forms, q):
    return forms.get(q, WordForm(0, 0))


def _xor(a: WordForm, b: WordForm) -> WordForm:
    return WordForm(a.const ^ b.const, a.mask ^ b.mask)


def _is_zero(f: WordForm) -> bool:
    return f.const == 0 and f.mask == 0


def _is_one(f: WordForm) -> bool:
    return f.const == 1 and f.mask == 0


def product_identically_zero(a: WordForm, b: WordForm) -> bool:
    """True iff the affine forms a and b are never simultaneously 1.

    Over GF(2), a (nonconstant affine) * b (nonconstant affine) is identically
    zero iff b = a XOR 1.  Constants 0/1 are handled separately.
    """
    if _is_zero(a) or _is_zero(b):
        return True
    if _is_one(a):
        return _is_zero(b)
    if _is_one(b):
        return _is_zero(a)
    return a.mask == b.mask and a.const != b.const


def identify_zero_nodes(ir: XAGIR):
    """Return node ids whose AND output is identically zero over (a, z).

    Node variables are treated symbolically; this is a sound (conservative)
    syntactic test, not a complete Boolean equivalence check.
    """
    m = ir.m_sel
    layout = ir.register_layout
    sel = layout.get("selection", [])
    words = []
    j = 0
    while f"word_{j}" in layout:
        words.extend(layout[f"word_{j}"])
        j += 1
    forms = {}
    for i, q in enumerate(sel):
        forms[q] = WordForm(0, 1 << i)
    for i, q in enumerate(words):
        forms[q] = WordForm(0, 1 << (m + i))

    zero_nodes = []
    nid = 0
    for op in ir.ops:
        kind = op["kind"]
        q = op.get("q", [])
        if kind == "CX":
            forms[q[1]] = _xor(_get(forms, q[1]), _get(forms, q[0]))
        elif kind == "X":
            f = _get(forms, q[0])
            forms[q[0]] = WordForm(f.const ^ 1, f.mask)
        elif kind == "CCX":
            c1, c2, t = q
            A, B = _get(forms, c1), _get(forms, c2)
            if product_identically_zero(A, B):
                zero_nodes.append(nid)
            forms[t] = WordForm(_get(forms, t).const, _get(forms, t).mask ^ (1 << (m + len(words) + nid)))
            nid += 1
        elif kind == "HMR":
            forms[q[0]] = WordForm(0, 0)
        # CZ/Z/other diagonal gates do not change computational-basis forms
    return zero_nodes
