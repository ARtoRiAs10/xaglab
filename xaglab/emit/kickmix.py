"""Deterministic .kmb / .kmx emitter for XAG IR."""

from __future__ import annotations

from pathlib import Path

from xaglab.extract.lift import ir_to_kmx_text


def emit_kmx(ir, path) -> str:
    text = ir_to_kmx_text(ir)
    Path(path).write_text(text, encoding="utf-8")
    return text


def emit_kmb(ir, path) -> None:
    import os
    import tempfile

    import kickmix as km

    text = ir_to_kmx_text(ir)
    with tempfile.NamedTemporaryFile(suffix=".kmx", delete=False, mode="w") as tf:
        tmp = tf.name
    Path(tmp).write_text(text, encoding="utf-8")
    c = km.Circuit(Path(tmp).read_text(encoding="utf-8"))
    c.to_file(path, format="kmb")
    os.unlink(tmp)


def emit(ir, path) -> None:
    p = Path(path)
    if p.suffix.lower() == ".kmb":
        emit_kmb(ir, p)
    elif p.suffix.lower() == ".kmx":
        emit_kmx(ir, p)
    else:
        raise ValueError(f"unknown extension: {p.suffix}")
