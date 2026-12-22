"""Anatomy report for an extracted XAG IR.

Reports: workspace vs output ANDs, fanout histogram, live-dimension profile
d_t over valid rows, controls-per-node statistics, parameter/constraint ratio,
and per-node deficit proxy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from xaglab.extract import lift_circuit


def _count_addr_controls(form) -> int:
    return bin(form.addr_mask).count("1")


def analyze(ir, care_cols=None) -> dict:
    nodes = ir.nodes
    ccx = len(nodes)

    workspace_ands = sum(1 for n in nodes if n.hmr_delete_index is not None)
    output_ands = ccx - workspace_ands

    hist = {}
    for n in nodes:
        c = bin(n.fanout_mask).count("1")
        hist[c] = hist.get(c, 0) + 1
    fanout_mean = sum(bin(n.fanout_mask).count("1") for n in nodes) / max(1, len(nodes))

    prof = ir.live_set_profile()
    live_profile = [len(s) for s in prof]
    max_live = max(live_profile) if live_profile else 0

    ctrl_counts = [_count_addr_controls(n.A) + _count_addr_controls(n.B) for n in nodes]
    controls_per_node = {
        "min": min(ctrl_counts) if ctrl_counts else 0,
        "max": max(ctrl_counts) if ctrl_counts else 0,
        "mean": float(np.mean(ctrl_counts)) if ctrl_counts else 0.0,
    }

    n_cared = len(care_cols) if care_cols is not None else 0
    n_params = 0
    for n in nodes:
        n_params += bin(n.A.addr_mask).count("1") + bin(n.B.addr_mask).count("1") + 2
    for o in ir.outputs:
        n_params += bin(o.addr_mask).count("1") + 1
    ratio = (n_params / n_cared) if n_cared else float("inf")

    node_deficits = [
        {
            "node": n.node_id,
            "fanout_count": bin(n.fanout_mask).count("1"),
            "D_proxy": bin(n.fanout_mask).count("1"),
            "target_qubit": n.target_qubit,
        }
        for n in nodes
    ]

    return {
        "circuit": "",
        "m_sel": ir.m_sel,
        "num_nodes": len(nodes),
        "num_output_bits": ir.n_output_bits,
        "ccx": ccx,
        "workspace_ands": workspace_ands,
        "output_ands": output_ands,
        "fanout_histogram": hist,
        "fanout_mean": fanout_mean,
        "live_profile": live_profile,
        "max_live": max_live,
        "controls_per_node": controls_per_node,
        "parameter_constraint_ratio": ratio,
        "node_deficits": node_deficits,
        "stable_hash": ir.stable_hash(),
    }


def anatomy_report(path, care_cols=None, out=None):
    ir = lift_circuit(path)
    report = analyze(ir, care_cols)
    report["circuit"] = path
    s = json.dumps(report, indent=2)
    if out:
        Path(out).write_text(s)
    print(s)
    return report
