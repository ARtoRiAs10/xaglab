"""
Pebbling register allocation for XAG DAGs.

Implements Sethi-Ullman numbering and pebbling order to minimize
peak register usage under the 82-workspace-qubit constraint.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass


@dataclass
class PebblingState:
    """State during pebbling schedule execution."""
    free_workspace: list[int]
    node_qubit: dict[int, int]      # node_id -> qubit where result lives
    live_until: dict[int, int]      # node_id -> last use step
    ops: list[dict]
    step: int = 0


def analyze_affine_form(form, m_sel: int, n_nodes: int) -> tuple[list[int], list[int]]:
    """Extract selection bit indices and node indices from AffineForm."""
    sel_bits = []
    node_bits = []
    if form.addr_mask:
        for i in range(m_sel):
            if (form.addr_mask >> i) & 1:
                sel_bits.append(i)
    if form.node_mask:
        for i in range(n_nodes):
            if (form.node_mask >> i) & 1:
                node_bits.append(i)
    return sel_bits, node_bits


def compute_users(nodes: list, m_sel: int, n_output_bits: int, 
                  outputs: list) -> dict[int, list[int]]:
    """Compute direct users for each node (nodes + outputs)."""
    n = len(nodes)
    users = {i: [] for i in range(n)}
    
    for node in nodes:
        _, A_nodes = analyze_affine_form(node.A, m_sel, n)
        _, B_nodes = analyze_affine_form(node.B, m_sel, n)
        for dep in A_nodes + B_nodes:
            users[dep].append(node.node_id)
    
    for form in outputs:
        _, out_nodes = analyze_affine_form(form, m_sel, n)
        for dep in out_nodes:
            users[dep].append("output")
    
    return users


def sethi_ullman_number(node, nodes: list, m_sel: int, memo: dict[int, int]) -> int:
    """Compute Sethi-Ullman register number for a node."""
    if node.node_id in memo:
        return memo[node.node_id]
    
    _, A_nodes = analyze_affine_form(node.A, m_sel, len(nodes))
    _, B_nodes = analyze_affine_form(node.B, m_sel, len(nodes))
    
    # Leaf node (no dependencies)
    if not A_nodes and not B_nodes:
        memo[node.node_id] = 1
        return 1
    
    # Recursively compute children numbers
    child_nums = []
    for dep_id in A_nodes + B_nodes:
        child_nums.append(sethi_ullman_number(nodes[dep_id], nodes, m_sel, memo))
    
    child_nums.sort(reverse=True)
    if len(child_nums) == 1:
        result = child_nums[0]
    else:
        result = max(child_nums[0], child_nums[1] + 1)
    
    memo[node.node_id] = result
    return result


def compute_su_numbers(nodes: list, m_sel: int) -> dict[int, int]:
    """Compute Sethi-Ullman numbers for all nodes."""
    memo = {}
    for node in nodes:
        sethi_ullman_number(node, nodes, m_sel, memo)
    return memo


def pebbling_order(nodes: list, m_sel: int, n_output_bits: int, outputs: list) -> list[int]:
    """
    Compute evaluation order using Sethi-Ullman heuristic.
    
    Strategy: Greedy topological order prioritizing high-SU nodes.
    At each step, pick the ready node with highest SU number.
    """
    n = len(nodes)
    su = compute_su_numbers(nodes, m_sel)
    
    # Build adjacency and indegree
    indegree = [0] * n
    adj = [[] for _ in range(n)]
    
    for node in nodes:
        _, A_nodes = analyze_affine_form(node.A, m_sel, n)
        _, B_nodes = analyze_affine_form(node.B, m_sel, n)
        for dep in A_nodes + B_nodes:
            adj[dep].append(node.node_id)
            indegree[node.node_id] += 1
    
    # Priority queue: (-SU, node_id) for max-heap on SU
    ready = []
    for i in range(n):
        if indegree[i] == 0:
            heapq.heappush(ready, (-su[i], i))
    
    order = []
    while ready:
        neg_su, u = heapq.heappop(ready)
        order.append(u)
        for v in adj[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                heapq.heappush(ready, (-su[v], v))
    
    if len(order) != n:
        raise ValueError("Cycle detected in XAG nodes!")
    
    return order


def compute_last_use(nodes: list, order: list[int], outputs: list, 
                     m_sel: int, n_output_bits: int) -> dict[int, int]:
    """Compute last use step for each node in the pebbling order."""
    n = len(nodes)
    users = compute_users(nodes, m_sel, n_output_bits, outputs)
    
    last_use = {i: -1 for i in range(n)}
    for step, node_id in enumerate(order):
        for dep in users[node_id]:
            if dep != "output":
                last_use[dep] = max(last_use[dep], step)
        if "output" in users[node_id]:
            last_use[node_id] = max(last_use[node_id], len(order))
    
    return last_use


def build_hmr_schedule(last_use: dict[int, int], order: list[int]) -> dict[int, list[int]]:
    """Build HMR schedule: at step S, HMR nodes whose last_use == S."""
    hmr_at_step = {}
    for nid, lu in last_use.items():
        if lu >= 0:
            if lu not in hmr_at_step:
                hmr_at_step[lu] = []
            hmr_at_step[lu].append(nid)
    return hmr_at_step


__all__ = [
    "analyze_affine_form",
    "compute_users",
    "sethi_ullman_number",
    "compute_su_numbers",
    "pebbling_order",
    "compute_last_use",
    "build_hmr_schedule",
    "PebblingState",
]
