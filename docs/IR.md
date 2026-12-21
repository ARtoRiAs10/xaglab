# XAG IR specification

## Overview

A multi-output XOR-AND-graph (XAG) intermediate representation. An XAG is an
ordered sequence of AND nodes; each output bit is an affine form over address
bits, the constant 1, and earlier AND-node outputs.

## Affine form

An affine form over GF(2) is a triple:

```
(const, addr_mask, node_mask)
```

- `const` ∈ {0,1}: constant term.
- `addr_mask`: m-bit int; bit i selects address bit a_i.
- `node_mask`: int; bit k selects the output of AND node k.

Value = const XOR (parity of selected address bits) XOR (parity of selected
node outputs).

## AND node

Node k = A_k & B_k, where A_k, B_k are affine forms that may only reference
address bits, the constant, and nodes with index < k.

Per-node fields:
- `node_id`, `A`, `B`
- `kind`: "workspace" (stored in a workspace qubit, freed by HMR) or
  "streamed"
- `target_qubit`: physical qubit id
- `creation_index`: step at creation
- `hmr_delete_index`: step at which HMR frees the qubit (None if never)
- `fanout_mask`: bit over the 35 output bits this node feeds

## Outputs

Each of the 35 word-bit outputs = an affine form over address bits, constant,
and node outputs.

## Serialization

- JSON: canonical (sorted keys, compact separators), via `ir.to_json()` /
  `XAGIR.from_json()`.
- Stable hash: SHA-256 of the canonical JSON (`ir.stable_hash()`).

## Validation

`ir.validate(Wmax, width)` returns a list of error strings (empty if valid):
- Nodes reference only earlier nodes / address bits < m_sel.
- Outputs reference only existing nodes.
- Live window (max simultaneous live workspace nodes) ≤ Wmax.
- Width (max target qubit + 1) ≤ width cap.

## Evaluation

`ir.evaluate_all()` returns packed uint64 truth tables of every node output
and every output bit over all 2^m addresses (little-endian bit packing).

## Live-set profile

`ir.live_set_profile()` returns, per creation step, the set of live workspace
nodes (live from creation through last use, released at hmr_delete_index or
last use). `ir.max_live()` is the maximum.
