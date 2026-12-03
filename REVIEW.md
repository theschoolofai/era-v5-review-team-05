# Team 5 review

Evidence for doing this review: the Group 5 note on 3 Dec 2026, 3:02 PM IST, asked Team 5 to review this repository for correctness, tests, speed, and a dtype audit. The same channel set the deadline at 4:34 PM IST: Friday 4 Dec 2026, 6:00 PM IST.

## Correctness

`v5/optim/groups.py` said every 2-D matrix is Muon, and it counted `W_Iw` in the Muon indexer group. The code puts `.router.gate.weight`, `.gk_proj.weight`, `.b_proj.weight`, and `memory_gate_proj.weight` in `adamw_gates`, and `W_Iw` in `adamw_indexer`. The header now says that. The second `W_Iw` check, which the earlier return made unreachable, is removed.

`v5/optim/muon_shard.py`, `muon_overlap.py`, and `muon_zero.py` imported `v5.dist` while loading. That package is not in this folder, so those modules could not be imported. The import now runs only on the multi-rank path. `assign_owners` and a world of 1 do not need it.

`tests/gates/test_lr.py` line 1 reads `$V5_ROOT`. It was exported to this repository. The placeholder was not edited. The gate printed `max_diff_vs_lab` 0.0 and `LR_GATE_PASS`.

## Tests

`tests/gates/test_review_edges.py`, 9 passed. It covers an empty module, a length-one schedule, the last step, a second process, the group partition, an idle zero slice, `LRPeaks` refusing a scaled optimizer, and the dtype cast.

## Speed

`zeropower_batched`, stack `[4, 128, 128]`, 5 Newton-Schulz steps, 20 repeats, CPU, fp32:

- whole call: 0.0183 s
- the five matmul steps: 0.0174 s
- share: 0.951

The matrix multiplies dominate. The norm and the dtype cast are the rest.

## Dtype

`ns_dtype="auto"` on CPU returns bf16. `ns_dtype="fp32"` stays fp32. On seed 1234, shape `[2, 8, 8]`, the max absolute difference is 0.03896045684814453. The cast changes the result. `ns_fast.py` accumulates the Frobenius norm in fp32 and then casts back. The gloo bf16-to-fp32 gather in `muon_shard.py` does not run here, because `v5.dist` is not in this folder.
