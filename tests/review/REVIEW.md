# Team 5 review: optimizer and schedule (Deepjyoti Saha)

Tests for four areas of `v5/optim` and `v5/sched`. This adds to #1 (Shivanshu), which already fixes the `groups.py` header and the `v5.dist` import and adds 9 edge tests; nothing here repeats those fixes.

**Run** (repository root, CPU only, about 10 s):

```
python -m pytest tests/review -q
python tests/review/ns_precision.py            # the A4 table (about 10 s; --fp16 adds fp16, slow on CPU)
```

**Result** (3 Dec 2026, torch 2.13.0+cpu, Python 3.12, Windows CPU):

```
42 passed in 8.82s
```

The shipped gate still passes (`LR_GATE_PASS`, max difference 0.0). Before the two `lr.py` fixes in this PR, the tests for A3-1 and A3-2 failed on main.

## Findings

| # | Area | Finding | Fix |
|---|---|---|---|
| A3-1 | `lr.py` | `LRPeaks.from_optimizer` refuses an optimizer that `apply()` scaled, but the guard is a flag on the optimizer **object**. The old bug's pattern (fresh optimizer, load the checkpoint, then capture) is not refused: after a restore at step 90 of 100 it records 0.50 x the true peak in every group, silently. The documented order (capture from the pristine optimizer, then `load_state_dict(sd, config_peaks=...)`) is correct; only the guard was weaker than it reads. | **Fixed in this PR:** `from_optimizer` also refuses an optimizer that has any state (it stepped or loaded a checkpoint); a pristine one has none. |
| A3-2 | `lr.py` | `apply()` writes `lr` group by group and raises `KeyError` at the first group without a peak, so the groups before it are already changed. | **Fixed in this PR:** every group name is checked first, then written. |
| A2-1 | `optim.py` | The idle guard is exact-zero only. A slice whose gradient is all 1e-8 is "active" and Newton-Schulz normalises it to a full-size step: in 5 steps it moved 0.167 of its norm, busy experts 0.157 and 0.170; with 1e-12 it moved 0.0006 (below NS's eps). Right for routed experts (no tokens = exactly zero), not stated in the code; a near-zero gradient from elsewhere (for example a softmax router row) is not guarded. | **In this PR:** a comment in `optim.py` above `slice_active`. |
| A1 (credit #1) | `groups.py` | On main the header and `classify()` disagree (the D11 gates, `W_Iw`, kegram G/Phi/s) and one `W_Iw` rule is unreachable. Fixed in #1. The A1 tests check the code, not the text, and pass on main. | #1 |
| note | `lr.py` | `round(warmup_frac * total)` is 0 for runs under 50 steps at `warmup_frac` 0.01: such runs have no warmup. By design of the formula; worth knowing for short tests. | none |

## What each test checks

**A1 Group coverage** (`test_groups.py`, 10 tests). A stand-in model (`standin.py`) has one parameter name per rule in `classify()`, with V5's names and shapes.

- every name lands in its expected group and all 8 groups are reached
- `check_partition` passes, and catches one parameter removed or added twice
- group settings: experts batched, indexer x10, mHC eps 1e-8, decay on and off per group
- `build_optimizers` carries each group's lr, decay, eps and `in_out` (experts) into the right optimizer
- a frozen parameter is refused; a tied parameter is counted once
- 4-D, 3-D non-expert and 4-D expert-named shapes raise "unclassified"
- rule order: `W_Iw` is `adamw_indexer`, `coeffs.*` wins over 2-D, the router gate is `adamw_gates`, a 2-D `W_gate` is plain `muon`

**A2 Idle-expert guard** (`test_idle_guard.py`, 9 tests). Muon on one expert stack [4, 16, 32], lr 0.02, weight decay 0.1.

- an idle expert (zero gradient after it had momentum) keeps its weight and momentum bit for bit; no decay
- busy experts are bit-identical whether the fourth expert is idle or active
- idle for steps 2 to 4, active at 5: bit-identical to a run in which those steps never happened for it
- edge: 1e-8 gets a full-size step (A2-1); 1e-12 fades
- one step on [E, d, h] equals E separate 2-D steps, bit for bit, in both impls (the docstring's gate, not in this repo)
- a whole 2-D matrix with zero gradient is untouched
- the default impl ("graph", which runs its split path eagerly on CPU) equals "eager" bit for bit

**A3 LRPeaks restore** (`test_lr_restore.py`, 9 tests; two of them failed on main before this PR's fixes). Real `build_optimizers` on the stand-in model (8 groups), WSD over 100 steps.

- save at step 60, rebuild the model and optimizers from a different seed, restore, continue: lr equal in all 8 groups at every step 61..100, final weights bit-identical to the uninterrupted run
- capture from a restored optimizer is refused (A3-1; before the fix it recorded 0.50 x the peak); capture from an optimizer that stepped is refused; a fresh one is allowed
- a changed config peak is refused naming the group; different groups or version refused
- `apply`: negative scale and unknown groups refused; a refused `apply` leaves every lr unchanged (A3-2)
- capture from an already-scaled optimizer is refused
- `lr_scale` edges: first and last step, no warmup, no decay, short runs, out-of-range steps, `growth_events`

**A4 Newton-Schulz precision** (`test_ns_precision.py`, 14 tests; `ns_precision.py`, the table).

- the stock path and `ns_fast` agree in fp32 (relative difference under 1e-4)
- bf16 stays under 16% relative difference and above 0.99 cosine to fp32 (measured: up to 8.1% and 0.9967)
- dtype audit: `ns_dtype="auto"` returns bf16 on CPU, `"fp32"` returns fp32
- a zero input gives an exact zero update in every dtype (the idle guard relies on it)

## A4 table (real shapes; relative difference and cosine to the fp32 stock update)

"lowrank" = a few strong directions plus noise, like a real gradient; "gaussian" = pure noise. Full output: `ns_precision_results.txt`.

| shape [b, m, n] | gradient | stock bf16 (default) | ns_fast bf16 | ns_fast fp16 (--fp16 run) |
|---|---|---|---|---|
| [1, 512, 512] | gaussian | 2.25%, 0.99975 | 1.84%, 0.99985 | 0.33% |
| [1, 512, 512] | lowrank | 7.59%, 0.99712 | 4.93%, 0.99879 | 0.63% |
| [1, 512, 2048] | lowrank | 7.54%, 0.99716 | 4.91%, 0.99879 | 0.63% |
| [4, 512, 1408] (experts) | lowrank | 8.09%, 0.99674 | 4.96%, 0.99877 | 0.64% |
| [1, 1024, 4096] | gaussian | 2.09%, 0.99978 | 1.67%, 0.99988 | 0.28% |
| [1, 1024, 4096] | lowrank | 7.53%, 0.99718 | 5.13%, 0.99868 | 0.65% |

- bf16 changes the update by 2 to 8%, about 3x more for low-rank gradients than for noise; the direction stays within cosine 0.9967.
- `ns_fast` in bf16 is about 1.5x closer to fp32 than the stock bf16 path; fp16 is about 10x closer than bf16, but on CPU its matmuls are very slow (about 100 s at 1024 x 4096; GPU speed not measured here).
- The singular values of the update are the same in every dtype (for example 0.38 to 1.01 at 1024 x 4096 low-rank): five quintic steps do not make them all 1, in fp32 either.

Numbers only: which dtype to use is a recipe choice, outside this review.

## Code changes in this PR

- `v5/sched/lr.py` `LRPeaks.from_optimizer`: also refuses an optimizer that has state (A3-1).
- `v5/sched/lr.py` `LRPeaks.apply`: checks every group before writing any lr (A3-2).
- `v5/optim/optim.py`: one comment above `slice_active` (A2-1); no behaviour change.
