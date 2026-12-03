# Team 5 review: optimizer and schedule (Deepjyoti Saha)

Status: **in progress**. Final version by Fri 4 Dec 2026, 18:00 IST.

This review adds to PR #1 (Shivanshu); it does not replace it. It covers four areas, mostly with CPU tests. Each finding gives the command and its output.

| Area | File | Question | Will share |
|---|---|---|---|
| A1 Group coverage | `v5/optim/groups.py` | Does every parameter land in exactly one expected group, and does the module text match `classify()`? | `tests/review/test_groups.py` |
| A2 Idle-expert guard | `v5/optim/optim.py` | Is an expert with no tokens left untouched, are busy experts unchanged, and where is the guard's edge? | `tests/review/test_idle_guard.py` |
| A3 LRPeaks restore | `v5/sched/lr.py` | Does a resumed run get exactly the same learning rates, and are unsafe restores refused? | `tests/review/test_lr_restore.py` |
| A4 NS precision | `v5/optim/optim.py`, `v5/optim/ns_fast.py` | How much does bf16 Newton-Schulz change the update at real layer shapes? | `tests/review/test_ns_precision.py`, `tests/review/ns_precision.py` (table) |

## Findings so far (to be confirmed by the tests)

- **A1:** the module header and `classify()` disagree for the D11 gate matrices, `W_Iw` and kegram G/Phi/s, and one name rule can never match.
- **A2:** the guard acts only on an exactly zero gradient slice. A slice with a gradient of 1e-8 still gets a full-size step. This is right for routed experts with no tokens, but it is not written down.

## How to run (when the tests are in)

```
V5_ROOT=. python -m pytest tests/review -q
python tests/review/ns_precision.py
```

CPU only. No GPU needed.
