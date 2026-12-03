# ERA V5 code review: Team 5

This repository holds the part of the V5 training code that matches your lab work. It is one of 12 repositories. The rest of the stack comes at the 5 December briefing.

## How to send a review
1. Fork this repository.
2. Change files only in this repository.
3. Open a pull request against main. Start the title with Team 5.
4. In the description: what you found, the test or measurement that shows it, and the fix.

Do not copy private data, keys or personal details into a pull request.

---

# team05-architecture: what to review

This folder holds the part of the V5 training code that matches your lab work. Nothing else of the stack is here on purpose.

## Files

- `v5/optim/optim.py` (322 lines)
- `v5/optim/groups.py` (94 lines)
- `v5/optim/muon_zero.py` (342 lines)
- `v5/optim/muon_shard.py` (95 lines)
- `v5/optim/muon_overlap.py` (98 lines)
- `v5/optim/ns_fast.py` (646 lines)
- `v5/sched/lr.py` (100 lines)

Tests that need only these files: 1:
- `tests/gates/test_lr.py`

Helper files that are not part of your review: they are in this folder only so that the test(s) above can run: `tests/ref/lab_optim.py`, `v5/__init__.py`, `v5/optim/__init__.py`, `v5/sched/__init__.py`.

Run on our side, inside this folder, CPU only (counts only): 1 test file(s): 1 passed, 0 failed, 0 skipped, 0 timed out.
- `tests/gates/test_lr.py`: pass (LR_GATE_PASS)

## What we ask you to review: Muon hybrid, the idle guard (#875/#919), group coverage (every parameter in exactly one group), Newton-Schulz precision, WSD restore.

## The four review items, in this order

1. Correctness: read each file against its own docstring and its tests; say where the code does something the text does not say.
2. Tests: run them; add the edge case that is missing (empty input, length one, the largest id, a second process).
3. Speed: one profile at your own scale; say what dominates.
4. Dtype audit: which tensors are fp32, bf16, fp64; where a cast changes a result.

## What we do NOT ask or tell: learning-rate values, ablation outcomes, why the recipe.

## How to run the tests

Paths that begin with a dollar sign inside the files (`$V5_LAB`, `$V5_BENCH`, `$V5_ROOT`, `$V5_PORTAL`, `$V5_SUPERTOK`, `$V5_EXPERIMENTS`, `$V5_NOTES`, `$HOME`) are PLACEHOLDERS for places on our own machines. Export the variable to your own location, or edit the line; code that reads an environment variable first (for example `V5_TOKENIZER`, `V5_CORPUS_V1`) needs no edit.
Put this folder on the Python path and run a test from inside it:

    cd team05-architecture
    PYTHONPATH=. python -m pytest -q tests/gates/<test file>   # or: PYTHONPATH=. python tests/gates/<test file>

Most tests need torch (CPU is enough). GPU scripts under `tests/gpu/` need a CUDA GPU and triton 3.8. A test that imports a module outside this folder cannot run here; those are not included.
If a file ran on our side but not on yours because of a placeholder path, tell us which line; do not guess a value.

MANIFEST.json lists every file with its sha256, its line count, and whether the text was rewritten (machine names and home paths are replaced by placeholders before release).
