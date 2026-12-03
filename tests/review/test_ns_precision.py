"""A4. Newton-Schulz precision (v5/optim/optim.py zeropower_batched, v5/optim/ns_fast.py). Pins what the table in ns_precision.py measures, at small shapes so it runs in seconds.

Measured at real shapes (3 Dec, CPU, torch 2.13; run tests/review/ns_precision.py): bf16 changes the update by 2 to 8% (relative, Frobenius) with cosine >= 0.996 to fp32;
the larger figure is for low-rank gradients, the realistic kind. The bounds below leave about 2x room above what was measured.
"""
import pytest
import torch

from v5.optim import ns_fast
from v5.optim.optim import zeropower_batched

import ns_precision as nsp

SHAPES = [(1, 256, 256), (1, 256, 1024), (2, 256, 704)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["gaussian", "lowrank"])
def test_fp32_paths_agree(shape, kind):
    """The stock path and ns_fast compute the same maths: in fp32 they agree to rounding."""
    G = nsp.gradient(kind, shape)
    d, cos, _, _ = nsp.compare(ns_fast.zeropower_batched(G, dtype="fp32"), zeropower_batched(G, ns_dtype="fp32"))
    assert d < 1e-4 and cos > 1 - 1e-6


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["gaussian", "lowrank"])
def test_bf16_stays_within_the_measured_bound(shape, kind):
    G = nsp.gradient(kind, shape)
    ref = zeropower_batched(G, ns_dtype="fp32")
    for U in (zeropower_batched(G, ns_dtype="auto"), ns_fast.zeropower_batched(G, dtype="bf16")):
        d, cos, _, _ = nsp.compare(U, ref)
        assert d < 0.16 and cos > 0.99, (d, cos)


def test_dtype_audit_auto_is_bf16_on_cpu_and_fp32_is_fp32():
    """optim.py docstring: ns_dtype 'auto' = bf16 where native, CPU = bf16; 'fp32' forces float32. The returned update carries that dtype."""
    G = torch.randn(1, 64, 128)
    assert zeropower_batched(G, ns_dtype="auto").dtype == torch.bfloat16
    assert zeropower_batched(G, ns_dtype="fp32").dtype == torch.float32
    assert ns_fast.zeropower_batched(G, dtype="fp16").dtype == torch.float16


def test_a_zero_input_gives_an_exact_zero_update_in_every_dtype():
    """The idle guard relies on this (optim.py: 'A zero NS input gives an exact zero NS output')."""
    Z = torch.zeros(2, 32, 64)
    for U in (zeropower_batched(Z, ns_dtype="auto"), zeropower_batched(Z, ns_dtype="fp32"),
              ns_fast.zeropower_batched(Z, dtype="bf16"), ns_fast.zeropower_batched(Z, dtype="fp32")):
        assert torch.count_nonzero(U) == 0
