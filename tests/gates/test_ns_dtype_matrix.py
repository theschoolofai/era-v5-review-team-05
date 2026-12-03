"""CPU dtype audit: input, compute and parameter storage are separate policies."""
import pytest
import torch
from v5.optim import ns_fast as ns

DTYPES = [torch.float16, torch.bfloat16, torch.float32]


@pytest.mark.parametrize('input_dtype', DTYPES)
@pytest.mark.parametrize('compute_dtype', DTYPES)
@pytest.mark.parametrize('fuse', [False, True])
def test_dtype_matrix(input_dtype, compute_dtype, fuse):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(91)
    g = torch.randn(2, 5, 7, generator=gen).to(input_dtype)
    g[1].zero_()
    before = g.clone()
    ref = ns.zeropower_batched(g, dtype=compute_dtype, fuse=fuse)
    assert ref.dtype == compute_dtype
    assert torch.isfinite(ref).all()
    assert torch.count_nonzero(ref[1]) == 0
    listed = ns.zeropower_list(list(g.unbind()), dtype=compute_dtype, fuse=fuse)
    grouped = ns.zeropower_groups([list(g.unbind())], dtype=compute_dtype, fuse=fuse)[0]
    torch.testing.assert_close(torch.stack(listed), ref, rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(grouped), ref, rtol=0, atol=0)
    torch.testing.assert_close(ns.zeropower(g[0], dtype=compute_dtype, fuse=fuse), ns.zeropower_batched(g[:1], dtype=compute_dtype, fuse=fuse)[0], rtol=0, atol=0)
    empty = ns.zeropower_batched(g[:0], dtype=compute_dtype)
    assert empty.dtype == compute_dtype and empty.shape == g[:0].shape
    for param_dtype in DTYPES:
        ps = [torch.ones_like(x, dtype=param_dtype) for x in g]
        expected = [p.clone().add_(u.to(param_dtype), alpha=-.02) for p,u in zip(ps,ref)]
        count = ns.muon_update_groups([(list(g.unbind()), ps)], -.02, dtype=compute_dtype, fuse=fuse)
        assert count == 2
        for actual, wanted in zip(ps,expected):
            assert actual.dtype == param_dtype
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert torch.equal(g, before)


@pytest.mark.parametrize('alias,expected', [
    ('fp16',torch.float16),('float16',torch.float16),('half',torch.float16),
    ('bf16',torch.bfloat16),('bfloat16',torch.bfloat16),
    ('fp32',torch.float32),('float32',torch.float32),('float',torch.float32),
    ('torch.float16',torch.float16),('torch.bfloat16',torch.bfloat16),
])
def test_compute_dtype_aliases(alias, expected):
    assert ns.zeropower(torch.ones(3,5),dtype=alias).dtype == expected


def test_fp64_input_is_not_supported_by_fp32_norm():
    # Record existing behavior; fp64 reference arithmetic is not fp64 API support.
    with pytest.raises(RuntimeError):
        ns.zeropower(torch.ones(3,5,dtype=torch.float64),dtype='fp32')


def test_fp64_compute_object_with_fp32_input():
    # torch.dtype objects are accepted even beyond the documented string choices.
    out=ns.zeropower(torch.ones(3,5),dtype=torch.float64)
    assert out.dtype == torch.float64 and torch.isfinite(out).all()


@pytest.mark.parametrize('compute_dtype', DTYPES)
def test_normalize_large_fp32_before_compute_cast(compute_dtype):
    # A finite fp32 gradient exceeding fp16 range must normalize before conversion.
    g=torch.full((1,3,5),100000.,dtype=torch.float32)
    out=ns.zeropower_batched(g,dtype=compute_dtype)
    assert torch.isfinite(out).all() and torch.count_nonzero(out)>0
