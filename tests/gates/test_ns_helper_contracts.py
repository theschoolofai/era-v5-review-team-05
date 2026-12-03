"""Regression checks for exported NS helper dtype, container and batching contracts."""
import pytest
import torch
from v5.optim import ns_fast


def setup_module():
    torch.set_num_threads(1)


@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
@pytest.mark.parametrize("fuse", [False, True])
def test_ns_chunks_preserve_input_and_batch_order(shape, fuse):
    torch.manual_seed(37)
    g = torch.randn(5, *shape).transpose(1, 2)  # non-contiguous input
    old = g.clone()
    expected = ns_fast.zeropower_batched(g, dtype="fp32", fuse=fuse)
    result = ns_fast.zeropower_batched(g, dtype="fp32", fuse=fuse, chunk=2)
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-6)
    assert torch.equal(g, old)
    assert result.data_ptr() != g.data_ptr()


def test_ns_list_respects_small_matrix_dtype():
    gs = [torch.ones(4, 6), torch.ones(4, 6)]
    result = ns_fast.zeropower_list(gs, dtype="bf16", dtype_small="fp32")
    assert all(u.dtype == torch.float32 for u in result)


def test_ns_grouping_preserves_list_return_contract():
    gs = [torch.ones(4, 6), torch.ones(4, 6)]
    result = ns_fast.zeropower_groups([gs], dtype="fp32", group_small=True)
    assert isinstance(result[0], list)
    assert len(result[0]) == len(gs)


@pytest.mark.parametrize("update", [False, True])
def test_ns_padding_preserves_per_group_dtype_policy(update):
    torch.manual_seed(37)
    gs = [torch.randn(1, 64, 96), torch.randn(1, 80, 96)]
    if not update:
        expected = ns_fast.zeropower_groups(gs, group_small=False, dtype="bf16", dtype_small="fp32")
        actual = ns_fast.zeropower_groups(gs, group_small=True, dtype="bf16", dtype_small="fp32")
        assert [u.dtype for u in actual] == [u.dtype for u in expected]
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a, e, rtol=0, atol=0)
    else:
        params = [[torch.zeros_like(g[0])] for g in gs]
        refs = [[p.clone() for p in group] for group in params]
        ns_fast.muon_update_groups([(list(g.unbind(0)), ps) for g, ps in zip(gs, params)],
            -.02, group_small=True, dtype="bf16", dtype_small="fp32")
        ns_fast.muon_update_groups([(list(g.unbind(0)), ps) for g, ps in zip(gs, refs)],
            -.02, group_small=False, dtype="bf16", dtype_small="fp32")
        for actual, expected in zip(params, refs):
            torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)


@pytest.mark.parametrize("group_small", [False, True])
def test_ns_mixed_group_order_and_containers(group_small):
    torch.manual_seed(37)
    groups = [torch.randn(2, 4, 6), list(torch.randn(1, 5, 7).unbind(0)), torch.randn(3, 6, 4)]
    expected = [ns_fast.zeropower_batched(g if torch.is_tensor(g) else torch.stack(g), dtype="fp32")
                for g in groups]
    actual = ns_fast.zeropower_groups(groups, dtype="fp32", group_small=group_small, chunk=2)
    for inp, out, ref in zip(groups, actual, expected):
        assert torch.is_tensor(out) == torch.is_tensor(inp)
        value = out if torch.is_tensor(out) else torch.stack(out)
        torch.testing.assert_close(value, ref, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("shape", [(4, 7), (7, 4)])
@pytest.mark.parametrize("fuse", [False, True])
def test_ns_fast_against_double_precision_polynomial(shape, fuse):
    torch.manual_seed(37)
    g = torch.randn(3, *shape)
    g[1].zero_()
    # Independent high-precision expression; production uses fp32/bf16.
    ref = g.double()
    if shape[0] > shape[1]:
        ref = ref.transpose(1, 2)
    ref = ref / (torch.linalg.vector_norm(ref, dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        gram = ref @ ref.transpose(1, 2)
        ref = 3.4445 * ref + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ ref
    if shape[0] > shape[1]:
        ref = ref.transpose(1, 2)
    out = ns_fast.zeropower_batched(g, dtype="fp32", fuse=fuse, chunk=2)
    torch.testing.assert_close(out.double(), ref, rtol=2e-5, atol=3e-6)
    assert torch.equal(out[1], torch.zeros_like(out[1]))


def test_empty_list_and_empty_stack_contract():
    assert ns_fast.zeropower_list([]) == []
    assert ns_fast.zeropower_groups([]) == []
    empty = torch.empty(0, 4, 7)
    result = ns_fast.zeropower_batched(empty, dtype="bf16")
    assert result.shape == empty.shape
    assert result.dtype == torch.bfloat16


@pytest.mark.parametrize("small_n,expected", [(2,torch.bfloat16),(8,torch.float32)])
def test_list_forwards_small_matrix_threshold(small_n,expected):
    result=ns_fast.zeropower_list([torch.ones(4,6)],dtype="bf16",dtype_small="fp32",small_n=small_n)
    assert result[0].dtype==expected


@pytest.mark.parametrize("input_dtype,compute_dtype,expected", [
    (torch.float32,None,torch.bfloat16),
    (torch.bfloat16,"fp32",torch.float32),
    (torch.float32,"fp16",torch.float16)])
def test_empty_stack_uses_same_compute_dtype_as_nonempty(input_dtype,compute_dtype,expected):
    empty=torch.empty(0,4,6,dtype=input_dtype)
    full=torch.ones(1,4,6,dtype=input_dtype)
    result=ns_fast.zeropower_batched(empty,dtype=compute_dtype)
    assert result.shape==empty.shape
    assert result.dtype==ns_fast.zeropower_batched(full,dtype=compute_dtype).dtype==expected
