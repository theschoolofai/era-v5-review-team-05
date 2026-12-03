"""Edge cases the shipped gate does not cover.

The instructor asked for the missing edge: empty input, length one, the largest step, and a second process.
This file also locks the group text against classify(), the idle-guard zero slice, and the CPU Newton-Schulz dtype.
"""
import multiprocessing as mp
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from v5.optim.groups import build_groups, check_partition, classify
from v5.optim.muon_shard import assign_owners, ns_cost
from v5.optim.optim import guarded_momentum_, slice_active, zeropower_batched
from v5.sched.lr import LRPeaks, lr_scale


def _child_lr(q):
    q.put(lr_scale(1, 1, 0.1, 0.2, 0.0))


class Edges(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.plain = nn.Parameter(torch.zeros(4, 3))
        self.gain = nn.Parameter(torch.ones(4))
        self.block = nn.Module()
        self.block.router = nn.Module()
        self.block.router.gate = nn.Linear(4, 2, bias=False)
        self.indexer = nn.Module()
        self.indexer.W_Iq = nn.Linear(4, 4, bias=False)
        self.indexer.W_Iw = nn.Linear(4, 4, bias=False)
        self.moe = nn.Module()
        self.moe.W_gate = nn.Parameter(torch.zeros(2, 3, 4))
        self.conv = nn.Conv1d(4, 4, 3, groups=4)


def test_empty_module_is_a_partition():
    groups = build_groups(nn.Module())
    check_partition(nn.Module(), groups)
    assert all(len(g.params) == 0 for g in groups.values())


def test_length_one_and_largest_step():
    assert lr_scale(1, 1, 0.1, 0.2, 0.0) == 1.0
    assert abs(lr_scale(1000, 1000, 0.01, 0.2, 0.05) - 0.05) < 1e-12
    for bad in (0, 1001):
        try:
            lr_scale(bad, 1000)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_second_process_matches():
    q = mp.Queue()
    proc = mp.Process(target=_child_lr, args=(q,))
    proc.start()
    proc.join(10)
    assert proc.exitcode == 0
    assert q.get() == lr_scale(1, 1, 0.1, 0.2, 0.0)


def test_group_text_matches_classify():
    model = Edges()
    groups = build_groups(model)
    check_partition(model, groups)
    found = {name: g.name for g in groups.values() for name, _ in g.params}
    assert found["plain"] == "muon"
    assert found["gain"] == "adamw_nodecay"
    assert found["block.router.gate.weight"] == "adamw_gates"
    assert found["indexer.W_Iq.weight"] == "muon_indexer"
    assert found["indexer.W_Iw.weight"] == "adamw_indexer"
    assert found["moe.W_gate"] == "muon_experts"
    assert found["conv.weight"] == "adamw"
    assert groups["adamw_gates"].weight_decay is False
    assert groups["muon_indexer"].lr_mult == 10.0
    frozen = nn.Linear(2, 2)
    frozen.weight.requires_grad_(False)
    try:
        build_groups(frozen)
    except ValueError as exc:
        assert "frozen" in str(exc)
    else:
        raise AssertionError("frozen parameter was accepted")
    try:
        classify("weird", torch.zeros(2, 2, 2, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("a 4-D tensor was classified")


def test_idle_slice_keeps_momentum():
    buf = torch.zeros(2, 2, 2)
    grad = torch.zeros(2, 2, 2)
    grad[0] = 1
    out = guarded_momentum_([buf], [grad], 0.95, True)
    assert torch.equal(buf[1], torch.zeros(2, 2))
    assert torch.allclose(buf[0], torch.full((2, 2), 0.05))
    assert torch.equal(out[0][1], torch.zeros(2, 2))
    assert tuple(slice_active(torch.zeros(1, 3)).shape) == (1, 1)
    assert tuple(slice_active(torch.zeros(2, 3, 4)).shape) == (2, 1, 1)


def test_dtype_cast_changes_the_newton_schulz_result():
    torch.manual_seed(1234)
    G = torch.randn(2, 8, 8)
    auto = zeropower_batched(G, steps=5, ns_dtype="auto")
    forced = zeropower_batched(G, steps=5, ns_dtype="fp32")
    assert auto.dtype is torch.bfloat16
    assert forced.dtype is torch.float32
    assert not torch.equal(auto.float(), forced)
    print({"ns_auto_dtype": str(auto.dtype), "ns_fp32_dtype": str(forced.dtype),
           "max_abs_diff": float((auto.float() - forced).abs().max())})


def test_owner_plan_is_deterministic():
    shapes = [(8, 8), (32, 16), (4, 4)]
    assert assign_owners(shapes, 1) == [0, 0, 0]
    first = assign_owners(shapes, 2)
    assert first == assign_owners(shapes, 2)
    assert first[1] == 0
    assert ns_cost((32, 16)) > ns_cost((8, 8))


def test_peaks_refuse_a_scaled_optimizer():
    opt = torch.optim.SGD([torch.zeros(2, 2)], lr=0.01)
    opt.param_groups[0]["name"] = "muon"
    peaks = LRPeaks.from_optimizer(opt)
    peaks.apply(opt, 0.0)
    assert opt.param_groups[0]["lr"] == 0.0
    try:
        LRPeaks.from_optimizer(opt)
    except ValueError as exc:
        assert "already scaled" in str(exc)
    else:
        raise AssertionError("a live rate was captured as a peak")
    try:
        LRPeaks({})
    except ValueError:
        pass
    else:
        raise AssertionError("empty peaks were accepted")


def test_newton_schulz_profile():
    from v5.optim.optim import NS_COEFFS
    torch.manual_seed(1234)
    G = torch.randn(4, 128, 128)
    a, b, c = NS_COEFFS
    zeropower_batched(G, steps=5, ns_dtype="fp32")
    repeats = 20
    t0 = time.perf_counter()
    for _ in range(repeats):
        zeropower_batched(G, steps=5, ns_dtype="fp32")
    whole = time.perf_counter() - t0
    base = G.float()
    base = (base / (base.flatten(1).norm(dim=1)[:, None, None] + 1e-7)).contiguous()
    t0 = time.perf_counter()
    for _ in range(repeats):
        X = base
        for _step in range(5):
            A = X @ X.transpose(1, 2)
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    mats = time.perf_counter() - t0
    print({"profile": "zeropower_batched", "stack": [4, 128, 128], "ns_steps": 5, "repeats": repeats,
           "whole_s": round(whole, 4), "matmul_steps_s": round(mats, 4),
           "matmul_share": round(mats / whole, 3), "device": "cpu", "dtype": "fp32"})
