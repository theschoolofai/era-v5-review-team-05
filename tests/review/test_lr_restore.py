"""A3. LRPeaks restore (v5/sched/lr.py): a resumed run must continue with exactly the learning rates of an uninterrupted run.

The old bug: the peak lived in the param groups; after a restore the already-lowered lr was taken as the new peak, so the rest of the schedule shrank.
LRPeaks keeps the peaks apart, captured once from a pristine optimizer, saved in its own state_dict. The shipped gate tests lr_scale only.
"""
import copy

import pytest
import torch

from v5.optim.groups import build_groups
from v5.optim.optim import build_optimizers
from v5.sched.lr import LRPeaks, lr_scale

import standin

T, SAVE_AT = 100, 60
SCHED = dict(warmup_frac=0.1, decay_frac=0.2, final_lr_frac=0.0)
CFG = dict(muon_lr=0.02, adamw_lr=1e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.1, muon_wd=0.01)


def _setup(model):
    opt = build_optimizers(build_groups(model), CFG)
    return opt, LRPeaks.from_optimizer(opt)


def _train(model, opt, peaks, steps, log):
    for s in steps:
        peaks.apply(opt, lr_scale(s, T, **SCHED))
        log[s] = {pg["name"]: pg["lr"] for pg in opt.param_groups}
        gen = torch.Generator().manual_seed(s)
        for p in model.parameters():
            p.grad = torch.randn(p.shape, generator=gen) * 1e-2
        opt.step()


def test_resume_gives_the_same_learning_rates_and_weights():
    """Uninterrupted run vs save at step 60 -> fresh model and optimizers -> restore -> continue. Every group's lr at every step 61..100 is equal, and the final weights are bit-identical."""
    m1 = standin.build(); o1, p1 = _setup(m1); full = {}
    _train(m1, o1, p1, range(1, T + 1), full)

    m2 = standin.build(); o2, p2 = _setup(m2); part = {}
    _train(m2, o2, p2, range(1, SAVE_AT + 1), part)
    ckpt = dict(model=copy.deepcopy(m2.state_dict()), opt=copy.deepcopy(o2.state_dict()), peaks=p2.state_dict())

    m3 = standin.build(seed=99)                                       # different init: everything must come from the checkpoint
    o3, p3 = _setup(m3)                                               # peaks captured from the PRISTINE optimizer (the documented order)
    m3.load_state_dict(ckpt["model"])
    p3.load_state_dict(ckpt["peaks"], config_peaks=p3.peaks)
    o3.load_state_dict(ckpt["opt"])
    _train(m3, o3, p3, range(SAVE_AT + 1, T + 1), part)

    for s in range(SAVE_AT + 1, T + 1):
        assert part[s] == full[s], s
    for (n, a), (_, b) in zip(m1.named_parameters(), m3.named_parameters()):
        assert torch.equal(a, b), n
    print(f"\nA3: lr equal at steps {SAVE_AT + 1}..{T} in {len(full[T])} groups; final weights bit-identical")


def test_capturing_peaks_from_a_restored_optimizer_is_refused():
    """FINDING A3-1, fixed in this PR. The old bug's pattern: build a fresh optimizer, load the checkpoint into it, then capture the peaks.
    Before the fix this was not refused (the guard was a flag on the optimizer object) and recorded 0.50 x the true peak; now it is refused."""
    m = standin.build(); o, p = _setup(m)
    _train(m, o, p, range(1, 91), {})                                 # step 90 is inside the decay (steps 81..100): lr = 0.5 x peak
    sd = copy.deepcopy(o.state_dict())
    m2 = standin.build(); o2 = build_optimizers(build_groups(m2), CFG)
    o2.load_state_dict(sd)
    assert [pg["lr"] for pg in o2.param_groups] == pytest.approx([p.peaks[pg["name"]] * lr_scale(90, T, **SCHED) for pg in o2.param_groups])   # it holds 0.5 x peak
    with pytest.raises(ValueError, match="already has state"):
        LRPeaks.from_optimizer(o2)


def test_capture_from_an_optimizer_that_stepped_is_refused():
    """The same rule without a checkpoint: an optimizer that has taken a step is not pristine; a fresh one is."""
    m = standin.build(); o, p = _setup(m)
    _train(m, o, p, range(1, 3), {})
    LRPeaks.from_optimizer(build_optimizers(build_groups(m), CFG))
    o._v5_lr_scaled = False                                           # only the new rule can catch it now
    with pytest.raises(ValueError, match="already has state"):
        LRPeaks.from_optimizer(o)


def test_a_changed_config_peak_is_refused_naming_the_group():
    m = standin.build(); o, p = _setup(m)
    cfg = dict(p.peaks); cfg["adamw_gates"] *= 2
    with pytest.raises(ValueError, match="adamw_gates"):
        LRPeaks(p.peaks).load_state_dict(p.state_dict(), config_peaks=cfg)


def test_mismatched_groups_or_version_are_refused():
    m = standin.build(); o, p = _setup(m)
    sd = p.state_dict()
    fewer = {k: v for k, v in p.peaks.items() if k != "muon_indexer"}
    with pytest.raises(ValueError, match="peak groups differ"):
        LRPeaks(fewer).load_state_dict(sd)
    with pytest.raises(ValueError, match="version"):
        LRPeaks(p.peaks).load_state_dict(dict(sd, version=2))


def test_apply_refuses_negative_scale_and_unknown_groups():
    m = standin.build(); o, p = _setup(m)
    with pytest.raises(ValueError):
        p.apply(o, -0.1)
    with pytest.raises(KeyError):
        LRPeaks({k: v for k, v in p.peaks.items() if k != "adamw_gates"}).apply(o, 0.5)
    with pytest.raises(KeyError):
        LRPeaks(dict(p.peaks, extra=1.0)).apply(o, 0.5)


def test_apply_that_refuses_leaves_the_optimizer_unchanged():
    """FINDING A3-2, fixed in this PR: before, apply() wrote lr group by group and raised at the first unknown group, leaving earlier groups changed."""
    m = standin.build(); o, p = _setup(m)
    before = [pg["lr"] for pg in o.param_groups]
    with pytest.raises(KeyError):
        LRPeaks({k: v for k, v in p.peaks.items() if k != "adamw_gates"}).apply(o, 0.5)
    assert [pg["lr"] for pg in o.param_groups] == before


def test_capture_from_an_already_scaled_optimizer_is_refused():
    m = standin.build(); o, p = _setup(m)
    p.apply(o, 0.5)
    with pytest.raises(ValueError, match="already scaled"):
        LRPeaks.from_optimizer(o)


def test_lr_scale_edges():
    assert lr_scale(1, 1000, 0.01, 0.2) == 0.1                        # warmup: 10 steps, step 1 = 1/10
    assert lr_scale(10, 1000, 0.01, 0.2) == 1.0
    assert lr_scale(800, 1000, 0.01, 0.2) == 1.0 and lr_scale(801, 1000, 0.01, 0.2) < 1.0
    assert lr_scale(1000, 1000, 0.01, 0.2, 0.05) == pytest.approx(0.05)
    assert lr_scale(1, 1000, 0.0, 0.2) == 1.0                         # no warmup
    assert lr_scale(1000, 1000, 0.01, 0.0) == 1.0                     # no decay
    assert lr_scale(1, 40, 0.01, 0.2) == 1.0                          # NOTE: round(0.01 x 40) = 0, so a run under 50 steps has no warmup at all
    for bad in (0, 1001):
        with pytest.raises(ValueError):
            lr_scale(bad, 1000)
    with pytest.raises(NotImplementedError):
        lr_scale(1, 1000, growth_events=[10])
