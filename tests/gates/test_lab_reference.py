"""Released-code comparison against an actual pinned era-v5-lab checkout.
Set V5_LAB to a clean checkout of LAB_COMMIT, then run this file with pytest.
Only documented shared behavior must match; production extensions are explicit.
"""
import copy
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from v5.optim.groups import build_groups
from v5.optim.optim import Muon, build_optimizers, zeropower_batched
from v5.sched.lr import LRPeaks, lr_scale

LAB_COMMIT = "17450ab30f720b689b317ffeb63805eb587f6767"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def references():
    root = os.environ.get("V5_LAB")
    if not root:
        pytest.skip("set V5_LAB to the pinned lab checkout; no fabricated reference is substituted")
    root = Path(root).resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    assert actual == LAB_COMMIT, f"lab revision must be {LAB_COMMIT}, got {actual}"
    paths = ["teams/05-architecture/harness/week2/optim.py", "teams/06-performance/models/optim.py"]
    assert subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *paths]).returncode == 0
    torch.set_num_threads(1)
    lab = load_module("_team5_pinned_lab_optimizer", root / paths[0])
    sys.path.insert(0, str(root / "teams/06-performance"))
    perf = load_module("_team6_pinned_lab_optimizer", root / paths[1])
    return lab, perf


@pytest.mark.parametrize("shape", [(1,1),(4,7),(7,4),(8,8)])
@pytest.mark.parametrize("dtype", [torch.float32,torch.bfloat16])
def test_stock_ns_matches_pinned_team5_lab(references, shape, dtype):
    lab, _ = references
    torch.manual_seed(37)
    g = torch.randn(3,*shape,dtype=dtype)
    g[1].zero_()
    assert torch.equal(zeropower_batched(g),lab.zeropower_batched(g))


@pytest.mark.parametrize("shape", [(4,7),(7,4)])
def test_stock_ns_matches_current_team6_original_family(references, shape):
    _, perf = references
    torch.manual_seed(37)
    g = torch.randn(3,*shape)
    torch.testing.assert_close(zeropower_batched(g),
        perf.zeropower_via_newtonschulz5_batched(g),rtol=0,atol=0)


@pytest.mark.parametrize("dtype", [torch.float32,torch.bfloat16])
@pytest.mark.parametrize("nesterov", [False,True])
def test_plain_muon_updates_and_populated_idle_state_match_lab(references, dtype, nesterov):
    lab, _ = references
    torch.manual_seed(37)
    ps=[nn.Parameter(torch.randn(*shape,dtype=dtype)) for shape in [(4,7),(7,4),(4,7)]]
    refs=[nn.Parameter(p.detach().clone()) for p in ps]
    opt=Muon(ps,lr=.02,nesterov=nesterov,impl="eager")
    baseline=lab.Muon(refs,lr=.02,nesterov=nesterov)
    for step in range(4):
        for i,(p,r) in enumerate(zip(ps,refs)):
            g=torch.randn_like(p)
            if step==1 and i==0:
                g.zero_()
            p.grad=g
            r.grad=g.clone()
        opt.step()
        baseline.step()
        for p,r in zip(ps,refs):
            torch.testing.assert_close(p,r,rtol=0,atol=0)
            torch.testing.assert_close(opt.state[p]["buf"],baseline.state[r]["buf"],rtol=0,atol=0)


@pytest.mark.parametrize("total", [1,2,7,100,1000])
@pytest.mark.parametrize("fractions", [(.01,.2,.05),(.25,.5,.1)])
def test_wsd_matches_actual_lab_not_just_bundled_snapshot(references,total,fractions):
    lab,_=references
    warm,decay,final=fractions
    cfg=dict(schedule="wsd",warmup_frac=warm,decay_frac=decay,final_lr_frac=final)
    assert [lr_scale(s,total,warm,decay,final) for s in range(1,total+1)] == [lab.lr_scale(s,total,cfg) for s in range(1,total+1)]


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(4,6))
        self.bias=nn.Parameter(torch.randn(6))
    def forward(self,x):
        return x @ self.weight+self.bias


LAB_CFG=dict(name="muon",muon_lr=.02,lr=.001,betas=(.9,.99),eps=1e-6,weight_decay=0.)
RELEASE_CFG=dict(muon_lr=.02,adamw_lr=.001,betas=(.9,.99),eps=1e-6,
                 weight_decay=0.,muon_wd=0.,muon_impl="eager")


def rates(opt):
    return {kind:[g["lr"] for g in inner.param_groups] for kind,inner in opt.named}


@pytest.mark.parametrize("checkpoint", [1,6])
def test_lab_and_release_training_updates_and_resume_agree(references,checkpoint):
    lab,_=references
    torch.manual_seed(37)
    model=Tiny()
    other=Tiny()
    other.load_state_dict(copy.deepcopy(model.state_dict()))
    opt=build_optimizers(build_groups(model),RELEASE_CFG)
    base=lab.build_optimizer(other,LAB_CFG)
    peaks=LRPeaks.from_optimizer(opt)
    for step in range(1,9):
        scale=lr_scale(step,8,.25,.5,.1)
        peaks.apply(opt,scale)
        lab.set_lr_scale(base,scale)
        assert rates(opt)==rates(base)
        torch.manual_seed(100+step)
        x=torch.randn(3,4)
        opt.zero_grad()
        base.zero_grad()
        model(x).square().mean().backward()
        other(x).square().mean().backward()
        opt.step()
        base.step()
        for p,r in zip(model.parameters(),other.parameters()):
            torch.testing.assert_close(p,r,rtol=0,atol=0)
        if step==checkpoint:
            assert scale!=1
            state=copy.deepcopy(opt.state_dict())
            base_state=copy.deepcopy(base.state_dict())
            peak_state=copy.deepcopy(peaks.state_dict())
            fresh=Tiny()
            fresh.load_state_dict(model.state_dict())
            fresh_base=Tiny()
            fresh_base.load_state_dict(other.state_dict())
            opt=build_optimizers(build_groups(fresh),RELEASE_CFG)
            peaks=LRPeaks.from_optimizer(opt)
            opt.load_state_dict(state)
            peaks.load_state_dict(peak_state)
            base=lab.build_optimizer(fresh_base,LAB_CFG)
            base.load_state_dict(base_state)
            model,other=fresh,fresh_base


def test_zero_gradient_lazy_allocation_difference_is_explicit(references):
    lab,_=references
    p=nn.Parameter(torch.ones(4,7))
    q=nn.Parameter(p.detach().clone())
    opt=Muon([p],lr=.02,impl="graph")
    base=lab.Muon([q],lr=.02)
    p.grad=torch.zeros_like(p)
    q.grad=torch.zeros_like(q)
    opt.step()
    base.step()
    assert q not in base.state
    assert torch.equal(opt.state[p]["buf"],torch.zeros_like(p))
    assert torch.equal(p,q)
    torch.manual_seed(37)
    p.grad=torch.randn_like(p)
    q.grad=p.grad.clone()
    opt.step()
    base.step()
    assert torch.equal(p,q)


def test_decay_fix_matches_lab_direct_muon_api(references):
    lab,_=references
    p=nn.Parameter(torch.full((2,2),1.5,dtype=torch.bfloat16))
    q=nn.Parameter(p.detach().clone())
    p.grad=torch.ones_like(p)
    q.grad=torch.ones_like(q)
    opt=Muon([p],lr=.02,weight_decay=.1,impl="eager")
    base=lab.Muon([q],lr=.02,weight_decay=.1)
    opt.step()
    base.step()
    assert torch.equal(p,q)


class NamedExceptions(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Module()
        self.block.weight=nn.Parameter(torch.randn(4,6))
        self.block.bias=nn.Parameter(torch.randn(6))
        self.block.router=nn.Module()
        self.block.router.gate=nn.Linear(4,2,bias=False)
        self.block.indexer=nn.Module()
        self.block.indexer.W_Iw=nn.Linear(4,2,bias=False)
        self.block.coeffs=nn.Module()
        self.block.coeffs.phi=nn.Parameter(torch.randn(2,2))


def test_named_group_exceptions_are_intentional_release_changes(references):
    lab,_=references
    model=NamedExceptions()
    base=lab.build_optimizer(model,LAB_CFG)
    release=build_optimizers(build_groups(model),RELEASE_CFG)
    membership=lambda opt:{id(p):kind for kind,inner in opt.named for group in inner.param_groups for p in group["params"]}
    old,new=membership(base),membership(release)
    expected={"block.weight":("muon","muon"),"block.bias":("adamw","adamw"),
              "block.router.gate.weight":("muon","adamw"),
              "block.indexer.W_Iw.weight":("muon","adamw"),
              "block.coeffs.phi":("muon","adamw")}
    assert {name:(old[id(p)],new[id(p)]) for name,p in model.named_parameters()}==expected


def test_expert_stack_is_a_release_extension(references):
    lab,_=references
    model=nn.Module()
    model.block=nn.Module()
    model.block.W_gate=nn.Parameter(torch.randn(2,4,6))
    model.bias=nn.Parameter(torch.zeros(6))
    with pytest.raises(ValueError,match="only 2D"):
        lab.build_optimizer(model,LAB_CFG)
    release=build_optimizers(build_groups(model),RELEASE_CFG)
    for p in model.parameters():
        p.grad=torch.ones_like(p)
    before=model.block.W_gate.detach().clone()
    release.step()
    assert not torch.equal(model.block.W_gate,before)
