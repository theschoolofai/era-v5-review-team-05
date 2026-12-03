"""Synthetic training integration of the released optimizer/scheduler only.
No external lab or production model is used or claimed.
"""
import argparse
import copy
import io
import json
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from v5.optim import ns_fast
from v5.optim import optim
from v5.optim.groups import build_groups
from v5.sched.lr import LRPeaks,lr_scale

SPEC=dict(vocab_size=31,width=16,hidden=24,batch_size=2,sequence_length=8)


class SyntheticModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=torch.nn.Embedding(31,16)
        self.block=torch.nn.Sequential(torch.nn.Linear(16,24,bias=False),
                                       torch.nn.SiLU(),torch.nn.Linear(24,16,bias=False))
        self.norm=torch.nn.LayerNorm(16)
        self.head=torch.nn.Linear(16,31,bias=False)

    def forward(self,ids,valid):
        x=self.embedding(ids)
        return self.head(self.norm(x+self.block(x)))

def sync(device):
    if device=='cuda':
        torch.cuda.synchronize()


def make(model_cls,device,seed,config):
    torch.manual_seed(seed)
    model=model_cls().to(device)
    opts=optim.build_optimizers(build_groups(model),dict(muon_lr=.02,adamw_lr=.001,
        muon_wd=0.,weight_decay=.01,betas=(.9,.99),eps=1e-8,chunk=2,**config))
    return model,opts,LRPeaks.from_optimizer(opts)


def run(model_cls,module,device,seed,config,steps,resume):
    optim.ns_fast=module
    model,opts,peaks=make(model_cls,device,seed,config)
    ids=torch.arange(16,device=device).reshape(2,8)%31
    valid=torch.ones_like(ids,dtype=torch.bool)
    target=(ids+1)%31
    trace=[]
    samples=[]
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for step in range(1,steps+1):
        sync(device)
        start=time.perf_counter()
        peaks.apply(opts,lr_scale(step,steps,.25,.25,.1))
        opts.zero_grad()
        loss=F.cross_entropy(model(ids,valid).reshape(-1,31),target.flatten())
        loss.backward()
        # No autocast or scaler; weights, gradients, momentum remain fp32.
        opts.step()
        sync(device)
        elapsed=(time.perf_counter()-start)*1000
        trace.append(float(loss.detach()))
        assert torch.isfinite(loss)
        for p in model.parameters():
            assert p.dtype==torch.float32 and torch.isfinite(p).all()
            assert p.grad is None or torch.isfinite(p.grad).all()
        if step>4:
            samples.append(elapsed)
        if resume and step==steps//2:
            stream=io.BytesIO()
            torch.save(dict(model=model.state_dict(),optimizer=opts.state_dict(),peaks=peaks.state_dict()),stream)
            stream.seek(0)
            # Stage deserialization on CPU: do not move AdamW's CPU step counter to CUDA.
            saved=torch.load(stream,map_location='cpu',weights_only=False)
            model,opts,peaks=make(model_cls,device,seed,config)
            model.load_state_dict(saved['model'])
            opts.load_state_dict(saved['optimizer'])
            peaks.load_state_dict(saved['peaks'])
    muon=dict(opts.named)["muon"]
    graph_captured=muon._gc_graph is not None
    if device=="cuda" and config["muon_impl"]=="graph":
        assert graph_captured, "graph configuration never captured"
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    stat=dict(graph_captured=graph_captured,loss_first=trace[0],loss_last=trace[-1],loss_trace=trace,
              median_step_ms=statistics.median(samples),step_samples_ms=samples,
              parameter_count=sum(p.numel() for p in model.parameters()),
              peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None)
    # Optimizer state comparison includes counters and momentum/Adam slots.
    optstate=copy.deepcopy(opts.state_dict())
    del model,opts
    return state,optstate,stat


def equal_tree(a,b):
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    assert args.steps>=8
    assert args.device!='cuda' or torch.cuda.is_available(), 'CUDA required, not skipped'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    original=types.ModuleType('original_ns')
    exec(subprocess.check_output(['git','show','a1591b6:v5/optim/ns_fast.py'],cwd=ROOT,text=True),original.__dict__)
    results=[]
    for ns_impl,impl in [('stock','eager'),('stock','graph'),('chunked','eager')]:
        for dtype in ['fp32','auto']:
            config=dict(ns_impl=ns_impl,muon_impl=impl,ns_dtype=dtype)
            for seed in [17,37]:
                samples={'original':[],'candidate':[]}
                reference=None
                for repeat in range(args.repeats):
                    order=[('original',original),('candidate',ns_fast)]
                    if repeat%2:
                        order.reverse()
                    for name,module in order:
                        weights,slots,stat=run(SyntheticModel,module,args.device,seed,config,args.steps,False)
                        if reference is None:
                            reference=(weights,slots,stat['loss_trace'])
                        else:
                            assert equal_tree(weights,reference[0]),'before/after weights differ'
                            assert equal_tree(slots,reference[1]),'before/after optimizer state differs'
                            assert stat['loss_trace']==reference[2],'before/after loss differs'
                        samples[name].append(stat)
                weights,slots,resumed=run(SyntheticModel,ns_fast,args.device,seed,config,args.steps,True)
                assert equal_tree(weights,reference[0]),'resumed weights differ'
                assert equal_tree(slots,reference[1]),'resumed optimizer state differs'
                assert resumed['loss_trace']==reference[2],'resumed loss differs'
                result=dict(config=config,seed=seed,before_after_bit_equal=True,resume_bit_equal=True,runs=samples,
                            before_median_ms=statistics.median(r['median_step_ms'] for r in samples['original']),
                            after_median_ms=statistics.median(r['median_step_ms'] for r in samples['candidate']))
                results.append(result)
                print(json.dumps({k:v for k,v in result.items() if k!='runs'}),flush=True)
    metadata=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                  device=args.device,tf32=False,autocast=False,deterministic_algorithms=True,parameter_dtype='fp32',
                  fixture="synthetic token classifier",spec=SPEC,batch_size=2,steps=args.steps,repeats=args.repeats,
                  gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                  caveat='Synthetic fixture using released optimizer/scheduler only; no external lab, production model, corpus, scale or convergence claim.')
    text=json.dumps(dict(metadata=metadata,results=results),indent=2)
    text=re.sub(r"\[\s*\n\s*([-+0-9.eE,\s]+)\n\s*\]", lambda m: "["+" ".join(m.group(1).split())+"]", text)
    Path(args.output).write_text(text+'\n')


if __name__=='__main__':
    main()
