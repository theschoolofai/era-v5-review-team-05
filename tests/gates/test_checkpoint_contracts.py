"""Actual DDP/DCP round trips for the released optimizers, CPU Gloo.

The release omits v5.dist; only that missing transport wrapper is aliased to
real torch.distributed in spawned workers. No optimizer/DCP code is mocked.
"""
import copy
import datetime
import json
import os
import time
from pathlib import Path
import sys
import types

import pytest
import torch
import torch.distributed as dist


class Model(torch.nn.Module):
    def __init__(self,shape,dtype):
        super().__init__()
        self.block=torch.nn.Module()
        self.block.W_gate=torch.nn.Parameter(torch.zeros(shape,dtype=dtype))

    def forward(self,x):
        return (self.block.W_gate*x).sum()


def equal_tree(a,b):
    if torch.is_tensor(a):
        return a.device==b.device and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def transport(monkeypatch=None):
    try:
        import v5.dist
    except ModuleNotFoundError as error:
        if error.name!='v5.dist':
            raise
        shim=types.ModuleType('v5.dist')
        shim.coll=dist
        if monkeypatch is None:
            sys.modules['v5.dist']=shim
        else:
            monkeypatch.setitem(sys.modules,'v5.dist',shim)


def worker(rank,world,rendezvous,folder,kind,shape,dtype,impl,fresh):
    # Keep heavyweight checkpoint imports out of parent test collection and
    # unrelated spawned tests. Each worker imports the actual public APIs.
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
    from torch.nn.parallel import DistributedDataParallel as DDP
    torch.set_num_threads(1)
    record=dict(rank=rank,phase='initialize')
    try:
        backend=os.environ.get('CHECKPOINT_TEST_BACKEND','gloo')
        device=torch.device('cuda',rank) if backend=='nccl' else torch.device('cpu')
        if backend=='nccl':
            torch.cuda.set_device(rank)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        dist.init_process_group(backend,init_method=rendezvous,rank=rank,world_size=world,
                                timeout=datetime.timedelta(seconds=8))
        transport()
        from v5.optim.groups import build_groups
        from v5.optim.optim import build_optimizers,Muon
        from v5.sched.lr import LRPeaks
        cfg=dict(zero1=kind.startswith('zero'),overlap='overlap' in kind,
                 muon_lr=.02,adamw_lr=.001,muon_wd=0.,weight_decay=0.,
                 betas=(.9,.99),eps=1e-8,muon_impl=impl,ns_dtype='fp32')

        def make():
            model=Model(shape,dtype).to(device)
            ddp=DDP(model)
            opts=build_optimizers(build_groups(model),cfg)
            opt=dict(opts.named)['adamw' if kind=='zero_adamw' else 'muon']
            if 'overlap' in kind:
                opt.attach(ddp)
            return model,ddp,opts,opt,LRPeaks.from_optimizer(opts)

        model,ddp,opts,opt,peaks=make()
        parameter=model.block.W_gate
        ref=torch.nn.Parameter(parameter.detach().clone())
        if kind=='zero_adamw':
            reference=torch.optim.AdamW([ref],lr=.001,betas=(.9,.99),eps=1e-8,weight_decay=0.)
        else:
            group=dict(params=[ref],in_out=len(shape)==3)
            reference=Muon([group],lr=.02,impl='eager',ns_dtype='fp32')

        def train(step):
            opts.zero_grad()
            x=torch.arange(parameter.numel(),dtype=torch.float32,device=parameter.device).reshape(shape)
            x=(world*((x.remainder(7)+1)*(rank+1)+step)).to(dtype)
            ddp(x).backward()
            # Independently known DDP mean for the rank-dependent linear loss.
            expected=(world*((torch.arange(parameter.numel(),dtype=torch.float32,device=parameter.device).reshape(shape).remainder(7)+1)
                      *((world+1)/2)+step)).to(dtype)
            torch.testing.assert_close(parameter.grad,expected,rtol=0,atol=0)
            ref.grad=parameter.grad.clone()
            opts.step()
            reference.step()
            # Different NS batch layouts can round differently; checkpoint
            # continuity below is checked bit-exact on the distributed path.
            torch.testing.assert_close(parameter,ref,rtol=.008 if dtype==torch.bfloat16 else 1e-5,atol=1e-7)

        if fresh:
            opts.step()
            assert not opt.state,'no-gradient step initialized state'
        if not fresh:
            train(1)
            opts.zero_grad()
        before=copy.deepcopy(opt.state_dict())
        weights=parameter.detach().clone()
        record.update(phase='checkpoint_get',state_entries=len(opt.state),state_bytes=opt.state_bytes() if hasattr(opt,'state_bytes') else None)
        start=time.perf_counter()
        state=get_optimizer_state_dict(model,opt)
        record['get_ms']=(time.perf_counter()-start)*1000
        assert equal_tree(state,get_optimizer_state_dict(model,opt)), 'repeated extraction differs' 
        record['phase']='after_get_barrier'
        dist.barrier()
        if not fresh:
            assert equal_tree(opt.state_dict(),before),'checkpoint extraction mutated optimizer state'
        assert torch.equal(parameter,weights),'checkpoint initialization changed weights'
        # Model params are replicated; optimizer tensor slots remain owner-only.
        if kind=='zero_adamw':
            expected_owned=rank==0
            tensors=[v for s in opt.state.values() for k,v in s.items() if torch.is_tensor(v) and k!='step']
            assert bool(tensors)==expected_owned
        elif kind=='zero_muon':
            plan=opt.owner_plan(world)
            for p,st in opt.state.items():
                if p.ndim==2:
                    assert ('buf' in st)==(plan[(id(p),None)]==rank)
                for e in range(p.shape[0]) if p.ndim==3 else []:
                    assert (e in st.get('bufs',{}))==(plan[(id(p),e)]==rank)
        record['phase']='dcp_save'
        checkpoint=Path(folder)/'checkpoint'
        dcp.save(dict(model=model.state_dict(),optimizer=state),checkpoint_id=checkpoint)
        peak_state=copy.deepcopy(peaks.state_dict())
        uninterrupted=(model,ddp,opts,opt)
        model,ddp,opts,opt,peaks=make()
        parameter=model.block.W_gate
        target=dict(model=model.state_dict(),optimizer=get_optimizer_state_dict(model,opt))
        record['phase']='dcp_load'
        dcp.load(target,checkpoint_id=checkpoint)
        model.load_state_dict(target['model'])
        record['phase']='checkpoint_set'
        set_optimizer_state_dict(model,opt,optim_state_dict=target['optimizer'])
        peaks.load_state_dict(peak_state)
        assert torch.equal(parameter,weights),'restored weights differ'
        if not fresh:
            assert equal_tree(opt.state_dict(),before),'restored optimizer state differs'
        else:
            # DCP initializes Adam-style state by a zero-lr step. Muon buffers
            # are zero, so the next real update must match fresh plain Muon.
            if kind=='zero_adamw':
                lr=reference.param_groups[0]['lr']
                reference.param_groups[0]['lr']=0.
                ref.grad=torch.zeros_like(ref)
                reference.step()
                reference.param_groups[0]['lr']=lr
        record['phase']='next_update'
        train(2)
        old_model,old_ddp,old_opts,old_opt=uninterrupted
        old_opts.zero_grad()
        values=torch.arange(parameter.numel(),dtype=torch.float32,device=parameter.device).reshape(shape)
        old_ddp((world*((values.remainder(7)+1)*(rank+1)+2)).to(dtype)).backward()
        old_opts.step()
        assert torch.equal(parameter,old_model.block.W_gate),'resume next update differs from uninterrupted distributed run'
        assert equal_tree(opt.state_dict(),old_opt.state_dict()),'resume next state differs from uninterrupted distributed run'
        record.update(phase='complete',roundtrip=True,next_update_matches_plain=True)
        dist.barrier()
    except Exception as error:
        message=str(error).splitlines()[0]
        if any(word in message.lower() for word in ['timed out','connection closed','connection reset']):
            message='collective timed out or peer closed connection'
        record.update(error_type=type(error).__name__,error=message)
    finally:
        (Path(folder)/f'rank{rank}.json').write_text(json.dumps(record))
        if dist.is_initialized():
            dist.destroy_process_group()


CASES=[
    ('zero_adamw',2,(4,),torch.float32,'eager',False),
    ('zero_adamw',2,(4,),torch.float32,'eager',True),
    ('zero_adamw',3,(4,),torch.bfloat16,'eager',False),
    ('zero_muon',2,(4,6),torch.float32,'eager',False),
    ('zero_muon',3,(2,4,6),torch.bfloat16,'eager',False),
    ('zero_muon',2,(4,6),torch.float32,'graph',False),
    ('overlap',2,(4,6),torch.float32,'eager',True),
    ('zero_overlap',2,(4,6),torch.float32,'eager',True),
    ('zero_overlap',3,(2,4,6),torch.float32,'eager',False),
]


@pytest.mark.parametrize('kind,world,shape,dtype,impl,fresh',CASES,
                         ids=[f'{k}-w{w}-{str(dt).split(".")[-1]}-{impl}-{"fresh" if fresh else "trained"}'
                              for k,w,shape,dt,impl,fresh in CASES])
def test_distributed_checkpoint_roundtrip(tmp_path,kind,world,shape,dtype,impl,fresh):
    import torch.multiprocessing as mp
    if os.environ.get('CHECKPOINT_TEST_BACKEND')=='nccl':
        assert dist.is_nccl_available() and torch.cuda.device_count()>=world, 'requires NCCL and one GPU per rank'
    context=mp.spawn(worker,args=(world,(tmp_path/'init').as_uri(),str(tmp_path),kind,shape,dtype,impl,fresh),
                     nprocs=world,join=False)
    deadline=time.monotonic()+90
    while not context.join(timeout=1):
        if time.monotonic()>deadline:
            for process in context.processes:
                process.terminate()
            pytest.fail('spawned checkpoint test exceeded 90 seconds')
    records=[json.loads((tmp_path/f'rank{r}.json').read_text()) for r in range(world)]
    output=os.environ.get('CHECKPOINT_REVIEW_OUTPUT')
    summary=dict(kind=kind,world=world,shape=shape,dtype=str(dtype),impl=impl,fresh=fresh,ranks=records)
    if output:
        path=Path(output)
        path.parent.mkdir(parents=True,exist_ok=True)
        existing=json.loads(path.read_text()) if path.exists() else []
        key=lambda row:(row['kind'],row['world'],row['dtype'],row['impl'],row['fresh'])
        existing=[row for row in existing if key(row)!=key(summary)]
        path.write_text(json.dumps(existing+[summary],indent=2)+'\n')
    assert all(r.get('roundtrip') and r.get('next_update_matches_plain') for r in records),json.dumps(records)
    print(json.dumps(dict(kind=kind,world=world,dtype=str(dtype),impl=impl,fresh=fresh,ranks=records)))


def test_owner_plan_does_not_initialize_state(monkeypatch):
    transport(monkeypatch)
    from v5.optim.muon_zero import ZeroMuon
    ps=[torch.nn.Parameter(torch.zeros(4,6)),torch.nn.Parameter(torch.zeros(2,4,6))]
    opt=ZeroMuon(ps,lr=.02,impl='eager')
    assert not opt.state
    assert len(opt.owner_plan(3))==3
    assert not opt.state


@pytest.mark.parametrize('lr,nonzero,initialized',[(.02,False,False),(0.,True,False),(0.,False,True)])
def test_overlap_rejects_missing_hook(tmp_path,monkeypatch,lr,nonzero,initialized):
    from torch.nn.parallel import DistributedDataParallel as DDP
    transport(monkeypatch)
    from v5.optim.muon_overlap import OverlapMuon
    dist.init_process_group('gloo',init_method=(tmp_path/'guard_init').as_uri(),rank=0,world_size=1,
                            timeout=datetime.timedelta(seconds=8))
    try:
        model=Model((4,6),torch.float32)
        ddp=DDP(model)
        p=model.block.W_gate
        opt=OverlapMuon([p],lr=lr,impl='eager').attach(ddp)
        p.grad=torch.ones_like(p) if nonzero else torch.zeros_like(p)
        if initialized:
            opt.state[p]['buf']=torch.ones_like(p)
        before=copy.deepcopy(opt.state_dict())
        with pytest.raises(RuntimeError,match='bucket hook did not run'):
            opt.step()
        assert torch.count_nonzero(p)==0
        assert equal_tree(before,opt.state_dict())
    finally:
        dist.destroy_process_group()
