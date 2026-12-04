"""Two-rank CPU/Gloo ZeroAdamW before/after step profile; synthetic gradients."""
import argparse
import cProfile
import datetime
import json
from pathlib import Path
import pstats
import statistics
import subprocess
import sys
import tempfile
import time
import types
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def worker(rank,rendezvous,folder):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=rendezvous,
                            timeout=datetime.timedelta(seconds=30))
    try:
        try:
            import v5.dist
        except ModuleNotFoundError as error:
            if error.name!='v5.dist':
                raise
            shim=types.ModuleType('v5.dist')
            shim.coll=dist
            sys.modules['v5.dist']=shim
        from v5.optim.muon_zero import ZeroAdamW
        original=types.ModuleType('_original_zero')
        exec(subprocess.check_output(['git','show','a1591b6:v5/optim/muon_zero.py'],cwd=ROOT,text=True),original.__dict__)
        rows=[]
        for dtype in [torch.float32,torch.bfloat16]:
            params=[[torch.nn.Parameter(torch.zeros(64,dtype=dtype)) for _ in range(32)] for _ in range(2)]
            opts=[cls(ps,lr=.001,betas=(.9,.99),weight_decay=0.) for cls,ps in zip([original.ZeroAdamW,ZeroAdamW],params)]
            for ps in params:
                for p in ps:
                    p.grad=torch.ones_like(p)
            for _ in range(10):
                for opt in opts:
                    opt.step()
            samples=[[],[]]
            for repeat in range(100):
                order=[0,1] if repeat%2==0 else [1,0]
                for index in order:
                    start=time.perf_counter()
                    opts[index].step()
                    samples[index].append((time.perf_counter()-start)*1000)
            for p,q in zip(*params):
                assert torch.equal(p,q)
                for key,value in opts[0].state.get(p,{}).items():
                    assert torch.equal(value,opts[1].state[q][key]) if torch.is_tensor(value) else value==opts[1].state[q][key]
            state_bytes=[o.state_bytes() for o in opts]
            assert state_bytes[0]==state_bytes[1]
            profile=cProfile.Profile()
            profile.enable()
            for _ in range(30):
                opts[1].step()
            profile.disable()
            stats=pstats.Stats(profile).stats
            top=sorted(stats.items(),key=lambda pair:pair[1][2],reverse=True)[:8]
            rows.append(dict(dtype=str(dtype),original_median_ms=statistics.median(samples[0]),
                candidate_median_ms=statistics.median(samples[1]),samples_ms=samples,
                state_bytes=state_bytes,weights_and_owned_slots_bit_equal=True,
                candidate_profile=[dict(function=Path(k[0]).name+':'+k[2],calls=v[1],self_ms=v[2]*1000,cumulative_ms=v[3]*1000) for k,v in top]))
        (Path(folder)/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,results=rows)))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        mp.spawn(worker,args=((Path(temp)/'init').as_uri(),temp),nprocs=2,join=True)
        results=[json.loads((Path(temp)/f'rank{r}.json').read_text()) for r in range(2)]
    result=dict(torch=torch.__version__,backend='gloo',world=2,parameter_vectors=32,
        elements_per_vector=64,threads_per_rank=1,warmups=10,repeats=100,profile_repeats=30,
        caveat='Synthetic optimizer step with supplied averaged gradients, not model training or a production throughput profile.',ranks=results)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    for rank in results:
        for row in rank['results']:
            print(json.dumps(dict(rank=rank['rank'],dtype=row['dtype'],before_ms=row['original_median_ms'],after_ms=row['candidate_median_ms'],state_bytes=row['state_bytes'])))


if __name__=='__main__':
    main()
