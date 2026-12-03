"""Before/after CPU profile of the public NS helper paths; synthetic inputs only.
Run from the repository root; no model or external data is required.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from v5.optim import ns_fast


def as_tensor(group):
    return group if torch.is_tensor(group) else torch.stack(group)


def describe(groups):
    return [dict(container=type(g).__name__,shape=list(as_tensor(g).shape),dtype=str(as_tensor(g).dtype)) for g in groups]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--base",default="a1591b66f1d06ecfa16bc6d9563c2de55a5876bd")
    parser.add_argument("--repeats",type=int,default=30)
    parser.add_argument("--warmup",type=int,default=5)
    parser.add_argument("--output")
    args=parser.parse_args()
    if args.repeats<1 or args.warmup<0:
        parser.error("repeats must be positive and warmup nonnegative")
    torch.set_num_threads(1)
    text=subprocess.check_output(["git","show",args.base+":v5/optim/ns_fast.py"],text=True)
    base=types.ModuleType("_original_ns_fast")
    exec(compile(text,"original_ns_fast.py","exec"),base.__dict__)
    torch.manual_seed(37)
    cases=[("homogeneous_fp32",[torch.randn(4,32,64),torch.randn(4,40,64)],dict(dtype="fp32")),
           ("mixed_policy",[torch.randn(2,64,96),torch.randn(2,80,96)],dict(dtype="bf16",dtype_small="fp32")),
           ("list_fp32",[list(torch.randn(4,32,64).unbind(0)),list(torch.randn(4,40,64).unbind(0))],dict(dtype="fp32"))]
    results=[]
    for name,groups,kw in cases:
        call=lambda module:module.zeropower_groups(groups,group_small=True,**kw)
        before=call(base)
        after=call(ns_fast)
        reference=base.zeropower_groups(groups,group_small=False,**kw)
        for _ in range(args.warmup):
            call(base)
            call(ns_fast)
        times={"base":[],"candidate":[]}
        for repeat in range(args.repeats):
            order=[("base",base),("candidate",ns_fast)]
            if repeat%2:
                order.reverse()
            for label,module in order:
                start=time.perf_counter()
                call(module)
                times[label].append((time.perf_counter()-start)*1000)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            call(ns_fast)
        events=prof.key_averages()
        total=sum(e.self_cpu_time_total for e in events)
        matmul=sum(e.self_cpu_time_total for e in events if e.key in ("aten::bmm","aten::mm","aten::baddbmm"))
        error=lambda outputs:max(float((as_tensor(a).float()-as_tensor(b).float()).abs().max()) for a,b in zip(outputs,reference))
        results.append(dict(case=name,inputs=describe(groups),options=kw,
            baseline_outputs=describe(before),candidate_outputs=describe(after),
            baseline_max_abs_vs_unmerged=error(before),candidate_max_abs_vs_unmerged=error(after),
            median_ms={label:statistics.median(values) for label,values in times.items()},
            homogeneous_outputs_bit_identical=all(torch.equal(as_tensor(a),as_tensor(b)) for a,b in zip(before,after)) if name!="mixed_policy" else None,
            candidate_profile=dict(matmul_self_cpu_share=matmul/total,
                top_self_cpu=[dict(op=e.key,us=e.self_cpu_time_total) for e in sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:5]])))
    record=dict(base=args.base,torch=torch.__version__,device="cpu",threads=1,
                repeats=args.repeats,warmup=args.warmup,alternated_order=True,results=results)
    output=json.dumps(record,indent=2)
    if args.output:
        path=Path(args.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
