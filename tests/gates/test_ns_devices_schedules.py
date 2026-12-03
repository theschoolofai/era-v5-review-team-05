"""Device/dtype and schedule contracts; CUDA skips explicitly when unavailable."""
import subprocess
import types
from pathlib import Path
import pytest
import torch
from v5.optim import ns_fast as ns

DTYPES = [torch.float16, torch.bfloat16, torch.float32]
NAMES = ['muon5', *ns.SCHEDULES]


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA PyTorch and a GPU')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return request.param


@pytest.fixture(scope='module')
def original():
    root = Path(__file__).resolve().parents[2]
    text = subprocess.check_output(['git','show','a1591b6:v5/optim/ns_fast.py'],cwd=root,text=True)
    module = types.ModuleType('_ns_original')
    exec(compile(text,'original_ns_fast.py','exec'),module.__dict__)
    return module


@pytest.mark.parametrize('input_dtype', DTYPES)
@pytest.mark.parametrize('compute_dtype', DTYPES)
@pytest.mark.parametrize('fuse', [False, True])
def test_device_dtype_matrix(device,input_dtype,compute_dtype,fuse):
    g=torch.randn(3,5,7,generator=torch.Generator().manual_seed(91)).to(device=device,dtype=input_dtype)
    g[1].zero_()
    old=g.clone()
    ref=ns.zeropower_batched(g,dtype=compute_dtype,fuse=fuse)
    assert ref.dtype == compute_dtype and torch.isfinite(ref).all()
    assert torch.count_nonzero(ref[1]) == 0
    grouped=ns.zeropower_groups([list(g.unbind())],dtype=compute_dtype,fuse=fuse)[0]
    listed=ns.zeropower_list(list(g.unbind()),dtype=compute_dtype,fuse=fuse)
    for out in (torch.stack(grouped),torch.stack(listed)):
        torch.testing.assert_close(out,ref,rtol=0,atol=0)
    for pd in DTYPES:
        ps=[torch.ones_like(x,dtype=pd) for x in g]
        expected=[p.clone().add_(u.to(pd),alpha=-.02) for p,u in zip(ps,ref)]
        assert ns.muon_update_groups([(list(g.unbind()),ps)],-.02,dtype=compute_dtype,fuse=fuse)==3
        for p,r in zip(ps,expected):
            torch.testing.assert_close(p,r,rtol=0,atol=0)
    assert ns.zeropower_batched(g[:0],dtype=compute_dtype).dtype==compute_dtype
    assert torch.equal(g,old)


@pytest.mark.parametrize('name', NAMES)
@pytest.mark.parametrize('compute_dtype', DTYPES)
@pytest.mark.parametrize('fuse', [False,True])
def test_schedule_expansion_and_original(device,original,name,compute_dtype,fuse):
    g=torch.randn(3,7,5,generator=torch.Generator().manual_seed(17)).to(device)
    g[1].zero_()
    kwargs=dict(dtype=compute_dtype,fuse=fuse)
    out=ns.zeropower_batched(g,steps=99,coefs=name,**kwargs)
    explicit=ns.zeropower_batched(g,coefs=ns.schedule(name),norm_margin=ns.schedule_margin(name),**kwargs)
    baseline=original.zeropower_batched(g,steps=99,coefs=name,**kwargs)
    assert out.dtype==compute_dtype and torch.isfinite(out).all()
    assert torch.count_nonzero(out[1])==0
    torch.testing.assert_close(out,explicit,rtol=0,atol=0)
    torch.testing.assert_close(out,baseline,rtol=0,atol=0)
    # The list wrapper must forward every schedule and small-matrix dtype.
    listed=ns.zeropower_list(list(g.unbind()),coefs=name,dtype='bf16',dtype_small=compute_dtype,fuse=fuse)
    torch.testing.assert_close(torch.stack(listed),out,rtol=0,atol=0)


@pytest.mark.parametrize('name', NAMES)
def test_schedule_against_independent_polynomial(device,name):
    g=torch.randn(3,7,5,generator=torch.Generator().manual_seed(17)).to(device)
    ref=g.transpose(1,2).double()
    # Match the documented fp32 norm accumulation; polynomial reference is fp64.
    norm=torch.linalg.vector_norm(g.transpose(1,2),dim=(1,2),dtype=torch.float32)+1e-7
    margin=ns.schedule_margin(name)
    if margin!=1:
        # implementation multiplies norm before adding no further epsilon
        norm=norm*margin
    ref=ref/norm[:,None,None].double()
    for a,b,c in ns.schedule(name):
        gram=ref@ref.transpose(1,2)
        ref=a*ref+(b*gram+c*(gram@gram))@ref
    out=ns.zeropower_batched(g,coefs=name,dtype='fp32',fuse=False)
    torch.testing.assert_close(out.double(),ref.transpose(1,2),rtol=3e-4,atol=2e-5)

@pytest.mark.parametrize('input_dtype', DTYPES)
@pytest.mark.parametrize('small_dtype', DTYPES)
def test_device_mixed_policy_padding(device,input_dtype,small_dtype):
    generator=torch.Generator().manual_seed(37)
    groups=[torch.randn(1,64,96,generator=generator).to(device=device,dtype=input_dtype),
            torch.randn(1,80,96,generator=generator).to(device=device,dtype=input_dtype)]
    before=[g.clone() for g in groups]
    out=ns.zeropower_groups(groups,dtype='bf16',dtype_small=small_dtype)
    assert [u.dtype for u in out]==[small_dtype,torch.bfloat16]
    assert all(torch.isfinite(u).all() for u in out)
    if small_dtype!=torch.bfloat16:
        # Distinct compute policies must be kept in separate buckets.
        separate=ns.zeropower_groups(groups,dtype='bf16',dtype_small=small_dtype,group_small=False)
        for actual,expected in zip(out,separate):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert all(torch.equal(g,b) for g,b in zip(groups,before))
