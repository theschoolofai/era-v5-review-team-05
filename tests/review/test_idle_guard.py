"""A2. The idle-expert guard (v5/optim/optim.py: slice_active, guarded_momentum_, guarded_decay_).

An expert slice whose gradient is exactly zero gets no momentum update, no Newton-Schulz step and no weight decay. These tests pin what that means for the
idle slice, for the busy slices next to it, for an expert that comes back, and where the guard stops (exact zero only). CPU, Muon only.
"""
import pytest
import torch

from v5.optim.optim import Muon

E, D, H = 4, 16, 32
LR, WD = 0.02, 0.1


def _muon(params, impl="eager", in_out=True, wd=WD):
    return Muon([dict(params=params, in_out=in_out, weight_decay=wd)], lr=LR, impl=impl)


def _grad(seed, shape=(E, D, H), scale=1e-3):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * scale


def _stack(seed=0):
    return torch.nn.Parameter(torch.randn(E, D, H, generator=torch.Generator().manual_seed(seed)) * 0.1)


def _step(opt, p, g):
    p.grad = g.clone()
    opt.step()


def test_idle_expert_keeps_weight_momentum_and_skips_decay():
    W = _stack(); opt = _muon([W])
    _step(opt, W, _grad(1))                                          # step 1: all active, so expert 1 has momentum
    w1, buf1 = W[1].detach().clone(), opt.state[W]["buf"][1].clone()
    g = _grad(2); g[1] = 0                                           # step 2: expert 1 gets no tokens
    _step(opt, W, g)
    assert torch.equal(W[1], w1)                                     # no NS step, no weight decay
    assert torch.equal(opt.state[W]["buf"][1], buf1)                 # momentum unchanged
    for e in (0, 2, 3):
        assert not torch.equal(W[e], w1) and W[e].ne(0).any()


def test_busy_experts_are_bit_identical_whatever_the_idle_one_does():
    """Experts 0, 2, 3 after an idle expert 1 equal experts 0, 2, 3 after an active expert 1: the guard touches only its own slice."""
    Wa, Wb = _stack(), _stack(); oa, ob = _muon([Wa]), _muon([Wb])
    for o, W in ((oa, Wa), (ob, Wb)):
        _step(o, W, _grad(1))
    ga, gb = _grad(2), _grad(2)
    ga[1] = 0                                                        # run a: expert 1 idle; run b: expert 1 active
    _step(oa, Wa, ga); _step(ob, Wb, gb)
    for e in (0, 2, 3):
        assert torch.equal(Wa[e], Wb[e])
        assert torch.equal(oa.state[Wa]["buf"][e], ob.state[Wb]["buf"][e])
    assert not torch.equal(Wa[1], Wb[1])


def test_an_expert_resumes_from_the_momentum_it_had():
    """Idle for steps 2 to 4, active at 5: the same as a run in which those three steps never happened for that expert."""
    W = _stack(); opt = _muon([W])
    R = _stack(); ref = _muon([R])                                   # reference: only steps 1 and 5
    _step(opt, W, _grad(1)); _step(ref, R, _grad(1))
    for s in (2, 3, 4):
        g = _grad(s); g[1] = 0
        _step(opt, W, g)
    g5 = _grad(5)
    _step(opt, W, g5); _step(ref, R, g5)
    assert torch.equal(opt.state[W]["buf"][1], ref.state[R]["buf"][1])
    assert torch.equal(W[1], R[1])


def _moved(scale, steps=5):
    """relative change of each expert after `steps` steps; expert 1 gets an exact zero, expert 2 only noise of `scale` (no momentum history)"""
    W = _stack(); w0 = W.detach().clone(); opt = _muon([W], wd=0.0)
    for s in range(steps):
        g = _grad(10 + s)
        g[1] = 0
        g[2] = torch.randn(D, H, generator=torch.Generator().manual_seed(100 + s)) * scale
        _step(opt, W, g)
    return [((W[e] - w0[e]).norm() / w0[e].norm()).item() for e in range(E)]


def test_edge_a_tiny_gradient_gets_a_full_size_step():
    """FINDING A2-1: the guard is exact-zero only. A slice whose gradient is all ~1e-8 is 'active', and Newton-Schulz normalises it to a full-size update."""
    m = _moved(1e-8)
    active = (m[0] + m[3]) / 2
    assert m[1] == 0.0                                               # exact zero: guarded
    assert m[2] > 0.5 * active                                       # 1e-8 noise: moves like a busy expert
    print(f"\nA2 edge, 1e-8 noise: busy {m[0]:.3f} / {m[3]:.3f}, zero {m[1]:.3f}, tiny {m[2]:.3f}")


def test_edge_below_the_ns_eps_the_step_fades():
    """Below Newton-Schulz's eps (1e-7 on the Frobenius norm) the step fades: 1e-12 noise barely moves the slice."""
    m = _moved(1e-12)
    assert m[1] == 0.0 and m[2] < 0.05 * (m[0] + m[3]) / 2
    print(f"\nA2 edge, 1e-12 noise: busy {m[0]:.3f} / {m[3]:.3f}, zero {m[1]:.3f}, tiny {m[2]:.4f}")


@pytest.mark.parametrize("impl", ["eager", "graph"])
def test_one_step_on_the_stack_equals_E_separate_steps(impl):
    """optim.py's docstring: 'A step on [E,d,h] equals E separate 2-D steps (gate)'. The gate is not in this repo; this checks it, with one idle expert at step 2."""
    W = _stack()
    S = [torch.nn.Parameter(W[e].detach().clone()) for e in range(E)]
    o3, o2 = _muon([W], impl=impl), _muon(S, impl=impl)
    for s in (1, 2, 3):
        g = _grad(s)
        if s == 2:
            g[1] = 0
        W.grad = g.clone()
        for e in range(E):
            S[e].grad = g[e].clone()
        o3.step(); o2.step()
    for e in range(E):
        assert torch.equal(W[e], S[e])
        assert torch.equal(o3.state[W]["buf"][e], o2.state[S[e]]["buf"])


def test_a_whole_2d_matrix_with_zero_gradient_is_untouched():
    M = torch.nn.Parameter(torch.randn(D, H) * 0.1); opt = _muon([M], in_out=False)
    _step(opt, M, _grad(1, (D, H)))
    m1, b1 = M.detach().clone(), opt.state[M]["buf"].clone()
    _step(opt, M, torch.zeros(D, H))
    assert torch.equal(M, m1) and torch.equal(opt.state[M]["buf"], b1)


def test_graph_impl_on_cpu_equals_eager():
    """The default impl ('graph') runs its split path eagerly on CPU; its docstring says bit-exact to the eager step. With an idle expert in the mix."""
    Wa, Wb = _stack(), _stack(); oa, ob = _muon([Wa], impl="graph"), _muon([Wb], impl="eager")
    for s in (1, 2, 3, 4):
        g = _grad(s)
        if s in (2, 3):
            g[2] = 0
        _step(oa, Wa, g); _step(ob, Wb, g)
    assert torch.equal(Wa, Wb) and torch.equal(oa.state[Wa]["buf"], ob.state[Wb]["buf"])
