"""X37 item 5 (the lead 29 Nov): Muon with the Newton-Schulz work sharded across data-parallel ranks.  [v5prod/v5/optim/muon_shard.py]
Every rank holds the full (all-reduced) gradients and the full momentum, exactly as in plain DDP, so the momentum update is replicated (cheap, elementwise).
Only the orthogonalisation is split: each 2-D Muon matrix is OWNED by one rank, chosen by a greedy largest-first balance of the NS cost 4 m^2 n + 2 m^3 (m <= n).
Each rank runs NS on its own matrices (one stack per shape, the same zeropower_batched / ns_fast call as optim.Muon), then the updates are exchanged with one
all_gather per shape (stacks padded to the largest per-rank count of that shape) and every rank applies every update. Result: the same parameters on every rank,
equal to the unsharded Muon (gate: tests/gates/test_muon_shard_gloo.py, 2 and 3 ranks, gloo, CPU).
Scope: 2-D matrices (dense layers, KAS, KE-gram, indexer) and 3-D routed-expert stacks, sharded by whole experts (each expert matrix [r, c] is one owned item).
Cost per rank: NS FLOPs / world (balanced), plus an all_gather of the update (bf16, the size of all Muon params once per step). Overlap with the backward and
ZeRO-style sharded momentum: design note reviews/x30/X37_muon_shard_design_29Nov.md."""
from __future__ import annotations
from typing import Dict, List, Tuple
import torch
import torch.distributed as dist
from v5.dist import coll   # CRITIQUE3-infra P0.2: every tensor collective through the NCCL device guard
from v5.optim.optim import Muon, zeropower_batched, update_alpha, _native_bf16, guarded_momentum_, guarded_decay_
from v5.optim import ns_fast


def ns_cost(shape) -> float:
    m, n = sorted(shape[-2:]); return 4.0 * m * m * n + 2.0 * m ** 3


def assign_owners(shapes: List[tuple], world: int) -> List[int]:
    """Greedy largest-first: matrix i -> the least-loaded rank. Deterministic (ties by index), so every rank computes the same plan."""
    order = sorted(range(len(shapes)), key=lambda i: (-ns_cost(shapes[i]), i)); load = [0.0] * world; owner = [0] * len(shapes)
    for i in order:
        r = min(range(world), key=lambda k: (load[k], k)); owner[i] = r; load[r] += ns_cost(shapes[i])
    return owner


class ShardedMuon(Muon):
    """optim.Muon (stock or chunked NS) with the 2-D NS work split across the default process group. world 1 = optim.Muon exactly."""
    _GRAPH_OK = False          # X37 port: graph impl only for Muon and ZeroMuon; ShardedMuon, OverlapMuon, ZeroOverlapMuon run eager

    @torch.no_grad()
    def step(self, closure=None):
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        rank = dist.get_rank() if world > 1 else 0
        items = []                                          # (param, nesterov momentum gradient, alpha, group)
        for g in self.param_groups:
            by_shape: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None: continue
                if p.ndim not in (2, 3): raise ValueError(f"Muon parameter must be 2-D or 3-D, got {tuple(p.shape)}")
                st = self.state[p]
                if "buf" not in st: st["buf"] = torch.zeros_like(p.grad)
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                bufs = [self.state[p]["buf"] for p in ps]; grads = [p.grad for p in ps]
                gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                if g["weight_decay"]: guarded_decay_(ps, 1 - g["lr"] * g["weight_decay"])
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                if world == 1:
                    self._apply(ps, gs, shape, alpha, g)     # unsharded: exactly optim.Muon
                elif len(shape) == 3:                         # routed experts [E, r, c]: every expert matrix is its own owned item (a view; the update lands in place)
                    items += [(p[e], gr[e], alpha, g) for p, gr in zip(ps, gs) for e in range(shape[0])]
                else:
                    items += [(p, gr, alpha, g) for p, gr in zip(ps, gs)]
        if not items: return
        owner = assign_owners([tuple(p.shape) for p, _, _, _ in items], world)
        by: Dict[tuple, List[int]] = {}
        for i, (p, _, _, _) in enumerate(items): by.setdefault((tuple(p.shape), p.dtype), []).append(i)
        for (shape, dt), idx in by.items():                 # same iteration order on every rank (dict built in the same order)
            mine = [i for i in idx if owner[i] == rank]
            counts = [sum(1 for i in idx if owner[i] == r) for r in range(world)]; nmax = max(counts)
            g0 = items[idx[0]][3]
            if mine:
                U = self._ns(torch.stack([items[i][1] for i in mine]), g0)
            else:
                U = None
            cd = U.dtype if U is not None else self._ns_dtype(items[idx[0]][1], g0)
            buf = torch.zeros((nmax,) + shape, dtype=cd, device=items[idx[0]][0].device)
            if U is not None: buf[: len(mine)] = U
            if buf.dtype == torch.bfloat16 and dist.get_backend() == "gloo": buf = buf.float()   # gloo transport: bf16 -> fp32 is exact; NCCL sends bf16
            gathered = [torch.empty_like(buf) for _ in range(world)]
            coll.all_gather(gathered, buf)
            pos = [0] * world
            for i in idx:                                    # owner r's k-th matrix of this shape is gathered[r][k]
                r = owner[i]; u = gathered[r][pos[r]]; pos[r] += 1
                p, _, alpha, _ = items[i]; p.add_(u.to(cd).to(p.dtype), alpha=alpha)   # back through the NS dtype: identical to optim.Muon's u.to(p.dtype)

    @staticmethod
    def _ns_dtype(G, g):
        """the dtype optim.zeropower_batched returns (lab rule), so a rank that owns no matrix of a shape still posts a buffer of the right dtype"""
        if g["ns_impl"] != "stock": return ns_fast.resolve_dtype(G, "fp32" if g["ns_dtype"] == "fp32" else None)
        return torch.float32 if (g["ns_dtype"] == "fp32" or not _native_bf16(G)) else torch.bfloat16

    @staticmethod
    def _ns(G, g):
        steps, nsd = g["ns_steps"], g["ns_dtype"]
        if g["ns_impl"] == "stock":
            return zeropower_batched(G, steps, ns_dtype=nsd)
        return ns_fast.zeropower_batched(G, steps, chunk=g["chunk"], dtype=("fp32" if nsd == "fp32" else None))
