"""X37 (the lead 29 Nov): sharded Muon with the momentum update and the owned Newton-Schulz moved into the DDP gradient-reduction callbacks, so NS overlaps the rest of
the backward.  [v5prod/v5/optim/muon_overlap.py]
attach(ddp) registers a DDP comm hook. For each gradient bucket it all-reduces the flat buffer (pre-divided by world, as DDP's default hook averages) and chains a
callback. When the reduced buffer is ready the callback (1) runs the Nesterov momentum update for every Muon parameter in the bucket (replicated on every rank,
as in plain DDP), and (2) runs NS on the matrices of that bucket this rank owns (static greedy plan made at attach time, whole experts for 3-D stacks). step()
then only exchanges the updates (one all_gather per shape, as ShardedMuon) and applies them with the current lr; parameters whose bucket did not fire
(no grad) take the ShardedMuon path. Same maths as optim.Muon: the gate (tests/gates/test_muon_overlap_gloo.py) checks bit-identity on gloo CPU.
On GPU the callbacks run on the stream where the all-reduce completes; a side stream for NS is the next refinement (the CPU gate is stream-free).
CRITIQUE2 H3: the hook writes only CANDIDATE momentum (a copy) and the owned NS; step() commits it, discard_pending() drops it on a skipped step. The Muon matrices are
exempt from gradient clipping (D13: their update is orthogonalised), so the hook's unclipped gradient is the right input. no_sync micro-batches skip the hook (DDP), so
the hook sees the accumulated gradient of the step."""
from __future__ import annotations
from typing import Dict, List
import torch
import torch.distributed as dist
from v5.dist import coll   # CRITIQUE3-infra P0.2: every tensor collective through the NCCL device guard
from v5.optim.muon_shard import ShardedMuon, assign_owners
from v5.optim.optim import guarded_momentum_, guarded_decay_


class OverlapMuon(ShardedMuon):
    def attach(self, ddp):
        self.world = dist.get_world_size(); self.rank = dist.get_rank()
        mats = []                                              # (param, expert index or None, shape)
        for g in self.param_groups:
            for p in g["params"]:
                if p.ndim == 3: mats += [(p, e, tuple(p.shape[1:])) for e in range(p.shape[0])]
                else: mats.append((p, None, tuple(p.shape)))
        own = assign_owners([s for _, _, s in mats], self.world)
        self._owner = {(id(p), e): r for (p, e, _), r in zip(mats, own)}
        self._group = {id(p): g for g in self.param_groups for p in g["params"]}
        self._pre: Dict[int, dict] = {}                        # id(param) -> {"gs": nesterov gradient, "U": {expert or None: NS output}}
        ddp.register_comm_hook(state=self, hook=OverlapMuon._hook)
        return self

    @staticmethod
    def _hook(self, bucket):
        buf = bucket.buffer(); buf.div_(self.world)
        fut = coll.all_reduce(buf, async_op=True).get_future()
        params, grads = bucket.parameters(), bucket.gradients()
        def cb(f):
            with torch.no_grad():
                by: Dict[tuple, list] = {}
                for p, gview in zip(params, grads):
                    g = self._group.get(id(p))
                    if g is None: continue                     # not a Muon parameter (AdamW): untouched
                    st = self.state[p]
                    old = st["buf"] if "buf" in st else torch.zeros_like(p)
                    nb = old.clone(); gs = guarded_momentum_([nb], [gview], g["momentum"], g["nesterov"])[0]   # CRITIQUE2 H3: CANDIDATE momentum (state untouched until step() commits it); idle-expert guard
                    self._pre[id(p)] = {"gs": gs, "buf": nb, "U": {}}
                    for e in (range(p.shape[0]) if p.ndim == 3 else [None]):
                        if self._owner[(id(p), e)] == self.rank:
                            m = gs[e] if e is not None else gs
                            by.setdefault((tuple(m.shape), id(g)), []).append((p, e, m, g))
                for _, lst in by.items():                      # owned NS of this bucket, one stack per shape
                    U = self._ns(torch.stack([m for _, _, m, _ in lst]), lst[0][3])
                    for (p, e, _, _), u in zip(lst, U.unbind(0)): self._pre[id(p)]["U"][e] = u
            return f.value()[0] if isinstance(f.value(), list) else f.value()
        return fut.then(cb)

    def discard_pending(self):
        """CRITIQUE2 H3: a skipped (non-finite) step drops the candidates; momentum stays exactly as before the step."""
        self._pre.clear()

    @torch.no_grad()
    def step(self, closure=None):
        from v5.optim.optim import update_alpha
        world, rank = self.world, self.rank
        items = []                                             # (target view, alpha, owner, U or None, shape, dtype ref, group)
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                pre = self._pre.pop(id(p), None)
                if pre is None:
                    if g["lr"] == 0 and not bool(p.grad.any()) and not self.state.get(p):
                        # DCP initializes fresh slots with zero grads and lr=0 outside DDP.
                        # Match ZeroOverlapMuon: no momentum update or collective is needed.
                        self.state[p]["buf"] = torch.zeros_like(p.grad)
                        continue
                    raise RuntimeError("OverlapMuon: a Muon parameter has a grad but its bucket hook did not run (call through the DDP model)")
                self.state[p]["buf"] = pre["buf"]                     # commit the candidate momentum (the trainer calls step() only after the global finite check)
                if g["weight_decay"]: guarded_decay_([p], 1 - g["lr"] * g["weight_decay"])
                shape = tuple(p.shape)
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                for e in (range(p.shape[0]) if p.ndim == 3 else [None]):
                    tgt = p[e] if e is not None else p; gsm = pre["gs"][e] if e is not None else pre["gs"]
                    items.append((tgt, alpha, self._owner[(id(p), e)], pre["U"].get(e), tuple(tgt.shape), gsm, g))
        by: Dict[tuple, List[int]] = {}
        for i, it in enumerate(items): by.setdefault((it[4], it[0].dtype), []).append(i)
        for (shape, _), idx in by.items():
            counts = [sum(1 for i in idx if items[i][2] == r) for r in range(world)]; nmax = max(counts)
            cd = self._ns_dtype(items[idx[0]][5], items[idx[0]][6])
            buf = torch.zeros((nmax,) + shape, dtype=cd, device=items[idx[0]][0].device)
            k = 0
            for i in idx:
                if items[i][2] == rank: buf[k] = items[i][3]; k += 1
            if buf.dtype == torch.bfloat16 and dist.get_backend() == "gloo": buf = buf.float()
            gathered = [torch.empty_like(buf) for _ in range(world)]; coll.all_gather(gathered, buf)
            pos = [0] * world
            for i in idx:
                r = items[i][2]; u = gathered[r][pos[r]]; pos[r] += 1
                items[i][0].add_(u.to(cd).to(items[i][0].dtype), alpha=items[i][1])
