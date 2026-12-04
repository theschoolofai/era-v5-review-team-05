"""X38.3 (CRITIQUE2 item 11, the lead 30 Nov): ZeRO-1 for v5prod, aligned with ShardedMuon.  [v5prod/v5/optim/muon_zero.py]
Plan: reviews/x30/X38_zero1_ep_plan_30Nov.md section 3. New file, no V4 source.

ZeroMuon (subclass of ShardedMuon): the same owner plan (assign_owners over the same item list: every 2-D matrix, every expert matrix of a 3-D stack), the same NS stacks
and the same bf16/fp32 update all_gather. The ONLY change: the momentum of an item lives on its owner alone (state[p]["buf"] for a 2-D matrix, state[p]["bufs"][e] for
expert e of a 3-D stack), so Muon state per rank is ~1/world. Grads are still all-reduced (ZeRO-1, not ZeRO-2). Weight decay is elementwise on every replica.
Parameters marked _ep_local (v5/dist/ep.py) are rank-local experts: their momentum and NS stay local (no all_gather), exactly optim.Muon on the local stack.
Gate: tests/gates/test_x38_zero1_gloo.py, bit-identical to ShardedMuon (params every step, momentum on the owner) with clip, accumulation and a skipped step.
ZeroAdamW (subclass of torch.optim.AdamW): every parameter has one owner (greedy largest-first by numel, deterministic, the assign_owners rule). step() runs the
stock AdamW update on the owner's parameters only (same hyperparameters per group; param_groups keep their names, so LRPeaks.apply works unchanged), then every
rank's parameters are broadcast from their owner as one flat buffer per owner and dtype. exp_avg / exp_avg_sq exist only on the owner.
State dicts: each rank holds its own shard (same world restores as is; X38.4 writes the logical layout for another world)."""
from __future__ import annotations
from typing import Dict, List
import torch
import torch.distributed as dist
from v5.dist import coll   # CRITIQUE3-infra P0.2: every tensor collective through the NCCL device guard
from v5.optim.muon_shard import ShardedMuon, assign_owners
from v5.optim.optim import update_alpha, zeropower_batched, guarded_momentum_, guarded_decay_


def _world_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()
    return 1, 0


class ZeroMuon(ShardedMuon):
    _GRAPH_OK = True           # X37 port: owner momentum + owned NS graph-captured; the all_gather and the adds stay eager

    @torch.no_grad()
    def step(self, closure=None):
        if not self._gc_active():
            return self._step_eager()
        if any(g["ns_impl"] != "stock" for g in self.param_groups):
            self._gc_note("ns_impl chunked: not graph-split"); return self._step_eager()
        world, rank = _world_rank()
        view = lambda t, e: t if e is None else t[e]
        gsh, items = [], []
        for g in self.param_groups:
            by_shape: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None: continue
                if p.ndim not in (2, 3): raise ValueError(f"Muon parameter must be 2-D or 3-D, got {tuple(p.shape)}")
                # Mark initialized ranks even when this parameter has no owned slots.
                # DCP otherwise performs a dummy collective step on empty ranks only.
                self.state.setdefault(p, {})
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                loc = [p for p in ps if world == 1 or getattr(p, "_ep_local", False)]
                for p in loc: self.state[p].setdefault("buf", torch.zeros_like(p.grad))
                gsh.append((g, shape, ps, alpha, loc))
                for p in ps:
                    if world == 1 or getattr(p, "_ep_local", False): continue
                    if len(shape) == 3: items += [(p, e, alpha, g) for e in range(shape[0])]
                    else: items.append((p, None, alpha, g))
        if not gsh: return
        plan = self.owner_plan(world) if items else {}
        owner = [plan[(id(p), e)] for p, e, _, _ in items]
        by: Dict[tuple, List[int]] = {}
        for i, (p, e, _, _) in enumerate(items): by.setdefault((tuple(view(p, e).shape), p.dtype), []).append(i)
        gi = []
        for (shape, dt), idx in by.items():
            mine = [i for i in idx if owner[i] == rank]
            for i in mine:
                p, e, _, _ = items[i]; st = self.state[p]; gr = view(p.grad, e)
                if e is None: st.setdefault("buf", torch.zeros_like(gr))
                else: st.setdefault("bufs", {}).setdefault(e, torch.zeros_like(gr))
            gi.append((shape, dt, idx, mine))
        mbuf = lambda p, e: self.state[p]["buf"] if e is None else self.state[p]["bufs"][e]

        def compute():                                   # the eager step's momentum + NS kernels, in its order
            out = []
            for g, shape, ps, alpha, loc in gsh:
                if not loc: continue
                bufs = [self.state[p]["buf"] for p in loc]; grads = [p.grad for p in loc]
                gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                if len(shape) == 3: out += [zeropower_batched(gr, g["ns_steps"], ns_dtype=g["ns_dtype"]) for gr in gs]
                else: out.append(zeropower_batched(torch.stack(gs), g["ns_steps"], ns_dtype=g["ns_dtype"]))
            for shape, dt, idx, mine in gi:
                if not mine: continue
                gs = []
                for i in mine:
                    p, e, _, g = items[i]; buf = mbuf(p, e); gr = view(p.grad, e)
                    gs += guarded_momentum_([buf], [gr], g["momentum"], g["nesterov"])   # idle-expert guard
                out.append(self._ns(torch.stack(gs), items[idx[0]][3]))
            return out
        inputs = [t for _, _, _, _, loc in gsh for p in loc for t in (p.grad, self.state[p]["buf"])]
        inputs += [t for _, _, _, mine in gi for i in mine for t in (items[i][0].grad, mbuf(items[i][0], items[i][1]))]
        dev = gsh[0][2][0].device
        Us = self._gc_run(compute, inputs, dev) if inputs else []
        k = 0
        for g, shape, ps, alpha, loc in gsh:             # eager: weight decay, then the local adds (as optim.Muon._apply, stock)
            if g["weight_decay"]: guarded_decay_(ps, 1 - g["lr"] * g["weight_decay"])
            if not loc: continue
            if len(shape) == 3:
                for p in loc: p.add_(Us[k].to(p.dtype), alpha=alpha); k += 1
            else:
                U = Us[k]; k += 1; torch._foreach_add_(loc, [u.to(p.dtype) for u, p in zip(U.unbind(0), loc)], alpha=alpha)
        for shape, dt, idx, mine in gi:                  # eager: pad, all_gather, every rank applies every update (as the eager step)
            counts = [sum(1 for i in idx if owner[i] == r) for r in range(world)]; nmax = max(counts)
            g0 = items[idx[0]][3]
            U = None
            if mine: U = Us[k]; k += 1
            cd = U.dtype if U is not None else self._ns_dtype(view(items[idx[0]][0].grad, items[idx[0]][1]), g0)
            buf = torch.zeros((nmax,) + shape, dtype=cd, device=items[idx[0]][0].device)
            if U is not None: buf[: len(mine)] = U
            if buf.dtype == torch.bfloat16 and dist.get_backend() == "gloo": buf = buf.float()
            gathered = [torch.empty_like(buf) for _ in range(world)]
            coll.all_gather(gathered, buf)
            pos = [0] * world
            for i in idx:
                r = owner[i]; u = gathered[r][pos[r]]; pos[r] += 1
                p, e, alpha, _ = items[i]; view(p, e).add_(u.to(cd).to(p.dtype), alpha=alpha)

    @torch.no_grad()
    def _step_eager(self, closure=None):
        world, rank = _world_rank()
        items = []                                          # (param, expert index or None, alpha, group): the same list and order as ShardedMuon
        for g in self.param_groups:
            by_shape: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None: continue
                if p.ndim not in (2, 3): raise ValueError(f"Muon parameter must be 2-D or 3-D, got {tuple(p.shape)}")
                # Mark initialized ranks even when this parameter has no owned slots.
                # DCP otherwise performs a dummy collective step on empty ranks only.
                self.state.setdefault(p, {})
                by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
            for (shape, _), ps in by_shape.items():
                if g["weight_decay"]: guarded_decay_(ps, 1 - g["lr"] * g["weight_decay"])
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                loc = [p for p in ps if world == 1 or getattr(p, "_ep_local", False)]
                if loc:                                        # world 1 or EP-local experts: plain optim.Muon on the local tensors
                    bufs = [self.state[p].setdefault("buf", torch.zeros_like(p.grad)) for p in loc]; grads = [p.grad for p in loc]
                    gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                    self._apply(loc, gs, shape, alpha, g)
                for p in ps:
                    if world == 1 or getattr(p, "_ep_local", False): continue
                    if len(shape) == 3: items += [(p, e, alpha, g) for e in range(shape[0])]
                    else: items.append((p, None, alpha, g))
        if not items: return
        view = lambda t, e: t if e is None else t[e]
        plan = self.owner_plan(world)                        # STATIC: over every item of every group (X38.4: a restore must know the owners without a step)
        owner = [plan[(id(p), e)] for p, e, _, _ in items]
        by: Dict[tuple, List[int]] = {}
        for i, (p, e, _, _) in enumerate(items): by.setdefault((tuple(view(p, e).shape), p.dtype), []).append(i)
        for (shape, dt), idx in by.items():
            mine = [i for i in idx if owner[i] == rank]
            counts = [sum(1 for i in idx if owner[i] == r) for r in range(world)]; nmax = max(counts)
            g0 = items[idx[0]][3]
            gs = []
            for i in mine:                                   # owner-only momentum (ZeRO-1)
                p, e, _, g = items[i]; st = self.state[p]; gr = view(p.grad, e)
                if e is None: buf = st.setdefault("buf", torch.zeros_like(gr))
                else: buf = st.setdefault("bufs", {}).setdefault(e, torch.zeros_like(gr))
                gs += guarded_momentum_([buf], [gr], g["momentum"], g["nesterov"])   # idle-expert guard
            U = self._ns(torch.stack(gs), g0) if gs else None
            cd = U.dtype if U is not None else self._ns_dtype(view(items[idx[0]][0].grad, items[idx[0]][1]), g0)
            buf = torch.zeros((nmax,) + shape, dtype=cd, device=items[idx[0]][0].device)
            if U is not None: buf[: len(mine)] = U
            if buf.dtype == torch.bfloat16 and dist.get_backend() == "gloo": buf = buf.float()
            gathered = [torch.empty_like(buf) for _ in range(world)]
            coll.all_gather(gathered, buf)
            pos = [0] * world
            for i in idx:
                r = owner[i]; u = gathered[r][pos[r]]; pos[r] += 1
                p, e, alpha, _ = items[i]; view(p, e).add_(u.to(cd).to(p.dtype), alpha=alpha)

    def owner_plan(self, world: int) -> Dict[tuple, int]:
        """{(id(param), expert index or None): owner rank} over ALL items (2-D matrices, each expert of a 3-D stack; EP-local params excluded), the
        ShardedMuon greedy rule. Built once: the owners never move during a run, whatever has a gradient in a step. Equal to ShardedMuon's plan
        whenever every Muon parameter has a gradient (gate test_x38_zero1_gloo)."""
        if getattr(self, "_plan", None) is None or self._plan_world != world:
            allitems = []
            for g in self.param_groups:
                by_shape: Dict[tuple, list] = {}
                for p in g["params"]:
                    if getattr(p, "_ep_local", False): continue
                    by_shape.setdefault((tuple(p.shape), p.dtype), []).append(p)
                for (shape, _), ps in by_shape.items():
                    for p in ps:
                        allitems += [(p, e) for e in range(shape[0])] if len(shape) == 3 else [(p, None)]
            own = assign_owners([tuple(p.shape[1:]) if e is not None else tuple(p.shape) for p, e in allitems], world)
            self._plan = {(id(p), e): r for (p, e), r in zip(allitems, own)}; self._plan_world = world
        return self._plan

    def state_bytes(self) -> int:
        n = 0
        for st in self.state.values():
            if "buf" in st: n += st["buf"].numel() * st["buf"].element_size()
            for b in st.get("bufs", {}).values(): n += b.numel() * b.element_size()
        return n


def numel_owners(params: List[torch.Tensor], world: int) -> List[int]:
    order = sorted(range(len(params)), key=lambda i: (-params[i].numel(), i)); load = [0] * world; owner = [0] * len(params)
    for i in order:
        r = min(range(world), key=lambda k: (load[k], k)); owner[i] = r; load[r] += params[i].numel()
    return owner


class ZeroAdamW(torch.optim.AdamW):
    def __init__(self, params, **kw):
        super().__init__(params, **kw)
        world, rank = _world_rank(); self._world, self._rank = world, rank
        allp = [p for g in self.param_groups for p in g["params"]]
        own = numel_owners(allp, world); self._owner = {id(p): r for p, r in zip(allp, own)}
        self._by_owner = [[p for p in allp if self._owner[id(p)] == r] for r in range(world)]

    @torch.no_grad()
    def step(self, closure=None):
        if self._world == 1:
            return super().step(closure)
        full = [g["params"] for g in self.param_groups]
        try:
            for g in self.param_groups:
                g["params"] = [p for p in g["params"] if self._owner[id(p)] == self._rank]
            super().step(closure)
        finally:
            for g, ps in zip(self.param_groups, full): g["params"] = ps
        for r, ps in enumerate(self._by_owner):           # owner -> everyone, one flat buffer per owner and dtype
            by_dt: Dict[torch.dtype, list] = {}
            for p in ps:
                # Empty metadata keeps DCP initialization symmetric; tensors stay owned.
                if p.grad is not None: self.state.setdefault(p, {})
                by_dt.setdefault(p.dtype, []).append(p)
            for dt, qs in by_dt.items():
                flat = torch.cat([q.detach().reshape(-1) for q in qs]) if r == self._rank else torch.empty(sum(q.numel() for q in qs), dtype=dt, device=qs[0].device)
                coll.broadcast(flat, src=r)
                if r != self._rank:
                    off = 0
                    for q in qs: q.copy_(flat[off:off + q.numel()].view_as(q)); off += q.numel()

    def state_bytes(self) -> int:
        return sum(v.numel() * v.element_size() for st in self.state.values() for k, v in st.items() if torch.is_tensor(v) and k != "step")


from v5.optim.muon_overlap import OverlapMuon


class ZeroOverlapMuon(OverlapMuon):
    """X38.3b: OverlapMuon (momentum + owned NS in the DDP comm hook, CRITIQUE2 H3 candidates) with ZeRO-1 state: the hook computes the CANDIDATE momentum only for
    the items this rank owns (OverlapMuon's static plan from attach), step() commits only those, discard_pending() drops them. State layout as ZeroMuon (buf for a
    2-D matrix, bufs[e] for expert e of a 3-D stack), so v5/dist/ckpt_view.LogicalView handles it unchanged. EP-local experts are ignored by DDP (no hook sees their
    grads): step() runs plain Muon on them locally. Gate: tests/gates/test_x38_zero1_gloo.py, bit-identical to OverlapMuon (params, owner momentum)."""
    def attach(self, ddp):
        self.world = dist.get_world_size(); self.rank = dist.get_rank()
        mats = []
        for g in self.param_groups:
            for p in g["params"]:
                if getattr(p, "_ep_local", False): continue
                if p.ndim == 3: mats += [(p, e, tuple(p.shape[1:])) for e in range(p.shape[0])]
                else: mats.append((p, None, tuple(p.shape)))
        own = assign_owners([s for _, _, s in mats], self.world)
        self._owner = {(id(p), e): r for (p, e, _), r in zip(mats, own)}
        self._group = {id(p): g for g in self.param_groups for p in g["params"] if not getattr(p, "_ep_local", False)}
        self._pre = {}
        ddp.register_comm_hook(state=self, hook=ZeroOverlapMuon._hook)
        return self

    def owner_plan(self, world: int):
        return self._owner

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
                    if g is None: continue
                    st = self.state[p]; pre = {"bufs": {}, "U": {}, "ref": gview}
                    for e in (range(p.shape[0]) if p.ndim == 3 else [None]):
                        if self._owner[(id(p), e)] != self.rank: continue
                        gr = gview[e] if e is not None else gview
                        old = (st["buf"] if e is None else st.get("bufs", {}).get(e)) if st else None
                        nb = old.clone() if old is not None else torch.zeros_like(gr)
                        m = guarded_momentum_([nb], [gr], g["momentum"], g["nesterov"])[0]   # candidate (H3), owner only (ZeRO-1); idle-expert guard
                        pre["bufs"][e] = nb
                        by.setdefault((tuple(m.shape), id(g)), []).append((p, e, m, g))
                    self._pre[id(p)] = pre
                for _, lst in by.items():
                    U = self._ns(torch.stack([m for _, _, m, _ in lst]), lst[0][3])
                    for (p, e, _, _), u in zip(lst, U.unbind(0)): self._pre[id(p)]["U"][e] = u
            return f.value()[0] if isinstance(f.value(), list) else f.value()
        return fut.then(cb)

    @torch.no_grad()
    def step(self, closure=None):
        world, rank = self.world, self.rank
        items = []
        for g in self.param_groups:
            loc_by: Dict[tuple, list] = {}
            for p in g["params"]:
                if p.grad is None: continue
                if getattr(p, "_ep_local", False):
                    loc_by.setdefault((tuple(p.shape), p.dtype), []).append(p); continue
                pre = self._pre.pop(id(p), None)
                if pre is None:
                    if (g["lr"] == 0 if not torch.is_tensor(g["lr"]) else bool(g["lr"] == 0)) and not bool(p.grad.any()):
                        # DCP get_state_dict on a fresh optimizer (_init_optim_state: zero grads, lr 0, step() outside DDP; run.py dry-run restore 30 Nov): allocate the
                        # owned momentum slots as zeros, no update and no collective (every rank takes this path for every parameter).
                        st = self.state[p]
                        for e in (range(p.shape[0]) if p.ndim == 3 else [None]):
                            if self._owner[(id(p), e)] != rank: continue
                            if e is None: st["buf"] = torch.zeros_like(p.grad)
                            else: st.setdefault("bufs", {})[e] = torch.zeros_like(p.grad[e])
                        continue
                    raise RuntimeError("ZeroOverlapMuon: a Muon parameter has a grad but its bucket hook did not run (call through the DDP model)")
                st = self.state[p]
                for e, nb in pre["bufs"].items():                               # commit the owned candidates
                    if e is None: st["buf"] = nb
                    else: st.setdefault("bufs", {})[e] = nb
                if g["weight_decay"]: guarded_decay_([p], 1 - g["lr"] * g["weight_decay"])
                shape = tuple(p.shape)
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                for e in (range(p.shape[0]) if p.ndim == 3 else [None]):
                    tgt = p[e] if e is not None else p; ref = pre["ref"][e] if e is not None else pre["ref"]
                    items.append((tgt, alpha, self._owner[(id(p), e)], pre["U"].get(e), tuple(tgt.shape), ref, g))
            for (shape, _), loc in loc_by.items():                              # EP-local experts: plain optim.Muon on the local stack
                if g["weight_decay"]: guarded_decay_(loc, 1 - g["lr"] * g["weight_decay"])
                rows, cols = (shape[-1], shape[-2]) if g.get("in_out", False) else (shape[-2], shape[-1])
                alpha = update_alpha(g["lr"], rows, cols, g["scale_rule"])
                bufs = [self.state[p].setdefault("buf", torch.zeros_like(p.grad)) for p in loc]; grads = [p.grad for p in loc]
                gs = guarded_momentum_(bufs, grads, g["momentum"], g["nesterov"])   # idle-expert guard
                self._apply(loc, gs, shape, alpha, g)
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

    state_bytes = ZeroMuon.state_bytes
