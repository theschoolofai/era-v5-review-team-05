"""V5 optimizer parameter groups: every parameter in exactly one group.  [v5prod/v5/optim/groups.py]

DECISIONS (the lead section F item 8, D03, D07, R03 M3, R09 note):
  * Hybrid Muon is decided: a plain 2-D matrix is Muon, including the KAS input projection and the KAS head matrices (W_out, tok_c, tok_u). AdamW takes the 1-D group (RMSNorm gains,
    per-length beta, unigram prior, DeltaNet conv, gate scalars, biases, A_log, D, dt_bias, lambda_r_raw, LayerNorm of the memory) and the named exceptions below. No SGD, no frozen tensors.
  * D11: .router.gate.weight, .gk_proj.weight, .b_proj.weight, and memory_gate_proj.weight are 2-D and go to adamw_gates, with no weight decay. They are not in the Muon group.
  * D03: ALL mHC coefficient parameters (coeffs.*: phi_*, b_*, alpha_*, the coefficient RMS gain) go to AdamW with eps 1e-8, an explicit exception: with equal streams their gradients are
    ~1e-10 and Muon would turn that noise into full-size updates (and would set every singular value of the 4- and 16-wide phi matrices to 1).
  * R03 M3: the 3-D routed-expert tensors W_gate, W_up [E,d,h] and W_down [E,h,d] are Muon with the batch dimension: the optimizer must orthogonalise each expert matrix separately
    (batched Newton-Schulz over dim 0). Group flag batched=True. Gate: one step on [E,d,h] equals E separate 2-D steps (optim.py gate, not here).
  * D07: KE-gram W and Wk (and the hash projection) Muon; G [n,256,256], Phi [n,32,32], s and the hash table U AdamW (near-identity codebooks: a Muon step resets singular values to 1).
  * GSA indexer: W_Iq and W_Ik are muon_indexer (lr x10). W_Iw is adamw_indexer (lr x10), not Muon. gate_bias and kl_log_scale are adamw_indexer too.
  * 3-D depthwise conv weights [dim, 1, K] (DeltaNet short convolution) are not matrices to orthogonalise: AdamW, with decay.
GROUP LIST: muon, muon_experts (batched 3-D), muon_indexer (W_Iq, W_Ik, lr x10), adamw, adamw_nodecay (1-D, and kegram G, Phi, s), adamw_mhc (coeffs.*, eps 1e-8, no decay), adamw_indexer (W_Iw, gate_bias, kl_log_scale, lr x10, no decay), adamw_gates (the D11 gates, no decay).
The counts that used to sit here came from test_model.py, which is not in this folder. Weight decay is a flag on the group: Muon groups and adamw decay; adamw_nodecay, adamw_mhc, adamw_indexer, and adamw_gates do not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import nn


@dataclass
class Group:
    name: str
    optimizer: str                      # "muon" | "adamw"
    lr_mult: float = 1.0
    eps: Optional[float] = None         # adamw only; None = optimizer default
    batched: bool = False               # muon only: orthogonalise along dim 0 separately
    weight_decay: bool = True
    params: List[tuple] = field(default_factory=list)   # (name, parameter)


def classify(name: str, p: torch.Tensor) -> str:
    if ".coeffs." in name:
        return "adamw_mhc"
    # D11 (the lead 29 Nov, red-team H9, same reasoning as D03): small-output GATE matrices whose init was chosen on purpose go to AdamW without decay. Muon sets every singular
    # value of the update to lr whatever the gradient: at peak lr the router gate (init std 0.05/sqrt(d)) would move about 40% per step, gk_proj/b_proj (published decay init) about 16%,
    # so the chosen init distributions would be gone within the warmup. memory_gate_proj [1, d] is a gate of the same kind. W_Iw stays in the indexer group (lr x10) but on AdamW.
    if name.endswith((".router.gate.weight", ".gk_proj.weight", ".b_proj.weight")) or name == "memory_gate_proj.weight":
        return "adamw_gates"
    if name.endswith(".W_Iw.weight"):
        return "adamw_indexer"
    if name.startswith("kegram."):
        last = name.split(".", 1)[1]
        if last in ("G", "Phi", "s"):
            return "adamw_nodecay"                       # red-team M7: s is a gain (ones), G/Phi near-identity codebooks: no decay toward zero
        if last.startswith("U."):
            return "adamw"
        return "muon"                                    # W, Wk.weight, Cproj.weight
    if name.endswith((".W_Iq.weight", ".W_Ik.weight")):
        return "muon_indexer"
    if name.endswith(".gate_bias") or name.endswith(".kl_log_scale"):     # CRITIQUE2 M1: the KL temperature joins the indexer bias (AdamW, lr x10)
        return "adamw_indexer"
    if name.endswith((".W_gate", ".W_up", ".W_down")) and p.ndim == 3:
        return "muon_experts"
    if p.ndim == 2:
        return "muon"
    if p.ndim <= 1 or (p.ndim == 3 and name.endswith("conv.weight")):
        return "adamw_nodecay" if p.ndim <= 1 else "adamw"
    raise ValueError(f"unclassified parameter {name} with shape {tuple(p.shape)}")


def build_groups(model: nn.Module, indexer_lr_mult: float = 10.0) -> Dict[str, Group]:
    groups = {
        "muon": Group("muon", "muon"),
        "muon_experts": Group("muon_experts", "muon", batched=True),
        "muon_indexer": Group("muon_indexer", "muon", lr_mult=indexer_lr_mult),
        "adamw": Group("adamw", "adamw"),
        "adamw_nodecay": Group("adamw_nodecay", "adamw", weight_decay=False),
        "adamw_mhc": Group("adamw_mhc", "adamw", eps=1e-8, weight_decay=False),
        "adamw_indexer": Group("adamw_indexer", "adamw", lr_mult=indexer_lr_mult, weight_decay=False),
        "adamw_gates": Group("adamw_gates", "adamw", weight_decay=False),
    }
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            raise ValueError(f"frozen parameter {name}: V5 has no frozen tensors")
        if id(p) in seen:
            continue                                     # tied parameter: counted once
        seen.add(id(p))
        groups[classify(name, p)].params.append((name, p))
    return groups


def check_partition(model: nn.Module, groups: Dict[str, Group]) -> None:
    all_ids = [id(p) for _, p in model.named_parameters()]
    assigned = [id(p) for g in groups.values() for _, p in g.params]
    if sorted(set(all_ids)) != sorted(assigned) or len(assigned) != len(set(assigned)):
        raise AssertionError("parameters are not in exactly one group")
