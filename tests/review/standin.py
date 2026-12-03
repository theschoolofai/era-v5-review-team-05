"""A stand-in model whose parameter NAMES and SHAPES follow V5's naming, one name per rule in v5/optim/groups.py classify().

The review repo ships no model, so this builds an nn.Module tree from dotted names. EXPECTED maps each name to the group classify() should give it.
"""
import torch
from torch import nn

E, D, H, K = 4, 16, 32, 4          # experts, width, expert hidden, conv kernel

# (dotted name, shape, expected group)
SPEC = [
    ("blocks.0.attn.q.weight", (D, D), "muon"),                        # any other 2-D matrix
    ("blocks.0.attn.q.bias", (D,), "adamw_nodecay"),                   # 1-D
    ("blocks.0.norm.weight", (D,), "adamw_nodecay"),                   # 1-D gain
    ("blocks.0.lam", (), "adamw_nodecay"),                             # 0-D scalar
    ("blocks.0.moe.W_gate", (E, D, H), "muon_experts"),                # 3-D expert stacks
    ("blocks.0.moe.W_up", (E, D, H), "muon_experts"),
    ("blocks.0.moe.W_down", (E, H, D), "muon_experts"),
    ("blocks.0.moe.router.gate.weight", (E, D), "adamw_gates"),        # D11 gates (2-D, but AdamW)
    ("blocks.0.attn.gk_proj.weight", (2, D), "adamw_gates"),
    ("blocks.0.attn.b_proj.weight", (2, D), "adamw_gates"),
    ("memory_gate_proj.weight", (1, D), "adamw_gates"),
    ("blocks.0.idx.W_Iq.weight", (D, D), "muon_indexer"),              # GSA indexer
    ("blocks.0.idx.W_Ik.weight", (D, D), "muon_indexer"),
    ("blocks.0.idx.W_Iw.weight", (2, D), "adamw_indexer"),
    ("blocks.0.idx.gate_bias", (2,), "adamw_indexer"),
    ("blocks.0.idx.kl_log_scale", (), "adamw_indexer"),
    ("kegram.W", (D, D), "muon"),                                      # D07 KE-gram
    ("kegram.Wk.weight", (D, D), "muon"),
    ("kegram.Cproj.weight", (D, D), "muon"),
    ("kegram.G", (2, D, D), "adamw_nodecay"),
    ("kegram.Phi", (2, 4, 4), "adamw_nodecay"),
    ("kegram.s", (D,), "adamw_nodecay"),
    ("kegram.U.weight", (8, D), "adamw"),
    ("blocks.0.mhc.coeffs.phi_a", (4, 4), "adamw_mhc"),               # D03 (a 2-D matrix, but AdamW)
    ("blocks.0.mhc.coeffs.b_a", (4,), "adamw_mhc"),
    ("blocks.0.dn.conv.weight", (D, 1, K), "adamw"),                   # 3-D depthwise conv
]
EXPECTED = {n: g for n, _, g in SPEC}


def put(root: nn.Module, dotted: str, p: nn.Parameter) -> None:
    *path, last = dotted.split(".")
    m = root
    for part in path:
        if not hasattr(m, part):
            m.add_module(part, nn.Module())
        m = getattr(m, part)
    m.register_parameter(last, p)


def build(spec=SPEC, seed=0) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    root = nn.Module()
    for name, shape, _ in spec:
        put(root, name, nn.Parameter(torch.randn(shape, generator=g) * 0.1))
    return root
