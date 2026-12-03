"""A1. Group coverage: every parameter in exactly one group, and the right one (v5/optim/groups.py)."""
import pytest
import torch

from v5.optim.groups import build_groups, check_partition, classify
from v5.optim.optim import build_optimizers

import standin

ALL_GROUPS = {"muon", "muon_experts", "muon_indexer", "adamw", "adamw_nodecay", "adamw_mhc", "adamw_indexer", "adamw_gates"}
CFG = dict(muon_lr=0.02, adamw_lr=1e-3, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.1, muon_wd=0.01)


def test_every_name_lands_in_its_expected_group_and_all_8_are_reached():
    model = standin.build()
    groups = build_groups(model)
    got = {n: g.name for g in groups.values() for n, _ in g.params}
    assert got == standin.EXPECTED
    assert {g.name for g in groups.values() if g.params} == ALL_GROUPS


def test_partition_holds_and_catches_a_missing_or_doubled_parameter():
    model = standin.build()
    groups = build_groups(model)
    check_partition(model, groups)                                   # passes
    removed = groups["muon"].params.pop()
    with pytest.raises(AssertionError):
        check_partition(model, groups)                               # one missing
    groups["muon"].params.append(removed)
    groups["adamw"].params.append(removed)
    with pytest.raises(AssertionError):
        check_partition(model, groups)                               # one doubled


def test_group_settings():
    g = build_groups(standin.build())
    assert g["muon_experts"].batched and g["muon_experts"].optimizer == "muon"
    assert g["muon_indexer"].lr_mult == 10.0 and g["adamw_indexer"].lr_mult == 10.0
    assert g["adamw_mhc"].eps == 1e-8 and not g["adamw_mhc"].weight_decay
    for name in ("adamw_nodecay", "adamw_mhc", "adamw_indexer", "adamw_gates"):
        assert not g[name].weight_decay, name
    for name in ("muon", "muon_experts", "muon_indexer", "adamw"):
        assert g[name].weight_decay, name


def test_build_optimizers_carries_each_group_with_its_lr_decay_and_eps():
    opt = build_optimizers(build_groups(standin.build()), CFG)
    pg = {p["name"]: p for p in opt.param_groups}
    assert set(pg) == ALL_GROUPS
    assert pg["muon"]["lr"] == 0.02 and pg["muon_indexer"]["lr"] == pytest.approx(0.2)
    assert pg["adamw"]["lr"] == 1e-3 and pg["adamw_indexer"]["lr"] == pytest.approx(1e-2)
    assert pg["muon"]["weight_decay"] == 0.01 and pg["adamw"]["weight_decay"] == 0.1
    assert pg["adamw_gates"]["weight_decay"] == 0.0 and pg["adamw_nodecay"]["weight_decay"] == 0.0
    assert pg["adamw_mhc"]["eps"] == 1e-8 and pg["adamw"]["eps"] == 1e-10
    assert pg["muon_experts"]["in_out"] is True and pg["muon"]["in_out"] is False
    names = dict(opt.named)
    assert {p["name"] for p in names["muon"].param_groups} == {"muon", "muon_experts", "muon_indexer"}


def test_a_frozen_parameter_is_refused():
    model = standin.build()
    getattr(model.blocks, "0").norm.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="frozen"):
        build_groups(model)


def test_a_tied_parameter_is_counted_once():
    model = standin.build()
    shared = model.kegram.W
    standin.put(model, "head.weight", shared)                        # the same tensor under a second name
    groups = build_groups(model)
    assigned = [id(p) for g in groups.values() for _, p in g.params]
    assert assigned.count(id(shared)) == 1
    check_partition(model, groups)


@pytest.mark.parametrize("name,shape", [("blocks.0.weird", (2, 2, 2, 2)), ("blocks.0.attn.rel", (2, 4, 4)), ("blocks.0.moe.W_gate", (4, 16, 32, 2))])
def test_an_unknown_shape_raises(name, shape):
    with pytest.raises(ValueError, match="unclassified"):
        classify(name, torch.zeros(shape))


def test_rule_order_W_Iw_is_adamw_indexer_and_coeffs_beats_2d():
    assert classify("blocks.3.idx.W_Iw.weight", torch.zeros(2, 16)) == "adamw_indexer"
    assert classify("blocks.3.mhc.coeffs.phi_a", torch.zeros(4, 4)) == "adamw_mhc"
    assert classify("blocks.3.moe.router.gate.weight", torch.zeros(4, 16)) == "adamw_gates"
    assert classify("blocks.3.moe.W_gate", torch.zeros(16, 32)) == "muon"     # a 2-D W_gate (dense MLP) is plain Muon, not experts
