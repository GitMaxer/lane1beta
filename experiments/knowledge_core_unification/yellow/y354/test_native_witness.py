"""Opt-in physical basal witness: exact, transient, inactive zones absent."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch
from contextlib import ExitStack
import torch
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE, export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


def test_opt_in_basal_witness_is_physical_and_state_neutral():
    control = SparselyGatedCorticalMoE(n_columns=2, neurons_per_column=32, n_in=32,
                                       seed=20, collect_telemetry=True)
    control.top_k_active = 1
    for col in control.columns:
        col.pyr.cfg.stochastic = False
    candidate = deepcopy(control)
    old = None
    for tick, zone in enumerate((0, 1, 0), 1):
        ctx = dict(tick=tick, zone_atp=torch.tensor([.91, .72]),
                   zone_ado=torch.tensor([.12, .35]), ach=.8, ne=.67,
                   da=.9, da_phasic=-.4, p_release=.63, nmda_gain=1.3,
                   histamine=.4, bdnf=.35, is_sleep_tick=False,
                   learning_enabled=False)
        bias = torch.tensor([40., -40.]) if zone == 0 else torch.tensor([-40., 40.])
        xx = torch.full((32,), .1 * tick)
        torch.manual_seed(100 + tick)
        a = control.step(xx, learn=False, organism_context=ctx, routing_bias=bias)
        assert a.zone_event_frames[0].basal_compartment_by_zone is None
        captured = {}
        def observe(cid, original):
            def step(basal, *args, **kwargs):
                captured[cid] = basal.detach().clone()
                return original(basal, *args, **kwargs)
            return step
        candidate.capture_zone_basal_compartment = True
        torch.manual_seed(100 + tick)
        with ExitStack() as stack:
            for cid, col in enumerate(candidate.columns):
                stack.enter_context(patch.object(col.pyr, "step", observe(cid, col.pyr.step)))
            b = candidate.step(xx, learn=False, organism_context=ctx, routing_bias=bias)
        del candidate.capture_zone_basal_compartment
        frame = b.zone_event_frames[0]
        rows = frame.basal_compartment_by_zone
        assert set(rows) == set(frame.active_zone_ids) == set(captured) == {zone}
        assert torch.equal(rows[zone], captured[zone])
        assert rows[zone].dtype == captured[zone].dtype
        assert rows[zone].device == captured[zone].device
        b_without = replace(b, zone_event_frames=(replace(frame, basal_compartment_by_zone=None),))
        assert digest(a) == digest(b_without)
        assert digest(control) == digest(candidate)
        if old is not None:
            previous, snapshot = old
            assert torch.equal(previous, snapshot)
        old = rows[zone], rows[zone].clone()
        before = digest(candidate)
        rows[zone].zero_()
        assert digest(candidate) == before  # output storage cannot alter owner
        old = rows[zone], rows[zone].clone()


if __name__ == '__main__':
    test_opt_in_basal_witness_is_physical_and_state_neutral()
