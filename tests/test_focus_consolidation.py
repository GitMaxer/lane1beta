from dataclasses import replace
from types import SimpleNamespace
import pytest
import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
from ziwago.cognition.language.experience import ActiveExperience
from ziwago.cognition.language.focus_consolidation import (
    PairedEvent, _check_bank, _replay, consolidate_focus,
)
from ziwago.cognition.language.local_projector import LocalProjector


def fixture(stale=False):
    ids = [101,102,103]
    receipts = ActiveExperience(ids)
    samples = []
    for i, (src,dst) in enumerate(((101,102),(102,103),(103,101))):
        uid = f"verified_{i}"
        receipts.observe(uid,(src,dst),observed=[True,True],committed=True)
        pair = tuple(sorted((src,dst)))
        rows = []
        for sign,t,p in ((1,src,dst),(-1,dst,src)):
            x = torch.zeros(2,516)
            x[0,0],x[0,1+i] = .6*sign,.8
            x[1,10] = 1.
            rows.append((x,[t,p],p,pair))
        samples.append(PairedEvent(uid,src,dst,tuple(rows)))
    basis = dict(center=torch.zeros(64,dtype=torch.double),axis=torch.eye(64,dtype=torch.double)[int(stale)],
                 scale=torch.tensor(.6,dtype=torch.double))
    gate = torch.zeros(129,dtype=torch.double)
    gate[-1] = 1
    bank = [row for event in samples for row in event.observations]
    features = _replay(bank,basis,gate)
    model = SimpleNamespace(w_projector=torch.empty(516,len(ids)),token_ids=ids,last_spike_nonzero=True)
    trainer = LocalProjector(516,ids)
    for x,label in zip(features,[t for _,ts,*_ in bank for t in ts],strict=True):
        model.last_features = x
        trainer.observe(model,label)
    trainer.commit(model)
    profile = dict(ids=ids,experience=receipts.state_dict(),architecture_id=SLL.PARTNER_TRACE,
                   cfg={"onset_code":"partner-trace"},W=model.w_projector,
                   statistics=trainer.state_dict(),role_basis=basis,partner_gate=gate)
    return profile,samples


def test_replay_reads_identified_roles_in_either_presentation_order():
    p,events = fixture()
    swapped = [replace(e,observations=e.observations[::-1]) for e in events]
    old = p["W"].clone()
    a,edges = _check_bank(p,swapped)
    assert [row[1][0] for row in a[::2]] == [event.outgoing for event in events]
    assert len(set(edges))==3
    result,diag = consolidate_focus(p,swapped)
    assert result is p and diag["reason"]=="no_observed_gap" and torch.equal(p["W"],old)


def test_verified_recalibration_is_idempotent_and_preserves_receipts():
    p,events = fixture(stale=True)
    old = p["W"].clone()
    result,diag = consolidate_focus(p,events)
    assert diag["accepted"] and diag["lost"]==0 and diag["excluded_edge_signs"]==6
    assert not torch.equal(result["W"],old) and torch.equal(p["W"],old)
    assert result["experience"]==p["experience"]
    assert torch.equal(result["statistics"]["counts"],p["statistics"]["counts"])
    again,diagnosis = consolidate_focus(result,events)
    assert again is result and not diagnosis["accepted"]


@pytest.mark.parametrize("reason",["incomplete","duplicate","unknown","wrong_peer","wrong_weight","wrong_count","partial"])
def test_failed_replay_is_transactional(reason):
    p,events = fixture()
    if reason=="incomplete":
        events.pop()
    elif reason=="duplicate":
        events[-1]=events[0]
    elif reason=="unknown":
        events[0]=replace(events[0],uid="unverified")
    elif reason=="wrong_peer":
        events[0]=replace(events[0],incoming=103)
    elif reason=="wrong_weight":
        p["W"][0,0] += 1
    elif reason=="wrong_count":
        p["statistics"]["counts"][0] += 1
    else:
        events[0].observations[0][0][1].zero_()
    before = p["W"].clone()
    with pytest.raises(ValueError):
        consolidate_focus(p,events)
    assert torch.equal(p["W"],before)
