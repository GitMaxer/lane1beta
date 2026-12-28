"""Actual native CA3 writer and gap sequence-only link checks."""
import copy
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_gap import GapPolicy,gap_owner_sha,gap_link_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase45 import plan


def test_actual_gap_bridge_with_reset_and_outside_window():
    h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=128,n_ca3=128,ca3_steps=6),seed=7)
    _,events=plan(7,trajectories=3,steps=2,width=64)
    schedule=tuple((learn,t,o,data_sha256(torch.from_numpy(x))) for learn,t,o,x in events)
    source=runtime_source_sha256()
    def arm(policy):
        c=copy.deepcopy(h)
        with gap_link_trial(c,policy=policy,schedule=schedule,source_sha256=source,anchor_sha256=gap_owner_sha(c),disposable=True) as rows:
            for learn,_,_,x in events:
                if learn:c.reset_ca3_sequence()
                c.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=learn)
        assert c.tick_n==len(events)
        return c,rows
    a,none=arm(GapPolicy("none"));b,linked=arm(GapPolicy("decay"));c,blocked=arm(GapPolicy("decay",max_gap=1))
    assert not any(r["sequence_write"] for r in none+blocked) and sum(r["sequence_write"] for r in linked)==3
    assert torch.equal(a.w_ca3,b.w_ca3) and torch.equal(a.w_ca3,c.w_ca3)
    assert torch.equal(a.w_ca3_seq,c.w_ca3_seq) and not torch.equal(a.w_ca3_seq,b.w_ca3_seq)
    assert all(r["source"]["trajectory"]==r["trajectory"] for r in linked if r["sequence_write"])


def test_wrong_actual_gap_input_fails_before_tick():
    c=Hippocampus(HippocampusCfg(n_ec=64,n_dg=128,n_ca3=128,ca3_steps=6),seed=7)
    x=torch.randn(64);before=gap_owner_sha(c)
    plan=((True,"path",0,data_sha256(x)),)
    with pytest.raises(ValueError):
        with gap_link_trial(c,policy=GapPolicy(),schedule=plan,source_sha256=runtime_source_sha256(),anchor_sha256=before,disposable=True):
            c.step(x+1.,ach=.8,adenosine=0.,learn=True)
    assert gap_owner_sha(c)==before
