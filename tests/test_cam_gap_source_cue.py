"""Actual native source record, certified retrieval and no-outgoing abstention."""
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_ca3_gap import GapPolicy,gap_owner_sha,gap_link_trial
from ziwago.research.cam_gap_source_cue import GapSourceCapture,GapCuePolicy,gap_cue_trial,actual_gap_cue_predict
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_phase45 import plan

def test_actual_source_gate_predicts_source_and_abstains_terminal():
    h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=128,n_ca3=128,ca3_steps=6),seed=7)
    codes,events=plan(7,trajectories=3,steps=2,width=64)
    schedule=tuple((learn,t,o,data_sha256(torch.from_numpy(x))) for learn,t,o,x in events)
    source=runtime_source_sha256();capture=GapSourceCapture()
    with gap_link_trial(h,policy=GapPolicy("decay"),schedule=schedule,source_sha256=source,anchor_sha256=gap_owner_sha(h),disposable=True,capture=capture) as records:
        for learn,_,_,x in events:
            if learn:h.reset_ca3_sequence()
            h.step(torch.from_numpy(x),ach=.8,adenosine=0.,learn=learn)
    pin=capture.manifest_sha256;tick=h.tick_n
    with gap_cue_trial(h,capture=capture,policy=GapCuePolicy(),source_sha256=source,manifest_sha256=pin,disposable=True) as rows:
        a=actual_gap_cue_predict(h,torch.from_numpy(codes[0,0]))
        b=actual_gap_cue_predict(h,torch.from_numpy(codes[1,0]))
    assert len(rows)==2 and h.tick_n==tick+2
    assert a["source"]["trajectory"]=="path-0" and a["source"]["ordinal"]==0 and a["predicted_bits"] is not None
    assert b["source"]["ordinal"]==1 and b["reason"]=="no_attested_outgoing_link" and b["predicted_bits"] is None
    before=gap_owner_sha(h)
    with pytest.raises(ValueError):
        with gap_cue_trial(h,capture=capture,policy=GapCuePolicy(),source_sha256=source,manifest_sha256="0"*64,disposable=True):pass
    assert gap_owner_sha(h)==before
    capture._entries[0]["input"][0]+=1.
    with pytest.raises(ValueError):
        with gap_cue_trial(h,capture=capture,policy=GapCuePolicy(),source_sha256=source,manifest_sha256=pin,disposable=True):pass
    assert gap_owner_sha(h)==before
