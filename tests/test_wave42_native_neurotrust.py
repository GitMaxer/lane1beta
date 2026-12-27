"""Native CPU controls, never train or touch the master."""
import copy
import torch
import torch.nn.functional as F

from test_trace_first_trainer import tiny
from ziwago.cognition.language.source_reliability import mix_weighted_source_cues
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.native_slot_bundle import export_native_bundle
from tools.probes.causal_context_atlas import ContextCase
from tools.probes.neurotrust_calibration import UNITY,capture_native_gain_trials


def test_pre_mesh_source_scaling_and_ca3_resonance():
    q,r,e,t,a=torch.eye(5)
    apical=a*.2
    expected=F.normalize(q+r+e+t+apical,dim=0)
    unit,receipt=mix_weighted_source_cues(q,[q],r,e,t,apical,UNITY)
    assert torch.equal(unit,expected)
    assert not receipt["gate_applied"]
    gains=dict(UNITY,readout=.875,ca3=1.125)
    actual,receipt=mix_weighted_source_cues(q,[q],r,e,t,apical,gains)
    assert torch.equal(actual,F.normalize(q+r*.875+e+t+apical*1.125,dim=0))
    assert receipt["effective_nonunit_sources"]==["readout","ca3"]
    assert abs(receipt["cue_norms_after_gain"]["ca3"]-.225)<1e-6
    absent,receipt=mix_weighted_source_cues(q,[q],r,e,t,torch.zeros_like(a),dict(UNITY,ca3=1.125))
    assert torch.equal(absent,F.normalize(q+r+e+t,dim=0))
    assert not receipt["gate_applied"]


def test_actual_flat_unity_parity_gain_receipts_and_rollback(tiny,tmp_path):
    cfg=copy.deepcopy(tiny.life.cfg)
    cfg.language_full_window=True; cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    path=tmp_path/"gain-anchor.pt"
    anchor=save_trace_anchor(tiny,path)
    before=export_native_bundle(tiny)["export_sha256"]
    prompt,reference="Which noun","neurons"
    old=tiny.teacher_forced_likelihood(prompt,reference,native_trace_diagnostics=True)
    explicit=tiny.teacher_forced_likelihood(prompt,reference,native_trace_diagnostics=True,source_gains=UNITY)
    def strip(row):
        return {k:v for k,v in row.items() if k!="source_reliability"}
    assert old["measured_physical_ticks"]==explicit["measured_physical_ticks"]
    assert old["token_rank_trace"]==[strip(r) for r in explicit["token_rank_trace"]]
    assert old["termination"]==strip(explicit["termination"])
    assert old["channel_logit_telemetry"]==explicit["channel_logit_telemetry"]
    trial=dict(UNITY,readout=.875)
    out=capture_native_gain_trials(tiny,[ContextCase("c","f",prompt,reference,"train")],[UNITY,trial],
                                   anchor_path=path,anchor_receipt=anchor,disposable=True,
                                   max_positions=8,max_physical_ticks=256,max_seconds=180.)
    assert out["report"]["source_restored"] and not out["report"]["release_permitted"]
    assert len(out["records"])==2 and out["records"][1]["source_gains"]==trial
    for row in out["records"][1]["rows"]:
        assert row["source_reliability"]["source_gains"]==trial
        assert row["source_reliability"]["decoder_logit_path"] is False
    # Tiny test uses one family, so no claimed calibration regardless of scores.
    assert not out["report"]["comparisons"][0]["eligible"]
    assert export_native_bundle(tiny)["export_sha256"]==before
