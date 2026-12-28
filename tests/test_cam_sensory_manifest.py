"""Actual embedded owner checkpoint identity and strict sensory admission."""
import torch
import pytest

from tools.probes.cam_native_phase21 import _build_forks
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_write_trial,sensory_read_trial
from ziwago.research.cam_sensory_manifest import sensory_owner_manifest,verify_sensory_owner_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def test_native_sensory_manifest_roundtrip_and_negative(tmp_path):
    c,*_=_build_forks(17)
    for t in c._id_to_token_raw:c.dendritic_plateau_readout._ensure_token_col(t)
    dual=c.life.hippo;h=dual.episodic
    x=torch.randn(4,dual.n_ec,generator=torch.Generator().manual_seed(7))
    with sensory_write_trial(h,namespace="cam_manifest_unit",count=4,disposable=True) as w:
        for v in x:dual.tick(v,.8,0.,learn=True);h.reset_ca3_sequence()
    source=runtime_source_sha256()
    m=sensory_owner_manifest(h,source_sha256=source,disposable=True);pin=data_sha256(m)
    assert m["records"]==4==len(w)
    p=tmp_path/"native.pt";c.save_self_contained_checkpoint(p);c.load_self_contained_checkpoint(p)
    dual=c.life.hippo;h=dual.episodic
    assert verify_sensory_owner_manifest(h,m,expected_manifest_sha256=pin,disposable=True)["status"]=="EXACT_NATIVE_SENSORY_OWNER"
    before=_identity(c)
    with pytest.raises(ValueError):
        with sensory_read_trial(h,SensoryPolicy("certified_raw"),disposable=True,manifest=m,expected_manifest_sha256="0"*64):pass
    assert _identity(c)==before
    with sensory_read_trial(h,SensoryPolicy("certified_raw"),disposable=True,manifest=m,expected_manifest_sha256=pin) as rows:
        for v in x:dual.tick(v,.8,0.,learn=False)
    assert len(rows)==4 and verify_sensory_owner_manifest(h,m,expected_manifest_sha256=pin,disposable=True)["records"]==4
    h.cam_sensory_anchors[next(iter(h.cam_sensory_anchors))]["input"][0]+=1.
    before=_identity(c)
    with pytest.raises(ValueError):
        with sensory_read_trial(h,SensoryPolicy("certified_raw"),disposable=True,manifest=m,expected_manifest_sha256=pin):pass
    assert _identity(c)==before
