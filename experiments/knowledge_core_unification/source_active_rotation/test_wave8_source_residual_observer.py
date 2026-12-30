"""Tiny real native codec + pure observer fixture tests; no Flat owner."""
import copy
import unittest
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from source_residual_observer import (Flat,Codec,CodecTape,verify_source,pack,
    capture_mix,_TRANSMIT)
def sample(seed=4519):
    g=torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(64,generator=g),dim=0)
def fixture(mode):
    return SimpleNamespace(temporal_codec=Codec(d_vec=64,n_gamma_slots=6,bins_per_gamma=20,value_scale=.5),temporal_mode=mode)
def make_mix():
    q=sample();syntax_context=sample(4520);syntax_drive=syntax_context*.13
    syntax_query=F.normalize(q+syntax_drive,dim=0)
    readout_context=sample(4521);episodic_context=torch.zeros_like(q);tdr_context=sample(4522)
    cue=sample(4523);apical_context=F.normalize(cue,dim=0)*.71
    mesh_base_inputs=[syntax_query,readout_context,tdr_context]
    mesh_base_state=torch.stack([F.normalize(v.to(q),dim=0) for v in mesh_base_inputs],dim=0).sum(dim=0)
    mesh_state=F.normalize(mesh_base_state+apical_context,dim=0)
    return dict(q_vec=q,syntax_context=syntax_context,syntax_drive=syntax_drive,syntax_query=syntax_query,readout_context=readout_context,episodic_context=episodic_context,tdr_context=tdr_context,apical_context=apical_context,mesh_base_state=mesh_base_state,mesh_state=mesh_state,mesh_base_inputs=mesh_base_inputs,pos=0,prefix=[],apical_resonance=.71,apical_trace_status="unique",apical_swr_status="trace_fallback_unavailable",apical_pole_idx=3,apical_cue_available=True,apical_match_resonance=.71,cue=cue)
class Tests(unittest.TestCase):
    def test_exact_source(self):
        verify_source()
    def test_actual_native_normal(self):
        x=sample();u=fixture("normal");v=fixture("normal")
        before=pack(x);original=_TRANSMIT(u,x);tape=CodecTape(v,x)
        with tape.scope():actual=_TRANSMIT(v,x)
        r=tape.finish(actual);self.assertEqual(pack(original),pack(actual));self.assertEqual(pack(x),before)
        self.assertEqual(r["actual_role_vector"],before)
        self.assertEqual(r["encoded_raster"],r["decoded_raster"])
        self.assertEqual(r["encode_detail"]["supplied_event_count"],64)
        self.assertEqual(r["decode_detail"]["supplied_available"],64)
        self.assertEqual(r["token_input"],pack(actual))
        self.assertEqual(u.last_temporal_report,v.last_temporal_report)
        self.assertNotIn("encode_roles_into_theta_spike_train",vars(v.temporal_codec))
        self.assertNotIn("decode_roles_from_theta_spike_train",vars(v.temporal_codec))
        with self.assertRaises(RuntimeError):
            with tape.scope():pass
    def test_actual_native_bypass(self):
        x=sample();v=fixture("bypass");t=CodecTape(v,x)
        with t.scope():y=_TRANSMIT(v,x)
        r=t.finish(y);self.assertIs(y,x);self.assertEqual(r["token_input"],pack(x))
        self.assertIsNone(r["encoded_raster"]);self.assertIsNone(r["decoded_role"])
    def test_guard_foreign_codec_direct(self):
        x=sample();v=fixture("normal");t=CodecTape(v,x)
        with self.assertRaises(RuntimeError):
            with t.scope():v.temporal_codec.encode_roles_into_theta_spike_train({Codec.ROLE_SLOT_NAMES[0]:x})
        self.assertIsNone(t.encode_row)
        self.assertNotIn("encode_roles_into_theta_spike_train",vars(v.temporal_codec))
    def test_capture_mix_fixture(self):
        d=make_mix();r=capture_mix(d,d["mesh_state"]);self.assertEqual(r["q_typed_sha"],r["q"]["typed_sha256"])
        self.assertEqual(r["mesh_state"],pack(d["mesh_state"]))
        self.assertEqual(r["base_sources"],["syntax_query","readout_context","tdr_context"])
        self.assertEqual(r["apical_cue"],pack(d["cue"]))
        self.assertEqual(r["apical_pole_idx"],3)
    def test_mix_negative_guards(self):
        d=make_mix()
        with self.assertRaises(RuntimeError):capture_mix(d,d["mesh_state"].clone())
        for field,value in (("prefix",[3]),("pos",1),("mesh_base_inputs",[]),("syntax_drive",torch.zeros(64)),("apical_cue_available",False)):
            bad=dict(d);bad[field]=value
            with self.assertRaises(RuntimeError):capture_mix(bad,bad["mesh_state"])
    def test_fixture_missing_apical(self):
        d=make_mix();d.update(apical_context=torch.zeros(64),apical_resonance=0.,apical_trace_status="disabled",apical_swr_status="inactive",apical_pole_idx=None,apical_cue_available=False,apical_match_resonance=0.,cue=None)
        d["mesh_state"]=F.normalize(d["mesh_base_state"],dim=0)
        r=capture_mix(d,d["mesh_state"]);self.assertIsNone(r["apical_cue"])
    def test_packet_shape_raw_typed(self):
        x=sample();p=pack(x,(64,));self.assertNotEqual(p["sha256"],p["typed_sha256"])
        self.assertEqual(p["shape"],[64]);self.assertEqual(p["dtype"],"float32")
        for a in (x.to(torch.float64),x[:63],x*float("nan")):
            with self.assertRaises(RuntimeError):pack(a,(64,))
if __name__=="__main__":
    torch.set_num_threads(1);unittest.main(verbosity=2)
