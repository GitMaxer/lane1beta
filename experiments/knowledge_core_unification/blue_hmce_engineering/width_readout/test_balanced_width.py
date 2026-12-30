"""Actual native SLL method on fully validated synthetic ZoneEventFrame schema."""
import unittest
from types import SimpleNamespace
import torch
from ziwago.cortex.moe_cortex import ZoneEventFrame
from ziwago.cognition.language.speech_trace import grounded_zone_trace
from readout_width_audit import native_loop,cosine,sha
from balanced_width import balanced_initializer

def native_frame(width,tick,*,duplicate=False,silent=False,antisymmetric=False):
    # Synthetic component frame, not claimed as actual organism event.
    req_base=256
    sp=torch.zeros(4,1,req_base);sp[0,0,::3]=1;sp[1,0,1::4]=1
    ff=torch.zeros(4,1,64);ff[0,0]=torch.linspace(-1,1,64);ff[1,0]=torch.linspace(1,.1,64)
    mesh=torch.zeros(1,req_base);mesh[0,::3]=.4;mesh[0,1::4]=.7
    src=torch.full((1,req_base),-1,dtype=torch.long);src[0,::3]=0;src[0,1::4]=1
    weights=torch.tensor([.6,.4,0.,0.]);active=(0,1)
    if silent:
        sp.zero_();ff.zero_();mesh.zero_();src.fill_(-1);weights.zero_();active=()
    if width==512:
        assert duplicate
        sp=sp.repeat(1,1,2);mesh=mesh.repeat(1,2);src=src.repeat(1,2)
        if antisymmetric:
            # Valid same-final-source amplitude perturbation between paired cells.
            delta=torch.where(mesh[:,:256]>0,torch.full_like(mesh[:,:256],.05),torch.zeros_like(mesh[:,:256]))
            mesh[:,:256]+=delta;mesh[:,256:]-=delta
    return ZoneEventFrame(tick_id=tick,active_zone_ids=active,zone_weights=weights,spikes_by_zone=sp,
                          mesh_activity=mesh,mesh_winner_zones=src.clone(),mesh_final_source=src,zone_afferents=ff,
                          router_input=torch.zeros(1,64))
def out(frames):
    return SimpleNamespace(zone_event_frames=tuple(frames),language_onset=True)
class BalancedWidth(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_exact_width_coherent_component_not_owner(self):
        a,b,c=native_loop(256),native_loop(512),native_loop(512);e,t,r=balanced_initializer()
        c.mesh_vector_encoder=e.clone();c.temporal_encoder=t.clone()
        f0=[native_frame(256,i)for i in range(1,4)]
        f1=[native_frame(512,i,duplicate=True)for i in range(1,4)]
        # Concrete ZoneEventFrame validates the same source, same tick-owner,
        # active zone, binary raster, final source and afferent schema.
        g0=grounded_zone_trace(tuple(f0),n_zones=4,width=64,bins=4,expected_population=256)
        g1=grounded_zone_trace(tuple(f1),n_zones=4,width=64,bins=4,expected_population=512)
        self.assertTrue(torch.allclose(g1,2*g0,atol=2e-5,rtol=2e-6))
        x=a.cortical_features(out(f0));y=b.cortical_features(out(f1));z=c.cortical_features(out(f1))
        self.assertEqual(x.shape,(516,));self.assertEqual(z.shape,(516,))
        self.assertLess(cosine(x[128:384],y[128:384]),.95) # native same seed width changes basis
        self.assertTrue(torch.allclose(x,z,atol=3e-6,rtol=2e-5)) # duplicated synthetic frames only
        self.assertGreater(r["residual_norm"],0)
        self.assertEqual(a.w_projector.numel(),0);self.assertEqual(c.w_projector.numel(),0) # no W reconstruction
    def test_residual_keeps_new_cell_signal_and_silence(self):
        l=native_loop(512);e,t,_=balanced_initializer();l.mesh_vector_encoder=e;l.temporal_encoder=t
        f=[native_frame(512,i,duplicate=True)for i in range(1,4)]
        g=[native_frame(512,i,duplicate=True,antisymmetric=True)for i in range(1,4)]
        x=l.cortical_features(out(f));y=l.cortical_features(out(g))
        self.assertGreater(float((x[384:512]-y[384:512]).abs().max()),1e-5)
        z=l.cortical_features(out([native_frame(512,i,duplicate=True,silent=True)for i in range(1,4)]))
        self.assertFalse(bool(z.any()));self.assertFalse(l.last_spike_nonzero)
    def test_invalid_native_schema_rejected(self):
        l=native_loop(512);e,t,_=balanced_initializer();l.mesh_vector_encoder=e;l.temporal_encoder=t
        f=native_frame(512,1,duplicate=True)
        from dataclasses import replace
        bad=replace(f,zone_afferents=None)
        with self.assertRaises(ValueError):l.cortical_features(out([bad]))
if __name__=="__main__":unittest.main()
