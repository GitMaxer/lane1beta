import unittest,base64,hashlib,copy
import numpy as np
from physical_observation import diagnostics

def bits(a):
    a=np.asarray(a);d=a.tobytes();t=a.dtype.str;s=a.shape
    return dict(dtype=t,shape=s,b64=base64.b64encode(d).decode(),bytes=len(d),
                sha=hashlib.sha256(repr((t,s)).encode()+d).hexdigest())
def tiny():
    x=np.array([.5,0.],dtype=np.float32);y=x+np.array([.25,0],dtype=np.float32)
    fs=[dict(tick=t,active=[0],mesh=bits(np.ones((1,2),np.float32)),
        final_source=bits(np.zeros((1,2),np.int64)) if t==1 else None,
        actual_afferents=None,spikes=bits(np.ones((1,1,2),np.float32)),zone_weights=bits(np.ones(1,np.float32)))
        for t in (1,2)]
    d=dict(tick=1,zone=0,source='src',record='source',geometry=bits(x),base=bits(x),afferent=bits(y),
        actual_delta=bits(y.astype(float)-x.astype(float)),measured_delta_norm=.25,requested_dose=.25,current_energy=.9)
    return dict(source='src',bank='b',revision=0,position=0,ca3='q',start=0,boundary=2,frames=fs,deliveries=[d],resonances=[])
class Physical(unittest.TestCase):
    def test_missing_is_explicit(self):
        r=diagnostics(tiny());self.assertEqual(r['quality_observations']['missing_final_tag_frames'],1)
        self.assertIsNone(r['quality_observations']['grounded_temporal_l2'])
        self.assertFalse(r['inference_admitted'])
    def test_fallback_not_page(self):
        p=tiny();r=diagnostics(p)
        self.assertEqual(r['physical_provenance']['positive_source_fallback_deliveries'],1)
        self.assertEqual(r['physical_provenance']['positive_direct_page_deliveries'],0)
        p['deliveries'][0]['record']='fake'
        with self.assertRaises(ValueError):diagnostics(p)
    def test_foreign_source(self):
        p=tiny();p['deliveries'][0]['source']='other'
        with self.assertRaises(ValueError):diagnostics(p)
    def test_hash_mismatch(self):
        p=tiny();p['frames'][0]['mesh']['sha']='fake'
        with self.assertRaises(ValueError):diagnostics(p)
    def test_tick_gap(self):
        p=tiny();p['frames'][1]['tick']=3
        with self.assertRaises(ValueError):diagnostics(p)
if __name__=='__main__':unittest.main()
