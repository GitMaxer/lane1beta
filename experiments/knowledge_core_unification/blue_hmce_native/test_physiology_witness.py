import types,unittest
import torch
import physiology_witness as p
class Pool:
    def __init__(self):
        self.met_gain=1.
        for k in p.STATE_FIELDS:setattr(self,k,torch.zeros((1,256)))
    def step(self,a,b,c,i_ext=None,**kw):
        z=torch.ones((1,256));return types.SimpleNamespace(s=z,v_s_pre_reset=z*2,theta_eff=z,v_s=z,v_d=z,v_a=z,energy=z,ca=z)
class Phys(unittest.TestCase):
    def test_exact_step_frame(self):
        pools=[Pool(),Pool()];core=types.SimpleNamespace(moe_cortex=types.SimpleNamespace(columns=[types.SimpleNamespace(pyr=x,name=str(i))for i,x in enumerate(pools)]),chemistry=types.SimpleNamespace(s=types.SimpleNamespace(ach=.4)))
        x=torch.ones((1,256));s=torch.ones((2,1,256));frame=types.SimpleNamespace(tick_id=1,active_zone_ids=[0,1],chemistry=None,zone_afferents=torch.ones((2,1,64)),spikes_by_zone=s)
        with p.step_trace(core)as steps:
            for x0 in pools:x0.step(x,x,x,x,ach=.4,ne=.2)
        self.assertTrue(all('step'not in vars(x0)for x0 in pools))
        d=p.capture(core,frame,steps);self.assertEqual(len(d['active_column_post_state']),2)
        for z in d['active_column_post_state']:
            self.assertEqual(z['actual_step']['outputs']['s']['sha256'],p.tensor(x)['sha256'])
            self.assertEqual(z['actual_step']['controls']['ach'],.4)
    def test_bad_frame_fails(self):
        core=types.SimpleNamespace(moe_cortex=types.SimpleNamespace(columns=[types.SimpleNamespace(pyr=Pool(),name='0')]),chemistry=types.SimpleNamespace(s=types.SimpleNamespace(ach=.4)))
        x=torch.ones((1,256));frame=types.SimpleNamespace(tick_id=1,active_zone_ids=[0],chemistry=None,zone_afferents=None,spikes_by_zone=torch.zeros((1,1,256)))
        with p.step_trace(core)as steps:core.moe_cortex.columns[0].pyr.step(x,x,x,x)
        with self.assertRaises(RuntimeError):p.capture(core,frame,steps)
if __name__=='__main__':unittest.main(verbosity=2)
