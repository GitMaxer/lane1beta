import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .event_credit import Policy,innovation,eligibility,local_error,commit,scope
from .acquisition import dataset,merge,phase_field,sensor_fit,key_field,field_identity,WORDS,PHASES
from ...hkb.lattice import Field
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ziwago.core.dendrite import DendriticTree

class Stage8(unittest.TestCase):
    def test_innovation_requires_new_source_and_prior(self):
        m=CorticalSynapticMesh(2,8,seed=8);x=torch.ones(2,1,8);g=torch.ones(2);z=torch.zeros(1,8)
        self.assertEqual(innovation(x,g,z,m),(0.,False))
        self.assertEqual(innovation(z.expand(2,-1,-1),g,torch.ones_like(z),m),(0.,False))
        n,ok=innovation(x,g,torch.ones_like(z),m);self.assertTrue(ok);self.assertGreaterEqual(n,0);self.assertLessEqual(n,1)
        with self.assertRaises(ValueError):Policy(.9,1.)
    def test_current_edge_credit_not_recurrent(self):
        m=CorticalSynapticMesh(2,8,seed=8);sp=torch.ones(2,1,8);final=torch.full((1,8),-2,dtype=torch.long)
        self.assertFalse(eligibility(m,sp,final).any())
        final[0,0]=0;q=eligibility(m,sp,final);self.assertFalse(q[1].any());self.assertGreaterEqual(float(q[0].sum()),0.)
        sp[0,0,0]=0;self.assertEqual(float(eligibility(m,sp,final)[0,0]),0.)
    def test_silent_exposure_has_no_updates(self):
        row=dict(tick=1,awake=True,spikes=torch.zeros(1,1,2),mass=torch.zeros(1,2),dend=[],zone_state=torch.ones(1,3),chemical={})
        c=SimpleNamespace(moe_cortex=SimpleNamespace(columns=[object()]))
        self.assertIsNone(local_error(row,0))
        with self.assertRaisesRegex(ValueError,'issued owner-local'):commit(c,[row])
        with self.assertRaisesRegex(ValueError,'issued owner-local'):commit(c,[dict(row)])
    def test_local_error_and_sham_preserve_norm(self):
        row=dict(tick=1,awake=True,spikes=torch.tensor([[[1.,1.,0.]]]),mass=torch.tensor([[.3,.7,0.]]),dend=[dict(zone=0,prediction=torch.tensor([[.2,.3,.5]]))],zone_state=torch.tensor([[.8,.1,.2]]),chemical={'da_phasic':.2})
        a=local_error(row,0);b=local_error(row,0,sham=True);self.assertAlmostEqual(float(a[1].norm()),float(b[1].norm()));self.assertEqual(float(b[1][0,2]),0.);self.assertEqual(a[2],b[2]);self.assertFalse(torch.equal(a[1],b[1]))
        row['zone_state'][0,0]=0.;self.assertIsNone(local_error(row,0))
    def test_scoped_hook_restores_after_exception(self):
        d=DendriticTree(8,64,seed=9);m=CorticalSynapticMesh(1,8,seed=9)
        c=SimpleNamespace(learning_enabled=False,life=SimpleNamespace(learning_enabled=False),online_learning_enabled=False,dialogue_writes_enabled=False,moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=d)],synaptic_mesh=m))
        a,b=DendriticTree.step,CorticalSynapticMesh.integrate
        with self.assertRaisesRegex(RuntimeError,'deliberate'):
            with scope(c,'adaptive'):
                raise RuntimeError('deliberate')
        self.assertIs(DendriticTree.step,a);self.assertIs(CorticalSynapticMesh.integrate,b)
    def test_new_combinations_independent(self):
        rows=dataset();fit={(d.row.predicate,d.row.sense,d.phase) for d in rows if d.row.split in ('fit','cal')};held=[d for d in rows if d.unseen_pair]
        self.assertEqual(len(held),9);self.assertTrue(all((d.row.predicate,d.row.sense,d.phase) not in fit for d in held));self.assertEqual(len({d.row.group for d in rows}),len(rows))
        self.assertEqual(len({d.row.text for d in rows}),len(rows))
        for d in rows:
            x=merge(d.sense_field,d.phase_field)
            if d.row.sense is None:self.assertIsNone(x)
            else:self.assertEqual(x.mask,d.sense_field.mask|d.phase_field.mask)
    def test_equal_geometry_distinct_relation_identity(self):
        a=phase_field('archive')
        self.assertNotEqual(field_identity('a',a),field_identity('b',a))
        self.assertEqual(field_identity('a',a),field_identity('a',a))
    def test_conflicting_factors_not_merged(self):
        a=phase_field('archive');self.assertIsNone(merge(a,a));self.assertIsNone(merge(None,a));self.assertEqual(merge(a,phase_field('current')).mask.bit_count(),2)
    def test_source_sensor_64_no_target_at_read(self):
        r=np.random.default_rng(42);a=r.normal(size=(24,128));b=r.normal(size=(16,128));a[:,0]+=2.;s=sensor_fit(a,b,1)
        self.assertEqual(s.encode(a[0]).shape,(64,));self.assertFalse(np.array_equal(s.encode(a[0]),s.encode(a[1])))
        with self.assertRaises(ValueError):s.direction[0]=0
if __name__=='__main__':unittest.main()
