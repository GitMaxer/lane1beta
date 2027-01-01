import unittest
import numpy as np
from .canonical_operator_paths import GridTransform,GridBank,ProgramStep,PureProgram,CanonicalPathIndex,bounded_search
from .phasors import PhasePermutation,SpikeEvents
from .local_unitary import LocalUnitary
from .learn_phase import relative_error

class CanonicalOperatorTests(unittest.TestCase):
    def setUp(self):
        n=8;self.p=GridTransform([1,0,2,3,4,5,6,7],[0]*n,32);self.s=GridTransform(np.arange(n),[1,0,0,0,0,0,0,0],32);self.i=GridTransform.identity(n,32)
        self.bank=GridBank(('p','s','s-','p2'),(self.p,self.s,self.s.inverse(),self.p),(1,2,1,1),'source-0','model-0')
    def test_exact_noncommuting_and_inverse(self):
        self.assertNotEqual(self.p.then(self.s),self.s.then(self.p))
        self.assertEqual(self.p.then(self.p),self.i);self.assertEqual(self.s.then(self.s.inverse()),self.i)
        e=SpikeEvents((2,8),32,np.array([0,5,9,10]),np.array([3,5,7,9]),4,np.array([1,2,3,4]),1.)
        a=self.s.apply_events(self.p.apply_events(e));b=self.p.then(self.s).apply_events(e)
        for k in ('indices','time_bins','amplitude_codes'):np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
        np.testing.assert_array_equal(self.p.then(self.s).inverse().apply_events(a).time_bins,e.time_bins)
        with self.assertRaises(ValueError):self.p.permutation.setflags(write=True)
    def test_uint32_boundary_and_no_near_collapse(self):
        B=2**31-1;a=GridTransform([0,1],[B-1,B-2],B);b=GridTransform([0,1],[B-1,B-2],B)
        np.testing.assert_array_equal(a.then(b).shift_bins,[B-2,B-4]);self.assertEqual(a.then(a.inverse()),GridTransform.identity(2,B))
        near=GridTransform([0,1],[1,0],B);self.assertNotEqual(near,GridTransform.identity(2,B))
        self.assertLess(relative_error(near.apply(np.ones(2)),np.ones(2)),1e-8)
    def test_exact_declared_mirror_only(self):
        self.assertIs(GridTransform.from_declared_phase(self.s.phase_operator(),self.s),self.s)
        p=self.s.phase_operator();phi=p.phase.copy();phi[0]+=1e-9
        with self.assertRaises(ValueError):GridTransform.from_declared_phase(PhasePermutation(p.permutation,phi),self.s)
        with self.assertRaises(ValueError):GridTransform.from_declared_phase(PhasePermutation(p.permutation,p.phase,1.00001),self.s)
        with self.assertRaises(TypeError):GridBank(('x',),(p,),(1,),'s','m')
        with self.assertRaises(TypeError):GridBank(('x',),(LocalUnitary(((0,1),),(np.eye(2),)),),(1,),'s','m')
        with self.assertRaises(ValueError):GridTransform([0,1],[0.,1.],32)
    def test_cache_sharing_provenance_and_barrier(self):
        for mode in ('hashed','typed'):
            x=CanonicalPathIndex(self.bank,mode=mode)
            a=x.admit(PureProgram.from_names(('p','p')),'obs-a');b=x.admit(PureProgram.from_names(('s','s-')),'obs-b')
            self.assertIs(x.transform(a),x.transform(b));self.assertNotEqual(a.ordered_path,b.ordered_path);self.assertNotEqual(a.evidence_tag,b.evidence_tag);self.assertNotEqual(a.cost,b.cost);self.assertFalse(a.execution_permitted)
            c=x.admit(PureProgram.from_names(('p','s')),'ab');d=x.admit(PureProgram.from_names(('s','p')),'ba');self.assertNotEqual(c.numeric_id,d.numeric_id)
            for k in ('native_tick','zap_observation','reward','authority','opaque'):
                x.boundary(k,k+'-receipt');self.assertRaises(ValueError,x.transform,a)
                aa=x.admit(PureProgram.from_names(('p','p')),k);self.assertNotEqual(a.numeric_id,aa.numeric_id);a=aa
            foreign=CanonicalPathIndex(self.bank).admit(PureProgram.from_names(('p','p')),'foreign')
            self.assertRaises(ValueError,x.transform,foreign)
    def test_effectful_program_refused(self):
        with self.assertRaises(ValueError):PureProgram((ProgramStep('algebra','p'),ProgramStep('native_tick','tick'),ProgramStep('algebra','p')))
        with self.assertRaises(TypeError):CanonicalPathIndex(self.bank).admit(('p','p'),'a')
    def test_revision_and_exhaustion_fail_closed(self):
        x=CanonicalPathIndex(self.bank,max_receipts=2);a=x.admit(PureProgram.from_names(('p',)),'obs')
        revised=GridBank(self.bank.names,self.bank.transforms,self.bank.costs,'source-1','model-0');x.revise(revised,'change')
        self.assertRaises(ValueError,x.transform,a);self.assertEqual(len(x.receipts),1)
        with self.assertRaises(ValueError):x.admit(PureProgram.from_names(('p',)),'new')
        y=CanonicalPathIndex(self.bank,max_receipts=1);a=y.admit(PureProgram.from_names(('p',)),'obs')
        with self.assertRaises(ValueError):y.boundary('native_tick','gap')
        self.assertRaises(ValueError,y.transform,a);self.assertRaises(ValueError,y.admit,PureProgram.from_names(('p',)),'later')
    def test_mistaken_same_generation_revision_invalidates(self):
        idx=CanonicalPathIndex(self.bank);a=idx.admit(PureProgram.from_names(('p',)),'obs')
        with self.assertRaises(ValueError):idx.revise(self.bank,'authority-attempt')
        self.assertRaises(ValueError,idx.apply,a,np.ones(8))
        b=idx.admit(PureProgram.from_names(('p',)),'new-scope');self.assertFalse(b.cache_hit)

    def test_transform_budget_atomic_refusal(self):
        x=CanonicalPathIndex(self.bank,max_transforms=1);a=x.admit(PureProgram.from_names(('p',)),'first')
        with self.assertRaises(ValueError):x.admit(PureProgram.from_names(('s',)),'new')
        self.assertEqual(len(x.receipts),1);self.assertEqual(x.transform(a),self.p)
        b=x.admit(PureProgram.from_names(('p2',)),'alias');self.assertIs(x.transform(a),x.transform(b))
    def test_prefix_reuse_only_same_pure_segment(self):
        a=CanonicalPathIndex(self.bank,prefix_reuse=True);b=CanonicalPathIndex(self.bank,prefix_reuse=False)
        words=[('p',),('p','s'),('p','s','p2'),('p','s')]
        for j,w in enumerate(words):
            x=a.admit(PureProgram.from_names(w),str(j));y=b.admit(PureProgram.from_names(w),str(j))
            self.assertEqual(x,y);self.assertEqual(a.transform(x),b.transform(y))
        self.assertEqual(a.compilation_steps,3);self.assertEqual(b.compilation_steps,6);self.assertEqual(a.prefix_saved_steps,3)
        old=a.prefix_saved_steps;a.boundary('reward','observed');a.admit(PureProgram.from_names(('p','s','p2')), 'new')
        self.assertEqual(a.prefix_saved_steps,old)

    def test_pareto_depth_cost_counterexample(self):
        bank=GridBank(('A','B'),(GridTransform([0],[2],16),GridTransform([0],[1],16)),(5,1),'s','m')
        r=bounded_search(bank,depth_limit=2,cost_limit=10);self.assertTrue(r.complete)
        self.assertIn(GridTransform([0],[4],16).key,r.representatives)
        self.assertEqual(r.frontier[GridTransform([0],[2],16).key],((1,5),(2,2)))
        for mode in ('typed','exhaustive'):
            rr=bounded_search(bank,depth_limit=2,cost_limit=10,mode=mode);self.assertEqual(r.frontier,rr.frontier)
    def test_search_equivalence_and_cap(self):
        a=bounded_search(self.bank,depth_limit=6,cost_limit=8,record_provenance=True)
        b=bounded_search(self.bank,depth_limit=6,cost_limit=8,mode='typed',record_provenance=True)
        c=bounded_search(self.bank,depth_limit=6,cost_limit=8,mode='exhaustive')
        self.assertTrue(a.complete and b.complete and c.complete);self.assertEqual(a.frontier,b.frontier);self.assertEqual(a.frontier,c.frontier);self.assertEqual(a.provenance,b.provenance);self.assertLess(a.attempts,c.attempts)
        d=bounded_search(self.bank,depth_limit=6,cost_limit=8,max_attempts=3,record_provenance=True);self.assertFalse(d.complete);self.assertEqual(d.cap_reason,'attempt_cap');self.assertEqual(d.attempts,3)

if __name__=='__main__':unittest.main()
