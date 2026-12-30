"""Analytical source-factor credit invariants; no native W update."""
import dataclasses,unittest
import numpy as np
from typed_geometry import Span
from typed_credit_basis import LiteralFactor,NativeReadWitness,TypedCreditBasis,radial_margin_guard

def witness(group,role,context,split,mode='separate',source=None,dim=12,read=None):
    vals=[group,role,context];raw=' '.join(vals).encode()
    off=0;ss=[]
    for p in vals:
        n=len(p.encode());ss.append(Span(off,off+n));off+=n+1
    fs=tuple(LiteralFactor(k,(s,))for k,s in zip(('identity','role','context'),ss))
    if read is None:
        x=np.zeros(dim,np.float32)
        x[0]=1.;x[1]=.15*int(group[1:]);x[2]=(-1 if role=='r0'else 1)
        if mode=='overlap':x[2]+=(.8 if context=='c1'else-.8)
        else:x[3]=(.8 if context=='c1'else-.8)
    else:x=np.asarray(read,dtype=np.float32)
    return NativeReadWitness.from_array(source or f'{group}:{role}:{context}',0,raw,0,split,fs,'identity',x,True)

def model(kind='separate',seed=11):
    m=TypedCreditBasis(seed=seed,max_rank=3,nuisance_rank=6,min_pairs=2,min_groups=2,
                       min_cal_capture=.25,min_cal_advantage=.10,max_cal_unrelated=.35)
    for split,groups in [('fit',range(4)),('cal',range(4,8))]:
        for g in groups:
            for role in ('r0','r1'):
                for context in ('c0','c1'):
                    if kind=='confounded' and role[-1]!=context[-1]:continue
                    w=witness(f'g{g}',role,context,split,mode=kind)
                    m.observe(w)
    m.fit();return m

class CreditTest(unittest.TestCase):
    def test_exact_literal_factor_values(self):
        raw=b'Jane to John';a=Span(0,4);b=Span(8,12)
        self.assertEqual(LiteralFactor('x',(b,a),'unordered').value(raw),('Jane','John'))
        self.assertEqual(LiteralFactor('x',(b,a),'rank_order').value(raw),(1,0))
        self.assertEqual(LiteralFactor('x',(a,b),'masked').value(raw),('','<span>',' to ','<span>',''))

    def test_factor_specific_capture_and_sham(self):
        m=model();s=m.summary()
        for f in ('role','context'):
            r=s['factors'][f]
            self.assertTrue(r['qualified'],r)
            self.assertGreater(r['cal_capture'],.99)
            self.assertLess(r['cal_unrelated_capture'],1e-8)
            self.assertEqual(r['rank'],r['sham_rank'])
            self.assertGreater(r['cal_capture']-r['sham_capture'],.1)
        self.assertEqual(s['native_updates'],0)

    def test_source_confound_abstention(self):
        m=model('confounded')
        self.assertFalse(m.summary()['factors']['role']['qualified'])
        self.assertEqual(m.summary()['factors']['role']['fit']['disjoint_pairs'],0)
        self.assertGreater(m.summary()['factors']['role']['fit']['confounded_comparisons'],0)
        w=witness('g8','r0','c0','heldout')
        r=m.propose(w,'role')
        self.assertEqual(r.status,'factor_unqualified_abstain')
        self.assertEqual(r.direction_bytes,w.read_bytes)

    def test_overlapping_physical_axes_abstain(self):
        m=model('overlap');s=m.summary()
        self.assertFalse(s['factors']['role']['qualified'])
        self.assertLess(s['factors']['role']['residual_energy'],.001)

    def test_read_source_group_leak_and_digest(self):
        m=TypedCreditBasis();w=witness('g0','r0','c0','fit')
        m.observe(w)
        with self.assertRaises(ValueError):m.observe(w)
        with self.assertRaises(ValueError):m.observe(witness('g0','r1','c0','cal'))
        with self.assertRaises(ValueError):m.observe(witness('g1','r0','c0','heldout'))
        with self.assertRaises(ValueError):m.observe(dataclasses.replace(w,source_id='new',read_sha='forged'))
        with self.assertRaises(ValueError):m.observe(dataclasses.replace(w,revision=1))

    def test_readonly_and_matched_shams(self):
        m=model();w=witness('g8','r1','c1','heldout')
        receipts=[m.propose(w,'role',mode=x)for x in ('selective','norm_sham','direction_sham')]
        a,b,c=receipts
        self.assertTrue(all(z.status=='qualified_source_factor'for z in receipts))
        self.assertAlmostEqual(a.actual_norm,b.actual_norm,places=6)
        self.assertAlmostEqual(a.actual_norm,c.actual_norm,places=6)
        self.assertLess(a.nuisance_norm,1e-6)
        self.assertGreater(b.nuisance_norm,.1)
        self.assertLess(c.nuisance_norm,1e-6)
        self.assertFalse(np.array_equal(a.direction,c.direction))
        self.assertLessEqual(a.actual_norm,a.original_norm+1e-6)
        self.assertTrue(all(r.matched_norm_before_guard for r in receipts))
        with self.assertRaises(ValueError):a.direction[0]=2

    def test_unknown_factor_value_abstains(self):
        m=model();w=witness('g8','new_role','c1','heldout')
        r=m.propose(w,'role')
        self.assertEqual(r.status,'unknown_factor_value_abstain')
        self.assertEqual(r.direction_bytes,w.read_bytes)

    def test_frozen_basis_no_held_fit(self):
        m=model();before=m.summary()
        _=m.propose(witness('g8','r1','c1','heldout'),'role')
        self.assertEqual(before,m.summary())
        with self.assertRaises(ValueError):m.observe(witness('g9','r1','c1','cal'))

    def test_guard_does_not_mutate_actual_W(self):
        W=np.zeros((4,3),float);W[:,0]=.5
        X=np.array([[1.,0,0,0],[0,1.,0,0]])
        t=np.array([0,0]);floor=np.zeros((2,3));floor[:,1:]=.25
        y=np.array([1.,1.,0,0]);e=np.array([-1.,2.,0])
        copy=W.copy();cap,before,after=radial_margin_guard(W,y,e,.2,X,t,floor)
        self.assertTrue(np.array_equal(W,copy))
        self.assertGreater(cap,0);self.assertLess(cap,1)
        hyp=W+cap*.2*np.outer(y,e);sc=X@hyp;gap=sc[:,0,None]-sc-floor
        self.assertGreaterEqual(float(gap.min()),-2e-5)
        self.assertAlmostEqual(float(gap.min()),after,places=9)
    
    def test_margin_guard_is_explicit_separate_ablation(self):
        m=model();w=witness('g8','r1','c1','heldout')
        W=np.zeros((12,3),float);W[:,0]=.8
        X=np.eye(12)[[0,2,3]];t=np.zeros(3,dtype=np.int64)
        floor=np.zeros((3,3));floor[:,1:]=.5
        g=dict(W=W,error=np.array([-1.,2.,0]),gain=.2,X=X,targets=t,floor=floor)
        r=m.propose(w,'role',guard=g)
        self.assertLessEqual(r.margin_cap,1.)
        self.assertGreaterEqual(r.protected_margin_after_detached,-2e-5)
        self.assertTrue(r.matched_norm_before_guard)

if __name__=='__main__':unittest.main(verbosity=2)
