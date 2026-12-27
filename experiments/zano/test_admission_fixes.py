"""Isolated ZANO regression gates from lane1beta issue #17."""
import copy
from fractions import Fraction
import math
import random
import unittest
import torch

from adaptive_mesh import Mesh
from astrocytic_domains import Domain,step
from causal_learning import Synapse,observe as scalar_observe,apply_credit as scalar_apply,step_delayed as scalar_step
from event_scheduler import Scheduler
from graph_chemistry import diffuse
from lazy_physics import LazyState,MAX_TICK
from predictive_budget import allocate
from ring_history import RingHistory,Snapshot
from sparse_mesh import SparseMesh
from tensor_credit import observe as tensor_observe,apply_credit as tensor_apply,step_delayed as tensor_step
from tensor_diffusion import Diffusion
from tensor_engine import Engine

def mesh(dtype=torch.float64,weight=1.):
    return SparseMesh(2,torch.tensor([0]),torch.tensor([1]),torch.tensor([1]),torch.tensor([weight],dtype=dtype))

def engine(dtype=torch.float64,weight=1.,initial=None):
    if initial is None: initial=torch.zeros(1,2,dtype=dtype)
    return Engine(mesh(dtype,weight),Diffusion(2,[(0,1,.1)],dtype=dtype),initial)

def capture(e):
    return ([v.clone() for v in (e.x,e.energy,e.field,e.bound,e.available,e.memory)],
            e.history.snapshot(),e.now)

class TensorAdmission(unittest.TestCase):
    def assert_state_equal(self,e,s):
        v,h,t=capture(e); old,oh,ot=s
        self.assertEqual((h.cursor,h.ticks,t),(oh.cursor,oh.ticks,ot))
        self.assertTrue(torch.equal(h.buffer,oh.buffer))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(v,old)))

    def test_bad_drive_atomic_and_recovery(self):
        for dtype in (torch.float32,torch.float64):
            e=engine(dtype); good=torch.tensor([[.8,-.4]],dtype=dtype)
            e.tick(good); before=capture(e)
            for bad in (math.nan,math.inf,-math.inf):
                d=good.clone();d[0,0]=bad
                with self.assertRaises(ValueError):e.tick(d)
                self.assert_state_equal(e,before)
            e.tick(good)
            control=engine(dtype);control.tick(good);control.tick(good)
            self.assert_state_equal(e,capture(control))

    def test_finite_overflow_hidden_by_tanh_rejects(self):
        dtype=torch.float32; big=torch.finfo(dtype).max
        e=engine(dtype,big,torch.ones(1,2,dtype=dtype)); before=capture(e)
        with self.assertRaises(ValueError):e.tick(torch.full_like(e.x,big))
        self.assert_state_equal(e,before)

    def test_initial_and_dtype(self):
        with self.assertRaises(ValueError):engine(initial=torch.tensor([[0.,math.nan]],dtype=torch.float64))
        with self.assertRaises(ValueError):engine(initial=torch.tensor([[0.,1.1]],dtype=torch.float64))
        with self.assertRaises(ValueError):Engine(mesh(),Diffusion(2,[]),torch.zeros(1,2,dtype=torch.float64))

    def test_history_clock_mismatch_rejects(self):
        e=engine();e.history.push(e.x); before=capture(e)
        with self.assertRaises(ValueError):e.tick(e.x)
        self.assert_state_equal(e,before)

    def test_diffusion_bad_fields_and_empty_graph(self):
        for edges in ([],[(0,1,1.)]):
            d=Diffusion(2,edges,dtype=torch.float64)
            for dt in (0.,1.):
                for invalid in (-.1,math.nan,math.inf):
                    with self.assertRaises(ValueError):d.step(torch.tensor([[invalid,1.]],dtype=torch.float64),dt)
            with self.assertRaises(ValueError):d.step(torch.ones(1,2),1.)
        with self.assertRaises(ValueError):Diffusion(2,[(0,1,1e100)])
        torch.testing.assert_close(Diffusion(2,[(0,1,0.)]).step(torch.ones(1,2),1e300),torch.ones(1,2))

class HistoryAndContacts(unittest.TestCase):
    def test_lag_and_buffer_are_snapshots(self):
        h=RingHistory(3,torch.zeros(1,2));h.push(torch.ones(1,2))
        h.lag(1).fill_(99.);h.buffer.fill_(13.)
        self.assertEqual(h.ticks,1)
        torch.testing.assert_close(h.lag(1),torch.ones(1,2))

    def test_snapshot_restore_reset_and_bad_clock(self):
        h=RingHistory(3,torch.zeros(1,2))
        for t in range(7):h.push(torch.full((1,2),float(t)))
        s=h.snapshot();h.push(torch.ones(1,2)*100);h.reset()
        self.assertEqual(h.ticks,0);self.assertEqual(h.buffer.count_nonzero(),0)
        h.restore(s);self.assertEqual(h.ticks,7)
        torch.testing.assert_close(h.lag(1),torch.full((1,2),6.))
        with self.assertRaises(ValueError):h.restore(Snapshot(s.buffer,0,7))
        self.assertTrue(torch.equal(h.buffer,s.buffer))
        s.buffer.fill_(42);self.assertNotEqual(float(h.lag(1)[0,0]),42.)
        before=h.snapshot()
        with self.assertRaises(ValueError):h.push(torch.full((1,2),math.nan))
        self.assertEqual(h.ticks,before.ticks);self.assertTrue(torch.equal(h.buffer,before.buffer))

    def test_duplicate_identity_and_delivery_time_weights(self):
        p=torch.tensor([0,0]);q=torch.tensor([1,1]);d=torch.tensor([1,1]);w=torch.tensor([.2,.3],dtype=torch.float64)
        m=SparseMesh(2,p,q,d,w);old=m.contacts()
        self.assertEqual(old.ids.tolist(),[0,1]);self.assertEqual(old.weight.tolist(),[.2,.3])
        self.assertEqual(m.groups[0][1]._nnz(),1)
        h=torch.tensor([[[1.,0.]]],dtype=w.dtype)
        self.assertAlmostEqual(float(m.deliver(h)[0,1]),.5)
        w.zero_();old.weight.fill_(99.);old.pre.fill_(1)
        replacement=m.with_weights(torch.tensor([.2,.7],dtype=w.dtype))
        self.assertEqual(replacement.contacts().ids.tolist(),[0,1])
        self.assertAlmostEqual(float(m.deliver(h)[0,1]),.5)
        self.assertAlmostEqual(float(replacement.deliver(h)[0,1]),.9)
        expected=RingHistory(1,h[0]);expected.push(h[0])
        self.assertAlmostEqual(float(expected.deliver(replacement)[0,1]),.9)

    def test_projection_overflow(self):
        big=torch.finfo(torch.float32).max
        with self.assertRaises(ValueError):SparseMesh(2,torch.tensor([0,0]),torch.tensor([1,1]),torch.tensor([1,1]),torch.tensor([big,big]))

class GraphAndGlia(unittest.TestCase):
    def test_canonical_permutation_and_strang_convergence(self):
        edges=[(0,1,.5),(1,2,.5)]
        start=[1.,0.,0.]
        L=torch.tensor([[-.5,.5,0.],[.5,-1.,.5],[0.,.5,-.5]],dtype=torch.float64)
        x=torch.tensor(start,dtype=torch.float64)
        exact=torch.matrix_exp(L)@x
        errors=[]
        for n in (1,2,4,8):
            ref=diffuse(start,edges,1.,substeps=n)
            reverse=diffuse(start,[(j,i,r) for i,j,r in reversed(edges)],1.,substeps=n)
            self.assertEqual(ref,reverse)
            out=Diffusion(3,edges,dtype=x.dtype).step(x[None],1.,substeps=n)[0]
            torch.testing.assert_close(out,torch.tensor(ref,dtype=x.dtype),rtol=0,atol=2e-15)
            self.assertAlmostEqual(sum(ref),1.,places=14)
            self.assertGreaterEqual(min(ref),0.)
            errors.append(float(torch.linalg.vector_norm(out-exact)))
        for a,b in zip(errors,errors[1:]):self.assertGreater(a/b,3.8)

    def test_glial_held_interval_and_recovery(self):
        def run(dt):
            s=Domain()
            for _ in range(round(1000/dt)):s=step(s,.8,dt)
            return s
        self.assertEqual(run(1.),run(10.))
        self.assertEqual(run(1.),run(100.))
        self.assertEqual(step(Domain(),1.).calcium,0.)
        q=step(Domain(),.8,1000);q=step(q,0.,5000)
        self.assertGreater(q.energy,.99)
        self.assertLess(q.dserine,.001)
        with self.assertRaises(ValueError):step(Domain(),.8,1e300)

class DelayedCredit(unittest.TestCase):
    def test_strict_late_error_without_fresh_event(self):
        s=Synapse(.2,.2)
        s=scalar_step(s,1.,1.,0.,0.)
        self.assertEqual(s.weight,.2);self.assertGreater(s.fast,0.)
        for _ in range(4):s=scalar_observe(s,0.,0.)
        before=s
        positive=scalar_step(s,0.,0.,1.,1.,lr=.1)
        negative=scalar_step(s,0.,0.,1.,-1.,lr=.1)
        sham=scalar_step(Synapse(s.weight,s.anchor),0.,0.,1.,1.,lr=.1)
        self.assertGreater(positive.weight,.2);self.assertLess(negative.weight,.2)
        self.assertEqual(sham.weight,.2)
        self.assertEqual(s,before)

    def test_three_factor_scalar_tensor_random_parity(self):
        rng=random.Random(137);t=lambda x:torch.tensor(x,dtype=torch.float64)
        s=Synapse(.2,.2);w,anchor,imp,fast,slow=map(t,[.2,.2,0.,0.,0.])
        for i in range(600):
            pre,p=rng.random(),rng.random();err,da=rng.uniform(-1,1),rng.uniform(-1,1);energy=rng.random()
            if i%7==0:err=da=0.
            s=scalar_step(s,pre,p,err,da,lr=.03,energy=energy)
            w,fast,slow=tensor_step(w,anchor,imp,fast,slow,*map(t,[pre,p,err,da,energy]),lr=.03)
            self.assertAlmostEqual(float(w),s.weight,places=13)
            self.assertAlmostEqual(float(fast),s.fast,places=13)
            self.assertAlmostEqual(float(slow),s.slow,places=13)

    def test_tensor_late_pulse_sign_and_no_trace(self):
        t=lambda x:torch.tensor([x],dtype=torch.float64)
        w,a,i,f,s=map(t,[.2,.2,0.,0.,0.])
        f,s=tensor_observe(f,s,t(1.),t(1.))
        for _ in range(5):f,s=tensor_observe(f,s,t(0.),t(0.))
        self.assertGreater(float(tensor_apply(w,a,i,f,s,t(1.),t(1.),t(1.),lr=.1)),.2)
        self.assertLess(float(tensor_apply(w,a,i,f,s,t(1.),t(-1.),t(1.),lr=.1)),.2)
        self.assertEqual(float(tensor_apply(w,a,i,t(0.),t(0.),t(1.),t(1.),t(1.))),.2)
        self.assertEqual(float(w),.2)

    def test_tensor_bad_geometry_nonfinite(self):
        t=lambda x:torch.tensor([x],dtype=torch.float64)
        with self.assertRaises(ValueError):tensor_observe(t(0.),t(0.),t(math.nan),t(1.))
        with self.assertRaises(ValueError):tensor_observe(t(0.),t(0.),torch.ones(2,dtype=torch.float64),t(1.))
        with self.assertRaises(ValueError):scalar_observe(Synapse(.2,.2),1.,-1.)

class BudgetAndScheduler(unittest.TestCase):
    def test_hard_budget_debits_accepted_contact_updates_once(self):
        edges=[(0,1,1,0.)]*600
        m=Mesh(2,edges,lr=1.,budgeted=True)
        m.history[0][0]=1.;m.energy[1]=.05
        old=m.w[:];m.tick([0.,0.],[0.,1.],1.)
        r=m.last_receipt
        charge=float(Fraction(.1)*sum(abs(Fraction(a)-Fraction(b)) for a,b in zip(m.w,old)))
        self.assertEqual(r["charge"][1],charge)
        self.assertLessEqual(charge,r["budget"][1])
        self.assertAlmostEqual(r["after_debit"][1],r["before_debit"][1]-charge)
        self.assertAlmostEqual(m.energy[1],r["after_debit"][1])
        self.assertGreater(charge,0.)
        self.assertLess(sum(x>0 for x in m.w),len(edges))
        old=m.w[:];m.tick([0.,0.],None,0.)
        self.assertEqual(old,m.w);self.assertEqual(m.last_receipt["charge"],(0.,0.))

    def test_budget_random_exact_and_zero_utility(self):
        rng=random.Random(2026)
        for _ in range(250):
            d=[rng.uniform(-2,2) for _ in range(8)];u=[rng.random() for _ in d]
            d[0]=1.;u[0]=0.;e,f,c,r=rng.random(),rng.random(),rng.uniform(.001,2),rng.random()
            a,charge=allocate(d,u,e,f,c,r)
            exact=Fraction(c)*sum(Fraction(abs(v)) for v in a)
            self.assertLessEqual(exact,max(Fraction(0),Fraction(e)-Fraction(r)*Fraction(f)))
            self.assertEqual(charge,float(exact));self.assertEqual(a[0],0.)

    def test_scheduler_alias_and_extreme_unreachable(self):
        source=LazyState(0.,1.,10.)
        s=Scheduler([source],.5);source.target=0.;s.states[0].target=0.
        self.assertEqual(s.advance(7),[(7,0)])
        slow=Scheduler([LazyState(0.,1.,1e308)],.5)
        self.assertEqual(slow.advance(MAX_TICK),[])
        with self.assertRaises(ValueError):slow.advance(MAX_TICK+1)

    def test_scheduler_matches_dense_crossing(self):
        rng=random.Random(48)
        for _ in range(100):
            tau=rng.uniform(.1,100.);h=rng.uniform(.01,.99)
            s=LazyState(0.,1.,tau)
            exact=next(t for t in range(1,1000) if s.read(t)>=h)
            q=Scheduler([s],h)
            self.assertEqual(q.advance(exact-1),[])
            self.assertEqual(q.advance(exact),[(exact,0)])

class ScalarAtomicAndConsolidation(unittest.TestCase):
    def test_scalar_transport_abort(self):
        from unified_dynamics import Engine as ScalarEngine
        from temporal_connectome import Link
        e=ScalarEngine([[0.,0.],[0.,0.]],[[1,1],[1,1]],[])
        e.transport.emit(Link(1,1,1.7e308),1.)
        before=copy.deepcopy(vars(e.transport))
        with self.assertRaises(ValueError):e.tick([0.,1.7e308])
        self.assertEqual(vars(e.transport),before)
        self.assertEqual(e.x,[0.,0.])
        e.tick([0.,0.])
        self.assertEqual(e.transport.now,1)

    def test_consolidation_bounded_extreme_coefficients(self):
        from consolidation import step
        rng=random.Random(18)
        for _ in range(500):
            s=tuple(rng.uniform(-1,1) for _ in range(3));target=rng.uniform(-1,1)
            lo,hi=min(*s,target),max(*s,target)
            out=step(s,target,rng.random(),rng.random(),rng.random())
            self.assertTrue(all(lo-1e-15<=v<=hi+1e-15 for v in out))
        self.assertTrue(all(-1<=v<=1 for v in step((1.,-1.,-1.),-1.,1.,1.,0.)))

class Coloring(unittest.TestCase):
    def test_chain_two_colors_and_cached_step(self):
        from graph_chemistry import canonical_groups
        edges=[(i,i+1,.2) for i in range(127)]
        self.assertEqual(len(canonical_groups(128,edges)),2)
        d=Diffusion(128,edges,dtype=torch.float64)
        self.assertEqual(len(d._groups),2)
        x=torch.arange(128,dtype=torch.float64)[None]/128
        y=d.step(x,1)
        z=d.step(x,.5,substeps=1)
        ref=torch.tensor(diffuse(x[0].tolist(),edges,1.),dtype=x.dtype)
        torch.testing.assert_close(y[0],ref,rtol=0,atol=2e-15)
        self.assertTrue(torch.isfinite(z).all())
