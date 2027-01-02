"""Operator contracts only; no synthetic result is native skill evidence."""
import json,unittest
import numpy as np
from receptor import Receiver,DIM
from eligibility import permute_delta
from sealed_fiber import Fiber
from agn10b_transport import (Covector,Stable,JacobianPoint,metric_step,guard_for,
    steering,apply_atom,apply_stable,pack,MATCHED)
from agn10b_credit import acquire_zone,joint_screen,specs_for
from agn10b_audit import audit_actual

def axes(n=64,seed=12):
    r=np.random.default_rng(seed);a=r.normal(size=(n,3));a-=a.mean(0)
    u,v,c=np.linalg.qr(a)[0].T
    return r,u,c,np.sqrt(1-.35**2)*v+.35*c

def point(m=None,f=None,j=None,seed=12,budget=1.):
    r,u,c,d=axes(seed=seed);n=len(d);center=np.full(n,4.);base=(center+d).astype(np.float32)
    if m is None:m=np.full(n,.8)
    if f is None:f=np.eye(DIM)[0]
    if j is None:j=np.ones(n)
    def expected(y):return m+j*(np.asarray(y,float)-base)
    return JacobianPoint(u,c,d,center,1.,np.asarray(f,float),np.ones(n),r.normal(size=n),
        np.ones(n,bool),np.ones(n,bool),np.full(n,.05),budget,expected,lambda y:j.copy())

def atom(n=64,role=0,cell=0,risk=None,witness=None):
    if risk is None:risk=np.zeros(n,bool)
    if witness is None:witness=np.zeros(n,bool)
    return Covector(Receiver(.4*np.eye(n)[:,cell:cell+1],np.eye(DIM)[:,role:role+1]),risk,witness)

class Metric(unittest.TestCase):
    def test_exact_constrained_optimum(self):
        for n in (64,128):
            for seed in range(12):
                r,u,c,d=axes(n,seed);free=r.random(n)>.3;f=Fiber(d,u,c,free)
                j=np.exp(r.uniform(-4,2,n));q=r.normal(size=n)
                x,info=metric_step(f,j,q)
                self.assertTrue(np.all(x[~free]==0))
                self.assertLess(np.linalg.norm(f.tangent(x)-x),1e-8)
                # Independent dense orthogonal-nullspace solution.
                A=np.column_stack([f.U,f.axis[f.ids]])
                U,_,_=np.linalg.svd(A,full_matrices=True);N=U[:,A.shape[1]:]
                y=j[f.ids];H=y*y+info["ridge"];b=y*q[f.ids]
                z=N@np.linalg.solve(N.T@(H[:,None]*N),N.T@b)
                self.assertLess(np.linalg.norm(x[f.ids]-z),1e-7)
                self.assertGreaterEqual(info["objective"],-1e-10)
    def test_jacobian_can_reverse_frozen_error(self):
        r,u,c,d=axes();f=Fiber(d,u,c,np.ones(64,bool))
        v=f.steer(r.normal(size=64));q=2.+v
        j=np.where(v<0,8.,.01)
        frozen=f.steer(q);learn,_=metric_step(f,j,q);w=f.steer(learn)
        self.assertLess(float(q@(j*frozen)),0.)
        self.assertGreater(float(q@(j*w)),0.)
        j2=np.where(v>0,8.,.01)
        w2=f.steer(metric_step(f,j2,q)[0])
        self.assertLess(float(w@w2),.9)
    def test_zero_jacobian_abstains(self):
        p=point(j=np.zeros(64));x,g=apply_atom(p,atom(),np.zeros(64,bool),np.zeros(64,bool))
        self.assertEqual(g["chord"],0.)
        self.assertTrue(np.array_equal(x.direction,p.direction))
    def test_role_guard_and_context_precedence(self):
        m=np.full(64,.8);m[:3]=(.02,-.02,-.02)
        p=point(m=m);q=np.zeros(64);q[:3]=1
        role=np.zeros(64,bool);role[:3]=True;risk=np.zeros(64,bool);risk[2]=True
        t,_=guard_for(p,q,risk,role)
        self.assertFalse(t.fiber.free[0]);self.assertTrue(t.fiber.free[1]);self.assertFalse(t.fiber.free[2])
    def test_nonlinear_utility_and_locked_coordinates(self):
        p=point(j=np.linspace(.02,2.,64));p.opened[5]=False
        risk=np.zeros(64,bool);risk[5]=True
        q,s=apply_atom(p,atom(risk=risk),risk,np.zeros(64,bool))
        self.assertGreater(s["chord"],0.)
        self.assertGreater(s["utility"],0.)
        self.assertEqual(q.physical(q.direction)[5],p.physical(p.direction)[5])
        self.assertAlmostEqual(float(np.linalg.norm(q.direction)),1.,places=12)
        self.assertAlmostEqual(float(p.c@(q.direction-p.direction)),0.,places=12)
    def test_metabolic_gate(self):
        p=point(budget=0)
        q,g=apply_atom(p,atom(),np.zeros(64,bool),np.zeros(64,bool))
        self.assertEqual(g["chord"],0.)

class Memory(unittest.TestCase):
    def test_witness_and_roundtrip(self):
        s=Stable(64);w,ok,_=s.witness.extend([np.eye(DIM)[0]])
        self.assertTrue(ok)
        first=s.append(atom(),w)
        with self.assertRaises(ValueError):first.append(atom(role=0,cell=1),w)
        w2,ok,_=w.extend([np.eye(DIM)[1]]);self.assertTrue(ok)
        second=first.append(atom(role=1,cell=1,risk=np.ones(64,bool)),w2)
        p=point();x=apply_stable(p,first);y=apply_stable(p,second)
        self.assertTrue(np.array_equal(x.direction,y.direction))
        z=Stable.from_state(json.loads(json.dumps(second.state())))
        self.assertEqual(z.digest(),second.digest())
        self.assertTrue(np.array_equal(apply_stable(p,z).direction,y.direction))
    def test_matched_cohort(self):
        r=np.random.default_rng(42);n=64
        g=r.uniform(2,5,n);a=r.normal(size=(n,7));b=r.normal(size=7)
        ff=r.normal(size=(n,64));contacts=r.normal(size=(7,64))
        l=r.normal(size=(n,1));v=r.normal(size=(DIM,1));l*=.4/np.linalg.norm(l@v.T)
        risk=r.random(n)<.2;at=Covector(Receiver(l,v),risk,np.zeros(n,bool));base=Stable(n)
        maps=specs_for(base,at,at.receiver,17)
        j=np.linspace(.01,.1,n)
        ys,ang,d,diag=pack(g,a,b,ff,contacts,np.ones(n),maps,np.ones(n,bool),np.ones(n,bool),np.full(n,.03),1.,
            lambda x:2+j*np.asarray(x,float),lambda x:j)
        self.assertGreater(diag["stats"]["chord"],0.)
        norms=[np.linalg.norm(ys[k].astype(float)-ys["base"]) for k in MATCHED]
        self.assertLess(max(norms)-min(norms),3e-6)
        for k in maps:self.assertAlmostEqual(d[k],d["base"],places=5)
        self.assertGreater(diag["stats"]["expected_utility"]["learned"],0.)

def records():
    pairs=[]
    for phase in (1,2):
        for ctx in (0,1):
            rec=[]
            for role in (0,1):
                m=np.full(64,-.2);m[0]=(.025 if role==0 else -.025) if phase==1 else (-.008 if role==0 else -.015)
                m[2]=.04 if ctx else -.04
                f=np.zeros(DIM);f[0]=.7*(1 if role==0 else -1);f[1]=.4*ctx
                p=point(m,f)
                rec.append(dict(point=p,margin=m,spikes=m>0,slope=np.ones(64),feature=f,chemistry=.5,realized=p.expected))
            pairs.append(dict(phase=phase,zones={0:tuple(rec)}))
    return pairs

class Credit(unittest.TestCase):
    def test_paired_covector_and_joint_screen(self):
        rows=records();s=Stable(64);a,old,r=acquire_zone(rows,0,s)
        self.assertTrue(a.risk[2]);self.assertTrue(a.role[0]);self.assertGreater(r["eligible_slots"],0)
        self.assertGreater(r["paired_credit_slots"],r["eligible_slots"])
        self.assertGreater(a.receiver.norm,0.);self.assertLess(np.linalg.norm(a.receiver.respond(np.eye(DIM)[1])),1e-10)
        v=joint_screen(rows,[s],[a],[old],3)
        self.assertGreater(v["standalone"]["new_role_bits"],0)
        self.assertEqual(v["standalone"]["lost_role_bits"],0)
        self.assertEqual(v["standalone"]["context_lost"],0)
        self.assertTrue(v["passed"])
    def test_one_phase_no_credit(self):
        a,_,r=acquire_zone(records()[:2],0,Stable(64))
        self.assertEqual(a.receiver.rank,0)

class Audit(unittest.TestCase):
    def test_actual_direction_and_relative(self):
        rr=[]
        for i in range(4):
            q=np.array([1.,0.])*(1 if i%2==0 else -1);m=q*.2;g=np.array([3.,3.])
            for k in ("base","learned","static"):
                s=1 if k=="learned" else (-1 if k=="static" else 0)
                rr.append(dict(arm=k,tick=1,source=str(i),zones={0:dict(q=q,width=np.ones(2),valid=np.ones(2,bool),
                    margin=m+s*q*.1,g=g+s*q*.2)}))
        a=audit_actual(rr,("base","learned","static"))
        self.assertEqual(a["learned"]["endpoint_toward"],4);self.assertEqual(a["static"]["endpoint_away"],4)
        self.assertEqual(a["learned"]["relative_toward"],2);self.assertEqual(a["static"]["relative_away"],2)
        self.assertEqual(a["learned"]["changed_conductance_slots"],4)
        with self.assertRaises(RuntimeError):audit_actual(rr[:-1],("base","learned","static"))

if __name__=="__main__":unittest.main()
