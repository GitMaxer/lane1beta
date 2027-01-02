import json,unittest
import numpy as np
from receptor import *
from eligibility import *

class Contracts(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(42);self.n=32
    def feature(self):return unit(self.r.normal(size=DIM))
    def test_protected_rank_nonzero_and_restore(self):
        old=[self.feature() for _ in range(8)]
        G=self.r.normal(size=(self.n,DIM))
        d,r=truncated_delta(G,old,.2)
        self.assertEqual(d.rank,2);self.assertGreater(d.norm,.1)
        self.assertLess(r["protected_error"],1e-10)
        receiver=Receiver.zero(self.n).append(d,.7)
        state=Receiver.from_state(json.loads(json.dumps(receiver.state())))
        self.assertEqual(receiver.digest(),state.digest())
        f=self.feature();np.testing.assert_array_equal(receiver.respond(f),state.respond(f))
        for f in old:
            np.testing.assert_allclose(receiver.respond(f),0,atol=1e-10)
        self.assertAlmostEqual(permute_delta(d,11).norm,d.norm)
    def test_zero_and_full_protection(self):
        G=self.r.normal(size=(self.n,DIM))
        self.assertEqual(truncated_delta(G,np.eye(DIM),.3)[0].rank,0)
        self.assertEqual(truncated_delta(G,[],0)[0].rank,0)
    def test_event_teacher_crossfit_and_conflict(self):
        def p(ph,a,b):return {"phase":ph,"zones":{0:({"spikes":np.array(a)},{"spikes":np.array(b)})}}
        rows=[p(1,[1,0,0],[0,1,0]),p(3,[1,0,0],[0,1,0]),p(7,[0,0,1],[0,0,0])]
        np.testing.assert_array_equal(event_teacher(rows,7,0,3),[1,-1,0])
        np.testing.assert_array_equal(event_teacher(rows,1,0,3),[0,0,0])
        self.assertEqual(event_teacher([rows[0]],7,0,3).sum(),0)
    def test_native_plane_and_equal_angle(self):
        n=self.n;g=np.linspace(.6,1.4,n);a=self.r.normal(size=(n,7));b=self.r.normal(size=7)
        ff=self.r.normal(size=(n,64));c=self.r.normal(size=(7,64))*(np.arange(64)%7==np.arange(7)[:,None])
        d,_=truncated_delta(self.r.normal(size=(n,DIM)),[],.3)
        maps={"zero":Receiver.zero(n),"adapt":d,"perm":permute_delta(d,2)}
        y,t,ds,diag=receiver_pack(g,a,b,ff,c,np.ones(n),maps)
        self.assertGreater(t,0);self.assertLess(max(ds.values())-min(ds.values()),2e-6)
        for k,v in y.items():
            self.assertAlmostEqual(v.astype(float).sum(),g.sum(),places=5)
        Q=diag["basis"];np.testing.assert_allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-12)
        r=normal_residual(d.respond(diag["feature"]),Q)
        np.testing.assert_allclose(Q.T@r,0,atol=1e-12)
        # Role-context projection ratio unchanged by learned perpendicular component.
        base=diag["base_direction"];learn=diag["directions"]["adapt"]
        self.assertGreater(base@learn,1/np.sqrt(1+.55**2)-1e-10)
    def test_eligibility_no_future_and_closed(self):
        n=self.n;f=self.feature()
        rec=dict(margin=np.zeros(n),slope=np.ones(n),sd=np.full(n,.05),open=np.zeros(n,bool),
                 feature=f,radius=1.,angle=.6,chemistry=.5,basis=np.empty((n,0)))
        g,k=endpoint_gradient(rec,np.ones(n))
        self.assertEqual(k,0);self.assertEqual(np.linalg.norm(g),0)
        rec["open"][:]=True;t=np.zeros(n);t[0]=1;t[1]=-1
        g,k=endpoint_gradient(rec,t);self.assertEqual(k,2);self.assertGreater(np.linalg.norm(g),0)

    def test_acquisition_is_causal_and_keeps_old_feature(self):
        n=self.n;old=self.feature();f=self.feature();h=self.feature()
        def receipt(feature,spikes):
            return dict(feature=feature,spikes=spikes,margin=np.zeros(n),slope=np.ones(n),sd=np.full(n,.05),
                        open=np.ones(n,bool),radius=1.,angle=.60,chemistry=.5,basis=np.empty((n,0)))
        a=np.zeros(n);b=np.zeros(n);a[0]=1;b[1]=1
        pairs=[dict(phase=ph,zones={0:(receipt(f,a),receipt(h,b))}) for ph in (1,2,4,8)]
        d,raw,r=acquire(pairs,1,n,[[old]])
        self.assertGreater(d[0].norm,.1)
        self.assertGreater(r[0]["eligible_cells"],0)
        self.assertAlmostEqual(d[0].norm,raw[0].norm)
        np.testing.assert_allclose(d[0].respond(old),0,atol=1e-10)
        self.assertGreater(np.linalg.norm(d[0].respond(f)-d[0].respond(h)),1e-3)
        empty,_,_=acquire(pairs[:2],1,n,[[old]])
        self.assertEqual(empty[0].rank,0)

if __name__=="__main__":unittest.main()
