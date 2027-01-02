import json,unittest
import numpy as np
from receptor import Receiver,DIM
from eligibility import acquire as acquire_hard
from consolidation import (Memory,Witness,FastReceiver,matrix,propose,
                           constrained_compress,metabolic_budget,WITNESS_CAP)
from fast_eligibility import acquire_fast,provisional_teacher
from homeostatic_gate import promotion

class Contracts(unittest.TestCase):
    def setUp(self):
        self.n=24;self.e=np.eye(DIM);self.r=np.random.default_rng(42)
    def block(self,ids,values):
        return Receiver(np.eye(self.n)[:,ids]*values,self.e[:,ids])
    def test_exact_locked_image_compression(self):
        s=self.block([0,1,2,3],np.array([.05,.04,.2,.3]))
        witness,ok,e=Witness.empty().extend(self.e[[0,1]])
        self.assertTrue(ok)
        mem=Memory(s,witness)
        d=self.block([4,5],np.array([.5,.4]))
        fast,compact,naive,receipt=propose(mem,d,.8)
        self.assertEqual(fast.rank,6);self.assertEqual(compact.rank,4);self.assertEqual(naive.rank,4)
        self.assertGreater(receipt["compression_loss"],.1)
        self.assertLess(receipt["protected_error"],1e-10)
        self.assertGreater(receipt["naive_protected_error"],.01)
        np.testing.assert_allclose(matrix(compact)@witness.basis,matrix(s)@witness.basis,atol=1e-12)
        self.assertGreater(np.linalg.norm(compact.respond(self.e[4])),.2)
        self.assertGreater(np.linalg.norm(matrix(fast)-matrix(compact)),.1)
        self.assertLessEqual(compact.norm,2.)
    def test_random_rotations_preserve_image_not_coordinates(self):
        for seed in range(16):
            r=np.random.default_rng(seed);n=64 if seed<8 else 128
            left=np.linalg.qr(r.normal(size=(n,6)),mode="reduced")[0]
            right=np.linalg.qr(r.normal(size=(DIM,6)),mode="reduced")[0]
            s=Receiver(left[:,:4]*np.array([.03,.04,.22,.31]),right[:,:4])
            d=Receiver(left[:,4:]*np.array([.51,.41]),right[:,4:])
            w,ok,_=Witness.empty().extend(right[:,:2].T)
            self.assertTrue(ok)
            f,c,b,receipt=propose(Memory(s,w),d,.8)
            self.assertEqual(f.rank,6);self.assertEqual(c.rank,b.rank,4)
            self.assertLess(receipt["protected_error"],1e-9)
            self.assertGreater(receipt["naive_protected_error"],.01)
            self.assertGreaterEqual(receipt["compression_loss"]+1e-10,np.linalg.norm(matrix(f)-matrix(b)))

    def test_repeated_consolidation_without_rank_growth(self):
        m=Memory.empty(self.n)
        for i in range(3):
            old=m
            d=self.block([2*i,2*i+1],np.array([.3,.25]))
            fast,compact,naive,r=propose(m,d,.8)
            # A synthetic witnessed input per stage; not a native skill.
            w,ok,err=m.witness.extend(self.e[[2*i]])
            self.assertTrue(ok);self.assertLess(err,1e-10)
            m=m.promote(compact,w,True)
            self.assertLessEqual(m.stable.rank,4)
            self.assertEqual(m.generation,i+1)
            np.testing.assert_allclose(matrix(m.stable)@old.witness.basis,matrix(old.stable)@old.witness.basis,atol=1e-12)
        self.assertEqual(m.witness.rank,3)
        self.assertGreater(np.linalg.norm(m.stable.respond(self.e[4])),.01)
    def test_immutable_capacity_and_persistence(self):
        w,ok,_=Witness.empty().extend(self.e[:WITNESS_CAP])
        self.assertTrue(ok);self.assertEqual(w.rank,WITNESS_CAP)
        blocked,ok,_=w.extend(self.e[[WITNESS_CAP]])
        self.assertFalse(ok);self.assertIs(blocked,w)
        m=Memory(self.block([0],[.2]),w,5)
        r=Memory.from_state(json.loads(json.dumps(m.state(),allow_nan=False)))
        self.assertEqual(m.digest(),r.digest())
        self.assertEqual(m.nbytes,r.nbytes)
        self.assertIs(m.promote(Receiver.zero(self.n),Witness.empty(),False),m)
        with self.assertRaises(ValueError):m.promote(Receiver.zero(self.n),w,True)
        with self.assertRaises(ValueError):m.promote(m.stable,Witness.empty(),True)
        self.assertFalse(m.witness.basis.flags.writeable)
    def test_metabolic_gate_and_protected_saturation(self):
        m=Memory.empty(self.n);d=self.block([0,1],np.array([.5,.4]))
        self.assertEqual(metabolic_budget(0.)["rank"],0)
        self.assertEqual(metabolic_budget(.1)["rank"],1)
        self.assertEqual(metabolic_budget(.7)["rank"],2)
        zero,compact,_,r=propose(m,d,0.)
        self.assertIs(compact,m.stable);self.assertFalse(r["changed"])
        f,c,_,r=propose(m,d,.1);self.assertEqual(f.rank,1)
        self.assertLessEqual(c.norm,.32+1e-10)
        w,_,_=m.witness.extend(self.e[[0,1]])
        locked=Memory(d,w)
        _,c,_,r=propose(locked,d,.8)
        self.assertIs(c,locked.stable);self.assertFalse(r["changed"])
    def test_homeostasis_releases_only_unsealed_energy(self):
        old=self.block([0,1],np.array([.8,1.5]))
        w,_,_=Witness.empty().extend(self.e[[0]])
        m=Memory(old,w)
        d=self.block([2],[.4])
        fast,c,_,r=propose(m,d,.1)
        self.assertLess(r["free_scale"],1.)
        self.assertLessEqual(c.norm,metabolic_budget(.1)["norm_cap"]+1e-10)
        np.testing.assert_allclose(c.respond(self.e[0]),old.respond(self.e[0]),atol=1e-12)
        self.assertLess(np.linalg.norm(c.respond(self.e[1])),np.linalg.norm(old.respond(self.e[1])))
        self.assertGreater(np.linalg.norm(c.respond(self.e[2])),0.)
        # A proposed reduction does not change committed memory.
        self.assertEqual(m.stable.digest(),old.digest())

    def test_soft_teacher_causal_and_weak(self):
        def p(ph,a,b):return dict(phase=ph,zones={0:(dict(spikes=np.array(a)),dict(spikes=np.array(b)))})
        a=p(1,[1,0,0],[0,1,0]);b=p(2,[1,0,0],[0,1,0]);c=p(3,[0,1,0],[1,0,0])
        np.testing.assert_array_equal(provisional_teacher([a],1,0,3),0.)
        np.testing.assert_array_equal(provisional_teacher([a,b],1,0,3),[.5,-.5,0])
        np.testing.assert_array_equal(provisional_teacher([a,b,c],1,0,3),0.)
    def test_soft_eligibility_is_not_durable_write(self):
        n=self.n;f=self.e[0];h=self.e[1]
        def receipt(feature,spikes):
            return dict(feature=feature,spikes=spikes,margin=np.zeros(n),slope=np.ones(n),sd=np.full(n,.05),
                open=np.ones(n,bool),radius=1.,angle=.60,chemistry=.5,basis=np.empty((n,0)))
        a=np.zeros(n);b=np.zeros(n);a[0]=1;b[1]=1
        pairs=[dict(phase=ph,zones={0:(receipt(f,a),receipt(h,b))}) for ph in (1,2)]
        m=Memory.empty(n);d,r=acquire_fast(pairs,[m]);hard,_,_=acquire_hard(pairs,1,n,[[]])
        self.assertEqual(hard[0].rank,0);self.assertGreater(d[0].norm,.1)
        self.assertAlmostEqual(r[0]["confidence"],.5)
        self.assertAlmostEqual(d[0].norm,.4);self.assertEqual(m.generation,0)
    def test_admission_rejects_vacuous_old_and_excess_cost(self):
        def panel(load=1.,ret=2,context=(5,5),gain=.1):
            rows=[]
            for ph in (1,2):
                met=dict(base=dict(mean_score=0.,load=1.,atp_drop=.001))
                for k in ("fast","compact","naive","hard"):met[k]=dict(mean_score=gain,load=load,atp_drop=.001)
                rows.append(dict(phase=ph,group=0,metrics=met,context_retention={k:context for k in met},
                    retention={k:dict(spike_exact=4,mesh_exact=4,total=4,old_distinct_pairs=ret) for k in met}))
            return dict(rows=rows)
        a=panel();self.assertTrue(promotion(a,a,[0],True,True)["admitted"])
        self.assertFalse(promotion(a,panel(ret=0),[0],True,True)["admitted"])
        self.assertFalse(promotion(panel(load=1.1),a,[0],True,True)["admitted"])
        self.assertFalse(promotion(panel(context=(4,5)),a,[0],True,True)["admitted"])
        self.assertFalse(promotion(panel(gain=0.),a,[0],True,True)["admitted"])
        self.assertFalse(promotion(a,a,[0],True,False)["admitted"])

if __name__=="__main__":unittest.main()
