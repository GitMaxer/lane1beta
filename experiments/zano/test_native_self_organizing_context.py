import unittest
import torch
from native_self_organizing_context import LifecycleSession
from native_contextual_engrams import ContextualSession
from test_native_contextual_engrams import owner,chem
from contextual_engrams import FALLBACK


def drive(s,kind,credit):
    s.start_episode()
    sp=torch.zeros(2,1,12)
    if kind=="A":sp[1,0,8]=1.
    elif kind=="B":sp[1,0,9]=1.
    elif kind=="M":sp[1,0,8:10]=.5
    s.step(sp,torch.ones(2),chem(s.next_tick))
    sp.zero_()
    for _ in range(2):s.step(sp,torch.ones(2),chem(s.next_tick))
    d=s.bind_context()
    sp[0,0,1]=1.
    s.step(sp,torch.ones(2),chem(s.next_tick))
    sp.zero_()
    c=chem(s.next_tick);s.step(sp,torch.ones(2),c)
    r=s.reward(credit,c.plasticity_at(c.tick_id))
    return d,r


class NativeLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_native_mixture_recovery_dense_hybrid_exact(self):
        o=owner()
        a=LifecycleSession(o,"life_hybrid");b=LifecycleSession(o,"life_dense")
        c=torch.zeros(12);c[4]=1.;c[5]=-1.
        seq=("M","M","M","A","A","B","B","A","B","M","A","B")
        rs=[]
        for k in seq:
            d,x=drive(a,k,c if k=="A" else -c)
            e,y=drive(b,k,c if k=="A" else -c)
            self.assertEqual(d,e)
            self.assertEqual(x.base.working_sha256,y.base.working_sha256)
            self.assertEqual(x.base.native.actual_l2,y.base.native.actual_l2)
            rs.append(x)
        self.assertTrue(any(t.kind=="quarantine" and t.l1>0 for r in rs for t in r.transfers))
        self.assertEqual(len(a.contexts.active),2)
        self.assertEqual(rs[9].base.context.bank,FALLBACK)
        self.assertEqual(a.logical_steps,5*len(seq));self.assertEqual(a.total_updates,len(seq))
        self.assertEqual(o.total_updates,0)
        self.assertLess(a.store.retained_bytes,b.store.retained_bytes)

    def test_blind_native_matches_wave48(self):
        a=LifecycleSession(owner(),"life_hybrid")
        b=ContextualSession(owner(),"context_sparse")
        c=torch.zeros(12);c[4]=1.;c[5]=-1.
        for i in range(6):
            d,x=drive(a,"none",c if i%2 else -c)
            e,y=drive(b,"none",c if i%2 else -c)
            self.assertEqual(d.bank,FALLBACK);self.assertEqual(e.bank,FALLBACK)
            self.assertEqual(x.base.working_sha256,y.working_sha256)
        self.assertFalse(a.contexts.atoms)

    def test_eval_is_read_only_and_teacher_after_reward(self):
        s=LifecycleSession(owner(),"life_hybrid")
        c=torch.zeros(12);c[4]=1.;c[5]=-1.
        for k in ("A","A","B","B"):drive(s,k,c)
        digest=s.memory_digest()
        before=(s.total_updates,s.logical_steps)
        o=s.eval_owner()
        sp=torch.zeros(2,1,12);sp[1,0,8]=1.
        for _ in range(3):
            tick=o.last_tick_id+1;o.integrate(sp,torch.ones(2),chem(tick),tick);sp.zero_()
        d=s.eval_bind(o)
        self.assertGreaterEqual(d.bank,0)
        self.assertEqual(d.events,())
        self.assertEqual(s.memory_digest(),digest)
        self.assertEqual((s.total_updates,s.logical_steps),before)
