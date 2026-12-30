import unittest
import copy
from multiconcept_cow import OuterMultiConceptCow,MultiConceptBinaryCow,stage_explicit_cow
from outer_hippo_retention import OuterHippocampusRetention,neural_pin,replay_pin,REPLAY
from transactional_retention import TransactionalRetention,full_pin
from test_outer_hippo_retention import owner,fixture,item

class MultiConceptTest(unittest.TestCase):
    def test_outer_exact_multi_metadata(self):
        a,x,permit=fixture();h=owner(seed=97,cap=8);q=owner(seed=97,cap=8)
        ref=OuterHippocampusRetention(h,a,2,2);fast=OuterMultiConceptCow(q,a,2,2)
        try:
            for i in range(1,33):
                args,kw=item(i)
                kw['concepts']=['A',f'B{i%4}',f'C{i%3}'] if i%2 else [f'C{i%3}',f'B{i%4}']
                tag=permit if i%3 else None
                if i==17:a.revoke(x);tag=None
                if i>17:tag=None
                self.assertEqual(ref.store(*args,permit=tag,**kw),fast.store(*args,permit=tag,**kw))
                self.assertEqual(full_pin(h.vsa_dht),full_pin(q.vsa_dht))
                self.assertEqual(neural_pin(h),neural_pin(q));self.assertEqual(replay_pin(h),replay_pin(q))
            before=fast.verify();root=q.vsa_dht.__dict__;refs=tuple(getattr(q,k)for k in REPLAY)
            args,kw=item(500);kw['concepts']=['A','B1','C1']
            for inj in ('after_dht','before_commit','after_dht_swap','after_replay_swap','after_policy_swap'):
                with self.assertRaises(ValueError):fast.store(*args,permit=None,inject=inj,**kw)
                self.assertEqual(fast.verify(),before);self.assertIs(q.vsa_dht.__dict__,root)
                self.assertTrue(all(getattr(q,k)is v for k,v in zip(REPLAY,refs)))
            for c in (['X']*2,['x'*257],['new'+str(i)for i in range(16)]):
                kw['concepts']=c
                with self.assertRaises(ValueError):fast.store(*args,permit=None,**kw)
                self.assertEqual(fast.verify(),before)
        finally:ref.close();fast.close();a.close()

    def test_actual_inner_injection_and_unexpected_proxy(self):
        a,x,permit=fixture();h=owner(cap=8).vsa_dht;q=MultiConceptBinaryCow(h,a,2,2)
        try:
            for i in range(5):
                codes=[tuple((j+i+k)%64 for k in range(16))for j in range(4)]
                q.store(codes,.8,permit,native_metadata=(.2,['A','B','C']))
            before=q.verify();root=h.__dict__
            for point in ('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
                with self.assertRaises((ValueError,TypeError,AttributeError)):
                    q.store(codes,.5,permit,inject=point,native_metadata=(.3,['A','B']))
                self.assertEqual(q.verify(),before);self.assertIs(h.__dict__,root)
            stage,finish=stage_explicit_cow(h,codes,None,['A','B'])
            with self.assertRaises(TypeError):stage.concept_adj['C']['unexpected']=1.
            self.assertEqual(q.verify(),before)
        finally:q.close();a.close()
