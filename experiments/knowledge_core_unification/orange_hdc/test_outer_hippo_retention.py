import copy
import threading
import unittest
import torch

from hmce_retention_qualification import CurrentHMCEGroups
from outer_hippo_retention import OuterHippocampusRetention, neural_pin, replay_pin, REPLAY
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus

def owner(seed=45,cap=4,replay=12):
    h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=32,n_ca3=16),seed=seed)
    h.vsa_dht=SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed+31)
    h.max_episodes=replay
    return h

def item(i):
    g=torch.Generator().manual_seed(i)
    ec=torch.randn(1,64,generator=g);dg=torch.randn(1,32,generator=g);ca3=torch.randn(1,16,generator=g)
    ctx=torch.randn(64,generator=g)
    return (ec,dg,ca3,0.3+(i%5)*0.1,0.17),dict(da_tag=.1,concepts=['actual-concept',f'concept-{i%3}'],language_payload=dict(query=ec.flatten(),target_ids=[i,0],key=f'episode-{i}'),context=ctx)

def put(obj,i,**kw):
    args,kwargs=item(i)
    return obj.store(*args,**kwargs,**kw) if type(obj)is OuterHippocampusRetention else obj.store_episode(*args,**kwargs)

def fixture():
    a=CurrentHMCEGroups('outer',('a','b','c'))
    x=a.observe('x',0,'a',b'entity[x] name[A] giver')
    y=a.observe('y',0,'b',b'entity[x] name[B] receiver')
    return a,x,a.qualify(y)

class TestOuter(unittest.TestCase):
    def test_native_outer_early_eviction_and_rollback(self):
        a,x,permit=fixture();h=owner();tx=OuterHippocampusRetention(h,a,1,1)
        try:
            self.assertTrue(put(tx,1,permit=permit));self.assertTrue(put(tx,2,permit=None))
            eid=h.episodes[1][5]['dht_episode_id']
            self.assertTrue(put(tx,3,permit=None));self.assertEqual(len(h.episodes),3)
            self.assertNotIn(eid,h.vsa_dht.episodes_vsa);self.assertNotIn('dht_episode_id',h.episodes[1][5]);self.assertEqual(h.episodes[1][5]['target_ids'],[2,0])
            self.assertEqual(h.vsa_dht.episode_to_concepts[h.episodes[0][5]['dht_episode_id']],['actual-concept','concept-1'])
            base=tx.verify();root=h.vsa_dht.__dict__;refs=tuple(getattr(h,k)for k in REPLAY)
            nrefs={k:id(v)for k,v in vars(h).items()if k not in REPLAY}
            for p in ('after_dht','before_commit','after_dht_swap','after_replay_swap','after_policy_swap'):
                with self.assertRaises(ValueError):put(tx,4,permit=permit,inject=p)
                self.assertEqual(tx.verify(),base);self.assertIs(h.vsa_dht.__dict__,root)
                self.assertTrue(all(getattr(h,k)is v for k,v in zip(REPLAY,refs)))
                self.assertEqual({k:id(v)for k,v in vars(h).items()if k not in REPLAY},nrefs)
            self.assertFalse(put(tx,3,permit=None));self.assertEqual(tx.verify(),base)
            bad,kw=item(9);kw['language_payload']['query']=torch.zeros(63)
            with self.assertRaises(ValueError):tx.store(*bad,permit=permit,**kw)
            self.assertEqual(tx.verify(),base)
            errors=[]
            def foreign():
                try:put(tx,4,permit=None)
                except ValueError:errors.append(True)
            t=threading.Thread(target=foreign);t.start();t.join();self.assertEqual(errors,[True])
            a.revoke(x)
            with self.assertRaises(ValueError):put(tx,4,permit=permit)
            self.assertTrue(put(tx,4,permit=None));self.assertEqual(tx.verify()['policy']['stale_historical'],1)
        finally:tx.close();a.close()

    def test_actual_refusal_does_not_append_outer_replay(self):
        a,x,permit=fixture();h=owner(cap=3);tx=OuterHippocampusRetention(h,a,1,1)
        try:
            # Three distinct observation groups are unnecessary: recent=1 still
            # allows qualified redundancy to evict, so set recent=2 and make
            # the first old group distinct through a new registered entity.
            tx.close();tx=OuterHippocampusRetention(h,a,2,1)
            p2=a.qualify(a.observe('z2',0,'b',b'entity[z] name[Z] receiver'))
            a.observe('z1',0,'a',b'entity[z] name[Z] giver')
            p2=a.qualify(a.observe('z3',0,'c',b'entity[z] name[Z] receiver'))
            a.observe('w1',0,'a',b'entity[w] name[W] giver')
            p3=a.qualify(a.observe('w2',0,'b',b'entity[w] name[W] receiver'))
            self.assertTrue(put(tx,1,permit=permit));self.assertTrue(put(tx,2,permit=p2));self.assertTrue(put(tx,3,permit=p3))
            base=tx.verify();self.assertFalse(put(tx,4,permit=None));self.assertEqual(tx.verify(),base)
        finally:tx.close();a.close()
