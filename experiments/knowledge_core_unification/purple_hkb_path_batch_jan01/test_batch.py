import unittest,json
from source31 import build,panel,writes,revoke,BRIDGE
from deep30strict import PathCue
from carrier29 import CarrierAdapter
from public29 import FactorPublic
from path31 import BridgePublic
from bench29 import theta
from batch import issue,verify,Cache

class Tests(unittest.TestCase):
    def make(self):
        w=build(80301,'persistent');a=CarrierAdapter(w,theta());p=BridgePublic(FactorPublic(a));q={k:PathCue(v)for k,v in panel(w).items()}
        return w,p,q
    def test_exact_batch_and_zero_cache(self):
        w,p,q=self.make();qs=(q['switch01'],q['two_switches012'],q['switch12'],q['role_mix'])
        plain=tuple(p.solve(x)for x in qs);got,m=issue(p,qs)
        self.assertEqual(plain,got);self.assertGreater(m['hits']['route'],0);self.assertGreater(m['hits']['bridge'],0);self.assertTrue(verify(got,p,qs))
        got0,m0=issue(p,qs,budget=0);self.assertEqual(got0,plain);self.assertEqual(m0['cache_heap'],0);self.assertGreater(m0['fallbacks'],0)
    def test_actual_bridge_revoke_stale_old_batch(self):
        w,p,q=self.make();qs=(q['switch01'],q['switch12']);raw,_=issue(p,qs)
        w['body'].write(revoke(w,'bridge-primary01'));p.sync_after_external()
        self.assertFalse(verify(raw,p,qs));fresh,_=issue(p,qs);self.assertEqual(fresh,tuple(p.solve(x)for x in qs))
        self.assertNotEqual(json.loads(fresh[0])['result']['status'],'candidate_only');self.assertEqual(json.loads(fresh[1])['result']['status'],'candidate_only')
    def test_pending_refusals_and_stale_cache(self):
        w,p,q=self.make();qs=(q['switch01'],q['alias_wrong_object']);cache=Cache(p.public.a,p.index,1<<20)
        c0,c1,_=w['axes'][0];w['body'].gate.combined_budget=w['body'].gate.allocation()['combined']
        w['body'].write(writes(w,'alias',c0,BRIDGE[1],c1,w['ys'][w['s1']],w['bf']['alias']));p.sync_after_external()
        with self.assertRaises(ValueError):cache.current()
        raw,m=issue(p,qs);self.assertEqual(raw,tuple(p.solve(x)for x in qs));self.assertTrue(all(json.loads(r)['status']=='pending_memory'for r in raw))
if __name__=='__main__':unittest.main()
