import unittest
from dataclasses import replace
from .bulk import transact
from .dispatch import Policy
from ..purple_delta_source_20270101.test_delta import fixture,V,W
from ..purple_delta_source_20270101.source import Source
from ..purple_delta_source_20270101.memory import Pair,Memory
from ..purple_delta_source_20270101.persistent import put

class Tests(unittest.TestCase):
    def assert_pair(self,a,b):
        self.assertEqual(a.source.head,b.source.head)
        self.assertEqual(a.memory.seal,b.memory.seal)
    def test_exact_generation_all_routes(self):
        pair,keys=fixture();events=[(k,g,1,W) for k in keys[:4] for g in ("local","group-"+str(k[0]))]
        a,_=pair.transact(events,pair.source.head)
        b,_=transact(pair,events,pair.source.head)
        self.assert_pair(a,b)
        policy=Policy(.1,(1,))
        c,metrics=policy.transact(pair,events,pair.source.head)
        self.assertEqual(metrics["route"],"bulk")
        self.assert_pair(a,c)
        self.assertEqual(pair.source.epoch+1,c.source.epoch)
        for i in range(2,8):
            self.assertIs(pair.memory.tile(i),c.memory.tile(i))
            self.assertIs(pair.source.tile(i),c.source.tile(i))
    def test_group_revoke_and_compaction(self):
        pair,keys=fixture()
        for group in ("group-3","local"):
            a,_=pair.revoke_group(group,pair.source.head)
            b,_=transact(pair,None,pair.source.head,group=group)
            self.assert_pair(a,b)
        # 2 distinct changes with overlay cap=1 force compact.
        a,_=pair.transact([(keys[0],g,1,W) for g in ("local","group-0")],pair.source.head)
        b,_=transact(pair,[(keys[0],g,1,W) for g in ("local","group-0")],pair.source.head)
        self.assert_pair(a,b)
        ev=[(keys[1],g,1,W) for g in ("local","group-0")]
        a,_=a.transact(ev,a.source.head);b,metrics=transact(b,ev,b.source.head)
        self.assertEqual(metrics["mmetrics"]["compacted"],1);self.assert_pair(a,b)
    def test_rollback_stale_bad_shape(self):
        pair,keys=fixture();head=pair.source.head
        with self.assertRaises(ValueError):transact(pair,[(keys[0],"local",99,W)],head)
        with self.assertRaises(ValueError):transact(pair,[(keys[0],"local",1,W)],"stale")
        # Source valid, memory rejects out-of-shape field. No publish.
        with self.assertRaises(ValueError):
            transact(pair,[((0,0,0,9),g,0,W) for g in ("local","group-0")],head)
        self.assertEqual(pair.source.head,head)
    def test_raw_tamper_refused(self):
        pair,keys=fixture();s=pair.source;t=s.tile(0)
        changed=replace(t,rows=(replace(t.rows[0],value=W),*t.rows[1:]))
        root,_=put(s.root,0,s.depth,changed,t.seal)
        bad=Pair(replace(s,root=root),pair.memory)
        with self.assertRaises(ValueError):
            transact(bad,[(keys[0],"local",1,W)],bad.source.head)
    def test_origin_and_reverse_collision(self):
        s=Source.create("lab",depth=2,shard_cap=8)
        pair=Pair(s,Memory.build(s,(1,1,1,4),strategy="flat"))
        ev=[((0,0,0,0),g,0,V,"atlas-pin-"+g) for g in ("a","b")]
        a,_=pair.transact(ev,s.head);b,_=transact(pair,ev,s.head)
        self.assert_pair(a,b)
        ev2=[((0,0,0,0),"a",1,W,"atlas-pin-a-new")]
        a,_=a.transact(ev2,a.source.head);b,_=transact(b,ev2,b.source.head)
        self.assert_pair(a,b)
    def test_selection_before_execution(self):
        pair,keys=fixture();p=Policy(.5,(1,2))
        self.assertEqual(p.select(pair,[(keys[0],"local",1,W)])[0],"delta")
        self.assertEqual(p.select(pair,None,group="local")[0],"bulk")
        self.assertEqual(p.select(pair,None,group="group-3")[0],"delta")
        with self.assertRaises(ValueError):Policy(float("nan"),(1,))
        with self.assertRaises(ValueError):p.transact(pair,[(keys[0],"local",1,W)],pair.source.head,group="local")
        with self.assertRaises(ValueError):p.transact(pair,None,pair.source.head)
if __name__=="__main__":unittest.main()
