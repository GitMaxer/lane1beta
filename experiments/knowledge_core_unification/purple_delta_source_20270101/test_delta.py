import unittest
from dataclasses import replace
from types import MappingProxyType
from .source import Source
from .memory import Memory,Pair
from .persistent import changed,put,put_many,seal
from ..purple_tt_consolidation_20270101.carrier import equivalent

V=(.25,.25,.5,10/63)
W=(.5,.1,.4,20/63)

def fixture():
    keys=[(i,0,0,k) for i in range(8) for k in range(2)]
    changes=[(k,g,0,V) for k in keys for g in ("local","group-"+str(k[0]))]
    s=Source.create("lab",depth=4,shard_cap=4)
    s,_=s.observe(changes,s.head)
    return Pair(s,Memory.build(s,(1,1,4,4),record_cap=4,overlay_cap=1,strategy="flat")),keys

class Tests(unittest.TestCase):
    def test_local_transaction_and_identity(self):
        pair,keys=fixture();key=keys[0]
        new,t=pair.transact([(key,"local",1,W),(key,"group-0",1,W)],pair.source.head)
        self.assertEqual(new.source.touched,(0,))
        self.assertEqual(changed(pair.source.root,new.source.root,4)[0],(0,))
        self.assertEqual(changed(pair.memory.root,new.memory.root,4)[0],(0,))
        for i in range(1,8):
            self.assertIs(pair.source.tile(i),new.source.tile(i))
            self.assertIs(pair.memory.tile(i),new.memory.tile(i))
        self.assertTrue(equivalent(new.memory.read_many([key],new.source)[0][1],W))
        self.assertEqual(pair.memory.read_many([key],new.source)[0][0],"stale")
        self.assertTrue(equivalent(pair.memory.read_many([key],pair.source)[0][1],V))
    def test_group_revoke_index(self):
        pair,keys=fixture()
        self.assertEqual(pair.source.group_tiles("group-2"),(2,))
        self.assertEqual(pair.source.group_tiles("local"),tuple(range(8)))
        new,counts=pair.revoke_group("group-2",pair.source.head)
        self.assertEqual(new.source.touched,(2,))
        self.assertEqual(new.source.group_tiles("group-2"),())
        self.assertEqual(new.memory.read_many([keys[4]],new.source)[0][0],"uncertain")
        self.assertEqual(new.memory.read_many([keys[-1]],new.source)[0][0],"observed")
        self.assertLess(counts["reverse_revoke_row_scans"],pair.source.stats()["receipts"])
    def test_atomic_rollback_two_failures(self):
        pair,keys=fixture(); head=pair.source.head
        with self.assertRaises(ValueError):
            pair.transact([(keys[0],"local",1,W),(keys[1],"local",99,W)],head)
        # Source valid, memory coordinates invalid. Neither published.
        with self.assertRaises(ValueError):
            pair.transact([((0,0,0,8),g,0,W) for g in ("local","group-0")],head)
        self.assertEqual(pair.source.head,head)
        self.assertTrue(equivalent(pair.memory.read_many([keys[0]],pair.source)[0][1],V))
    def test_stale_foreign_and_forged_delta(self):
        pair,keys=fixture();new,_=pair.source.observe([(keys[0],"local",1,W)],pair.source.head)
        with self.assertRaises(ValueError):
            pair.source.observe([(keys[0],"local",1,W)],"stale")
        with self.assertRaises(ValueError):
            pair.memory.refresh(pair.source,replace(new,touched=()))
        # Coherently reseal forged delta, still actual Merkle comparison rejects it.
        forged=Source._snapshot(new.namespace,new.epoch,new.parent,new.depth,new.shard_cap,new.group_cap,
                                new.root,new.reverse,())
        with self.assertRaises(ValueError):pair.memory.refresh(pair.source,forged)
        foreign=Source.create("foreign",depth=4)
        self.assertEqual(pair.memory.read_many(keys,foreign)[0][0],"stale")
    def test_revoke_reacquire_compaction(self):
        pair,keys=fixture();a,b=keys[:2]
        new,_=pair.transact([(a,g,1,None) for g in ("local","group-0")],pair.source.head)
        self.assertEqual(new.memory.read_many([a],new.source)[0][0],"revoked")
        nextp,metrics=new.transact([(b,g,1,W) for g in ("local","group-0")],new.source.head)
        self.assertEqual(metrics["mmetrics"]["compacted"],1)
        self.assertEqual(nextp.memory.read_many([a],nextp.source)[0][0],"revoked")
        self.assertTrue(equivalent(nextp.memory.read_many([b],nextp.source)[0][1],W))
        recovered,_=nextp.transact([(a,g,2,V) for g in ("local","group-0")],nextp.source.head)
        self.assertTrue(equivalent(recovered.memory.read_many([a],recovered.source)[0][1],V))
    def test_capacity_fail_closed(self):
        pair,keys=fixture()
        changes=[((0,0,0,k),g,0,W) for k in (2,3,4) for g in ("local","group-0")]
        with self.assertRaises(ValueError):pair.transact(changes,pair.source.head)
        self.assertEqual(pair.source.stats()["receipts"],32)
    def test_witness_tamper_and_raw_not_reblessed(self):
        pair,keys=fixture();s=pair.source;t=s.tile(0)
        # Alter witness cache without matching commitment: read refuses.
        view=dict(t.pin_view);view[keys[0]]=("observed","bad",b"bad")
        corrupt=replace(t,pin_view=MappingProxyType(view))
        root,_=put(s.root,0,s.depth,corrupt,t.seal)
        same_head=replace(s,root=root)
        self.assertEqual(pair.memory.read_many([keys[0]],same_head)[0][0],"interference")
        # Raw receipt tamper (cache untouched): committed old answer remains
        # readable from unchanged witness; any subsequent write validates raw.
        rows=(replace(t.rows[0],value=W),*t.rows[1:])
        corrupt=replace(t,rows=rows)
        root,_=put(s.root,0,s.depth,corrupt,t.seal)
        bad_raw=replace(s,root=root)
        self.assertTrue(equivalent(pair.memory.read_many([keys[0]],bad_raw)[0][1],V))
        with self.assertRaises(ValueError):bad_raw.observe([(keys[0],"local",1,W)],bad_raw.head)
    def test_batch_path_copy_equivalence(self):
        pair,_=fixture();tree=pair.source.root
        update={0:(None,""),1:(None,""),2:(None,"")}
        batch,n=put_many(tree,4,update)
        sequential=tree;count=0
        for i,(v,s) in update.items():
            sequential,c=put(sequential,i,4,v,s);count+=c
        self.assertEqual(seal(batch),seal(sequential))
        self.assertLess(n,count)
        self.assertEqual(changed(tree,batch,4)[0],(0,1,2))
    def test_reverse_hash_bucket_collision(self):
        # Distinct source names sharing the same reverse hash bucket must remain distinct.
        from collections import defaultdict
        from hashlib import sha256
        d=defaultdict(list)
        for i in range(400):d[sha256(f"src{i}".encode()).digest()[0]].append(f"src{i}")
        a,b=next(x[:2] for x in d.values() if len(x)>=2)
        s=Source.create("x",depth=2,shard_cap=2)
        new,_=s.observe([((0,0,0,0),a,0,V),((1,0,0,0),b,0,V)],s.head)
        self.assertEqual(new.group_tiles(a),(0,));self.assertEqual(new.group_tiles(b),(1,))
        revoked,_=new.revoke_group(a,new.head)
        self.assertEqual(revoked.group_tiles(a),());self.assertEqual(revoked.group_tiles(b),(1,))

if __name__=="__main__":unittest.main()
