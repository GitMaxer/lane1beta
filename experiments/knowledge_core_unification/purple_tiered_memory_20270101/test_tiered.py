import unittest
from dataclasses import replace
from .tiered import Ledger,Memory,tile_digest,memory_digest,value_signature,signature_matches
from .codec import Codec,immutable
from ..purple_tt_consolidation_20270101.carrier import equivalent

def fixture(cap=3,strategy="adaptive",overlay=1):
    val=(.2,.3,.5,10/63)
    keys=[(i,0,0,k) for i in range(2) for k in range(2)]
    events=[(k,g,0,val) for g in ("local-a","local-b") for k in keys]
    l=Ledger.create("lab").observe(events)
    m=Memory.build(l,(1,1,4,4),record_cap=cap,overlay_cap=overlay,strategy=strategy,cp_steps=8)
    return l,m,keys,val
class Tests(unittest.TestCase):
    def test_receipt_conflict_and_revoke(self):
        l,m,keys,v=fixture();k=keys[0];other=(.4,.4,.2,9/63)
        # One source cannot overwrite another.
        l2=l.observe([(k,"local-a",1,other)])
        self.assertEqual(m.read_many([k],l2)[0][0],"stale")
        m2,_=m.refresh(l2,cp_steps=8)
        self.assertEqual(m2.read_many([k],l2)[0][0],"uncertain")
        l3=l2.observe([(k,"local-b",1,other)])
        m3,_=m2.refresh(l3,cp_steps=8)
        self.assertTrue(equivalent(m3.read_many([k],l3)[0][1],other))
        l4=l3.observe([(k,"local-b",2,None)])
        m4,_=m3.refresh(l4,cp_steps=8)
        self.assertEqual(m4.read_many([k],l4)[0][0],"uncertain")
        l5=l4.observe([(k,"local-a",2,None)])
        m5,_=m4.refresh(l5,cp_steps=8)
        self.assertEqual(m5.read_many([k],l5)[0][0],"revoked")
        self.assertEqual(m5.read_many([keys[-1]],l5)[0][0],"observed")
    def test_cow_compaction(self):
        l,m,keys,v=fixture(overlay=0);k=keys[0];other=(.4,.4,.2,9/63)
        before=dict(m.tiles)
        l2=l.observe([(k,g,1,other) for g in ("local-a","local-b")])
        m2,comp=m.refresh(l2,cp_steps=8)
        self.assertEqual(comp,(0,));self.assertIs(dict(m2.tiles)[1],before[1])
        self.assertEqual(dict(m2.tiles)[0].overlay,())
        self.assertTrue(equivalent(m2.read_many([k],l2)[0][1],other))
        self.assertEqual(m.read_many([k],l2)[0][0],"stale")
    def test_capacity_preserves_old(self):
        l,m,keys,v=fixture(cap=2,overlay=0)
        new=(0,0,0,2)
        l2=l.observe([(new,g,0,v) for g in ("local-a","local-b")])
        m2,_=m.refresh(l2,cp_steps=8)
        self.assertEqual(m2.read_many([new],l2)[0][0],"capacity")
        self.assertTrue(all(s=="observed" for s,_ in m2.read_many(keys,l2)))
        self.assertEqual(m2.read_many([(0,0,0,3)],l2)[0][0],"unknown")
    def test_global_tile_cap_and_reclaim(self):
        l,m,keys,v=fixture()
        m=Memory.build(l,(1,1,4,4),record_cap=3,overlay_cap=1,tile_cap=2,strategy="flat")
        third=(2,0,0,0)
        l2=l.observe([(third,g,0,v) for g in ("local-a","local-b")])
        m2,_=m.refresh(l2)
        self.assertEqual(m2.read_many([third],l2)[0][0],"capacity")
        self.assertEqual(len(m2.tiles),2)
        self.assertEqual(m2.rejected,1)
        l3=l2.observe([(k,g,1,None) for k in keys if k[0]==0 for g in ("local-a","local-b")])
        m3,_=m2.refresh(l3)
        self.assertEqual(m3.read_many([third],l3)[0][0],"observed")
        self.assertEqual(m3.read_many([keys[0]],l3)[0][0],"revoked")
        self.assertEqual(len(m3.tiles),2)
        self.assertIs(dict(m3.tiles)[1],dict(m2.tiles)[1])
    def test_foreign_and_tamper(self):
        l,m,keys,v=fixture()
        foreign=Ledger.create("foreign").observe([(keys[0],g,0,v) for g in ("local-a","local-b")])
        self.assertEqual(m.read_many(keys,foreign)[0][0],"stale")
        changed=replace(m,record_cap=22)
        self.assertEqual(changed.read_many(keys,l)[0][0],"interference")
        l2=l.observe([(keys[0],"local-a",1,v)])
        l3=l2.observe([(keys[0],"local-b",1,v)])
        with self.assertRaises(ValueError):m.refresh(l3)
        with self.assertRaises(ValueError):l.observe([(keys[0],"local-a",0,v)])
    def test_coherently_resealed_wrong_payload_refused(self):
        l,m,keys,v=fixture(strategy="flat")
        old=dict(m.tiles)
        t=old[0]
        arr=t.codec.arrays[0].copy();arr[0]=[.5,.25]
        codec=Codec("flat",(immutable(arr),t.codec.arrays[1]))
        altered=replace(t,codec=codec,seal=tile_digest(t.shape,t.pins,codec,t.overlay))
        newtiles=tuple(sorted({**old,0:altered}.items()))
        forged=replace(m,tiles=newtiles,seal=memory_digest(m.namespace,m.source_head,m.epoch,m.shape,
            m.record_cap,m.overlay_cap,m.tile_cap,m.strategy,newtiles,m.rejected))
        self.assertTrue(forged.valid())  # integrity seal alone is insufficient
        self.assertEqual(forged.read_many([keys[0]],l)[0][0],"source_content_mismatch")
        self.assertEqual(forged.read_many([keys[-1]],l)[0][0],"observed")
        l2=l.observe([(keys[-1],"local-a",1,v)])
        forwarded,_=forged.refresh(l2)
        self.assertEqual(forwarded.read_many([keys[0]],l2)[0][0],"source_content_mismatch")
    def test_source_signature_tolerance(self):
        val=(.2,.3,.5,10/63)
        proof=value_signature("proof",val)
        self.assertTrue(signature_matches("proof",(.2+1e-13,.3-1e-13,.5,10/63),proof))
        self.assertFalse(signature_matches("proof",(.2+2e-8,.3-2e-8,.5,10/63),proof))
        self.assertFalse(signature_matches("foreign",val,proof))
        self.assertFalse(signature_matches("proof",(.2,.3,.5,11/63),proof))
    def test_distinct_source_identity(self):
        l=Ledger.create("lab").observe([((0,0,0,0),"a",0,(.2,.3,.5,10/63))])
        m=Memory.build(l,(1,1,1,4),cp_steps=8)
        self.assertEqual(m.read_many([(0,0,0,0)],l)[0][0],"uncertain")
        with self.assertRaises(ValueError):
            l.observe([((0,0,0,0),"a",1,(.2,.3,.5,10/63)),((0,0,0,0),"a",1,(.2,.3,.5,10/63))])

if __name__=="__main__":unittest.main()
