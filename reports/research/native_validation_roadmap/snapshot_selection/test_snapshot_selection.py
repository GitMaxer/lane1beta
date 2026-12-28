import itertools,random,unittest
from dataclasses import replace
from snapshot_selection import (Item,Fact,Measured,DetachedLedger,make_plan,solve,baseline,PACK_MIN,MAX_TICKETS,MAX_ALIAS_REFS)
B=PACK_MIN
H="a"*64
J="b"*64

def facts():
    return [Fact("a","obj-a","st-a",B,B,0,H,"u_syn"),
            Fact("b","obj-b","st-b",B,B,1,H,"eligibility")]

def table():
    return [Measured("a",H,B,100,1000,10),Measured("b",H,B,20,100,10)]

class SelectTests(unittest.TestCase):
    def test_exact_beats_density_unequal_synthetic(self):
        items=[Item("a",6,1,7,0),Item("b",5,1,6,0),Item("c",5,1,6,0)]
        self.assertEqual(solve(items,10)["selected"],("b","c"))
        # Greedy density case deliberately requires a different geometry.
        items=[Item("a",6,1,13,0),Item("b",5,1,10,0),Item("c",5,1,10,0)]
        self.assertEqual(solve(items,10)["selected"],("b","c"))
        self.assertEqual(baseline(items,10,"greedy_density")["selected"],("a",))
    def test_brute_force_oracle(self):
        rng=random.Random(71)
        for _ in range(70):
            items=[Item(str(i),rng.randint(1,20),rng.randint(1,20),rng.randint(0,40),rng.randint(0,20)) for i in range(8)]
            cap=rng.randint(0,70)
            candidates=[]
            for n in range(9):
                for sub in itertools.combinations(items,n):
                    w=sum(x.raw_bytes for x in sub);g=sum(x.benefit for x in sub)
                    if w<=cap:candidates.append((-g,w,tuple(x.key for x in sub)))
            want=min(candidates)
            got=solve(items,cap)
            self.assertEqual((-got["predicted_guarded_packet_saving_ns"],got["unique_raw_bytes"],got["selected"]),want)
    def test_zero_full_and_negative(self):
        items=[Item("a",B,100,20,0),Item("b",B,4,0,20)]
        self.assertEqual(solve(items,0)["selected"],())
        self.assertEqual(solve(items,2*B)["selected"],("a",))
        self.assertEqual(baseline(items,B,"all_or_none")["selected"],())
        self.assertEqual(baseline(items,2*B,"all_or_none")["selected"],("a","b"))
    def test_cap_schema(self):
        with self.assertRaises(ValueError):solve([Item("a",2,1,3,0)],2,state_cap=1)
        with self.assertRaises(ValueError):solve([Item("a",True,1,1,0)],2)
        with self.assertRaises(ValueError):solve([Item("a",2,1,1,0),Item("a",2,1,1,0)],2)
    def test_payload_not_raw_minus_compressed(self):
        r=solve([Item("a",B,B-1,100,1)],B-1)
        self.assertEqual(r["selected"],()) # 1-byte delta is insufficient
        self.assertEqual(r["compressed_payload_bytes"],B-1)

class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.l=DetachedLedger("owner","nonce",2*B)
        self.f=facts();self.t=table()
    def p(self,f=None,t=None):
        return make_plan(self.l,"owner","nonce",self.f if f is None else f,self.t if t is None else t)
    def test_repeated_object_once_distinct_content_not_dedup(self):
        p=self.p(self.f+[replace(self.f[0],path="nested-alias",selected_path=False)])
        self.assertEqual(p["eligible_objects"],2)
        self.assertEqual(p["selection"]["unique_raw_bytes"],2*B)
        self.assertEqual(p["selection"]["selected"],("obj-a","obj-b"))
    def test_distinct_view_alias_and_noneligible_alias_refused(self):
        for other in (replace(self.f[0],path="other",object_id="other"),
                      replace(self.f[0],path="other",object_id="other",selected_path=False)):
            self.assertEqual(self.p(self.f+[other])["status"],"packed")
        self.assertEqual(self.p([replace(self.f[0],safe_geometry=False),self.f[1]])["status"],"packed")
        self.assertEqual(self.p([replace(self.f[0],cpu=False),self.f[1]])["status"],"packed")
    def test_owner_nonce_and_version_hash_stale(self):
        p=self.p();bindings={"obj-a":"new-a","obj-b":"new-b"}
        self.assertFalse(self.l.reserve("wrong","nonce",p,self.f,self.t,bindings))
        self.assertFalse(self.l.reserve("owner","wrong",p,self.f,self.t,bindings))
        for changed in (replace(self.f[0],version=1),replace(self.f[0],digest=J),
                        replace(self.f[0],storage_id="other-storage")):
            self.assertFalse(self.l.reserve("owner","nonce",p,[changed,self.f[1]],self.t,bindings))
        self.assertEqual(self.l.live,0)
        self.assertTrue(self.l.reserve("owner","nonce",p,self.f,self.t,bindings))
    def test_unknown_stale_cost_keeps_stock(self):
        p=self.p([replace(self.f[0],digest=J),self.f[1]])
        self.assertEqual(p["selection"]["selected"],("obj-b",))
        self.assertEqual(p["eligible_objects"],2)
        self.assertEqual(p["known_cost_objects"],1)
    def test_overlapping_live_snapshots_and_views(self):
        self.l=DetachedLedger("owner","nonce",3*B)
        p=self.p();self.assertTrue(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"one","obj-b":"two"}))
        self.l.add_alias("one")
        q=self.p();self.assertEqual(q["selection"]["selected"],("obj-a",))
        self.assertTrue(self.l.reserve("owner","nonce",q,self.f,self.t,{"obj-a":"three"}))
        self.assertEqual(self.l.live,3*B);self.assertEqual(self.p()["status"],"packed")
        self.l.drop("one");self.assertEqual(self.l.live,3*B) # another alias alive
        self.l.end();self.assertEqual(self.l.live,3*B);self.assertEqual(self.p()["status"],"packed")
        self.l.drop("one");self.l.drop("two");self.l.drop("three")
        self.assertEqual(self.l.live,0);self.assertEqual(self.l.peak,3*B)
    def test_no_partial_admission_reused_ticket_and_invalid_ledger(self):
        p=self.p();self.assertFalse(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"same","obj-b":"same"}))
        self.assertEqual(self.l.live,0)
        self.assertTrue(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"a","obj-b":"b"}))
        self.l.drop("a");self.l.drop("b")
        p=self.p();self.assertFalse(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"a","obj-b":"new"}))
        self.assertEqual(self.l.live,0)
        self.assertFalse(self.l.drop("unknown"));self.assertEqual(self.p()["status"],"packed")
    def test_concurrent_plan_epoch_and_zero_budget(self):
        p=self.p();self.assertTrue(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"a","obj-b":"b"}))
        self.l.drop("a");self.l.drop("b")
        self.assertFalse(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"c","obj-b":"d"}))
        self.l=DetachedLedger("owner","nonce",0);self.assertEqual(self.p()["selection"]["selected"],())
    def test_lifetime_caps_fail_closed(self):
        self.l._seen.update("old-%d"%i for i in range(MAX_TICKETS))
        p=self.p();self.assertFalse(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"a","obj-b":"b"}))
        self.assertEqual(self.l.live,0)
        self.l=DetachedLedger("owner","nonce",2*B)
        p=self.p();self.assertTrue(self.l.reserve("owner","nonce",p,self.f,self.t,{"obj-a":"a","obj-b":"b"}))
        for _ in range(MAX_ALIAS_REFS-1):self.l.add_alias("a")
        with self.assertRaises(ValueError):self.l.add_alias("a")
        self.assertEqual(self.p()["status"],"packed")
        self.assertEqual(self.l.live,2*B)
    def test_malformed_same_object_receipt_refused(self):
        p=self.p(self.f+[replace(self.f[0],path="c",version=99)])
        self.assertEqual(p["status"],"packed")
if __name__=="__main__":unittest.main()

