import asyncio, threading, unittest
import numpy as np
from bounded_factor import BoundedFactor,h
from test_hmce_identity_factor import witness

class CacheTests(unittest.TestCase):
    def test_exact_packed_eviction_and_reissue(self):
        for dim in (1,7,8,9,64,516,527):
            b=h.ib.IdentityBinding();a=BoundedFactor(b,9131,dim,max_entries=3,max_bytes=2*((dim+7)//8));ref=h.OpaqueIdentityFactor(b,9131,dim)
            o,p=witness(b,'s0',0,'id0','Alice');a.set_reference(o,p);ref.set_reference(o,p)
            receipts=[]
            for i in range(8):
                o,p=witness(b,f'w{i}',0,f'id{i}',f'Name{i}');r=a.issue(o,p);q=ref.issue(o,p);receipts.append((r,o,p))
                self.assertEqual((r.values,r.factor_sha),(q.values,q.factor_sha));self.assertEqual(a.issue(o,p).values,q.values)
                x=np.random.default_rng(i).normal(size=(3,dim)).astype(np.float32);x[0,0]=-0.
                self.assertEqual(a.apply(r,o,p,x).tobytes(),ref.apply(q,o,p,x).tobytes())
                self.assertLessEqual(a.stats()['entries'],2);self.assertLessEqual(a.stats()['packed_payload_bytes'],2*((dim+7)//8))
            self.assertTrue(a.current(*receipts[0]));self.assertEqual(a.stats()['evictions'],7)
    def test_alias_revocation_receipt_and_close(self):
        b=h.ib.IdentityBinding();a=BoundedFactor(b,9131,516);o,p=witness(b,'one',0,'id','Alice');r=a.issue(o,p);u,q=witness(b,'alias',0,'id','Alicia','receiver');z=a.issue(u,q)
        self.assertEqual(r.values,z.values);b.revoke('one',p);before=a.stats();self.assertFalse(a.current(r,o,p));self.assertEqual(before,a.stats());self.assertTrue(a.current(z,u,q));a.close();self.assertFalse(a.current(z,u,q))
        with self.assertRaises(ValueError):a.issue(u,q)
    def test_owner_task_thread_no_bypass(self):
        b=h.ib.IdentityBinding();a=BoundedFactor(b,9131,516);o,p=witness(b,'one',0,'id','Alice');r=a.issue(o,p);out=[]
        def t():out.append(a.current(r,o,p))
        t1=threading.Thread(target=t);t1.start();t1.join();self.assertEqual(out,[False])
        async def f():return a.current(r,o,p)
        self.assertFalse(asyncio.run(f()));self.assertTrue(a.current(r,o,p))
    def test_disabled_cache_and_corruption(self):
        b=h.ib.IdentityBinding();a=BoundedFactor(b,1,516,max_bytes=1);o,p=witness(b,'one',0,'id','Alice');r=a.issue(o,p);self.assertTrue(a.current(r,o,p));self.assertEqual(a.stats()['entries'],0)
        a=BoundedFactor(b,1,516);r=a.issue(o,p);key=next(iter(a._packed));v,d=a._packed[key];a._packed[key]=(bytes([v[0]^1])+v[1:],d)
        self.assertFalse(a.current(r,o,p));self.assertEqual(a.stats()['hits'],0)
    def test_bad_budget(self):
        b=h.ib.IdentityBinding()
        for x,y in [(0,1),(True,1),(1,0),(4097,1),(1,8388609)]:
            with self.assertRaises(ValueError):BoundedFactor(b,1,516,max_entries=x,max_bytes=y)
if __name__=='__main__':unittest.main()
