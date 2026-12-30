import asyncio,threading,unittest,dataclasses
import numpy as np
from batch_factor import BatchFactor,h,previous,_xnor,_unpack_many,_sign_pack,_observation_sha_after_validation
from test_hmce_identity_factor import witness

class BatchTests(unittest.TestCase):
    def test_exact_xnor_boundaries(self):
        rng=np.random.default_rng(42)
        for d in (1,7,8,9,16,63,64,65,516,527,2048,65536):
            a=rng.integers(0,2,d,dtype=np.int8)*2-1;b=rng.integers(0,2,d,dtype=np.int8)*2-1;p=_xnor(_sign_pack(a),_sign_pack(b),d)
            self.assertEqual(p,_sign_pack(a*b));self.assertEqual(_unpack_many([p],d)[0],(a*b).tobytes())
    def test_exact_scalar_chronology_allocation(self):
        for d in (1,9,64,516,527):
            for limit in (1,3):
                b=h.ib.IdentityBinding();rows=[witness(b,f's{i}',0,f'id{i%5}',f'Name{i}')for i in range(9)];a=BatchFactor(b,9131,d,max_entries=limit,max_bytes=limit*((d+7)//8));p=previous.BoundedFactor(b,9131,d,max_entries=limit,max_bytes=limit*((d+7)//8));o=h.OpaqueIdentityFactor(b,9131,d)
                for obj in (a,p,o):obj.set_reference(*rows[0])
                seq=[rows[i]for i in (0,1,1,2,6,7,7,0,1,3,4,0,6)]
                x=a.issue_many(seq);y=[p.issue(*r)for r in seq];z=[o.issue(*r)for r in seq]
                for u,v,w in zip(x,y,z):
                    for key in ('observation_sha','identity_digest','claim_sha','reference_digest','values','factor_sha','execution_permitted'):
                        self.assertEqual(getattr(u,key),getattr(v,key));self.assertEqual(getattr(u,key),getattr(w,key))
                    self.assertIs(u.pin,v.pin)
                self.assertEqual(list(a._packed.items()),list(p._packed.items()))
                for k,v in p.stats().items():self.assertEqual(a.stats()[k],v)
    def test_atomic_stale_and_corruption(self):
        b=h.ib.IdentityBinding();rows=[witness(b,f's{i}',0,f'id{i}',f'Name{i}')for i in range(4)];a=BatchFactor(b,1,516,max_entries=2);a.set_reference(*rows[0]);a.issue_many(rows[:2]);b.revoke('s1',rows[1][1]);before=(a.stats(),list(a._packed.items()),a._refpack)
        with self.assertRaises(ValueError):a.issue_many([rows[2],rows[1],rows[3]])
        self.assertEqual(before,(a.stats(),list(a._packed.items()),a._refpack))
        key=next(iter(a._packed));v,d=a._packed[key];a._packed[key]=(bytes([v[0]^1])+v[1:],d);before=(a.stats(),list(a._packed.items()))
        with self.assertRaises(ValueError):a.issue_many([rows[0],rows[2]])
        self.assertEqual(before,(a.stats(),list(a._packed.items())))
    def test_all_hit_exact_lru_and_corruption_atomic(self):
        b=h.ib.IdentityBinding();rows=[witness(b,f'w{i}',0,f'id{i}',f'Name{i}')for i in range(8)];a=BatchFactor(b,3,516,max_entries=8);o=previous.BoundedFactor(b,3,516,max_entries=8)
        for q in (a,o):q.set_reference(*rows[0]);[q.issue(*r)for r in rows]
        order=[rows[i]for i in (0,3,7,3,1,1,4,0)];ar=a.issue_many(order);or_=[o.issue(*r)for r in order];self.assertEqual([q.factor_sha for q in ar],[q.factor_sha for q in or_]);self.assertEqual(list(a._packed.items()),list(o._packed.items()));self.assertIs(ar[1].values,ar[3].values)
        key=next(k for k in a._packed if k[0]==ar[-1].identity_digest);v,d=a._packed[key];a._packed[key]=(v,bytes(32));before=(a.stats(),list(a._packed.items()))
        with self.assertRaises(ValueError):a.issue_many([rows[1],rows[3],rows[0]])
        self.assertEqual(before,(a.stats(),list(a._packed.items())))
    def test_no_alias_authority_or_false_current(self):
        b=h.ib.IdentityBinding();one=witness(b,'s0',0,'id','Alice');alias=witness(b,'s1',0,'id','Alicia','receiver');a=BatchFactor(b,7,516);r,q=a.issue_many([one,alias]);self.assertEqual(r.values,q.values);self.assertIs(r.values,q.values);self.assertNotEqual(r.observation_sha,q.observation_sha);self.assertIsNot(r.pin,q.pin)
        b.revoke('s0',one[1]);self.assertFalse(a.current(r,*one));self.assertTrue(a.current(q,*alias));self.assertFalse(a.current(q,*one))
        with self.assertRaises(ValueError):a.issue_many([(alias[0],one[1])])
        a.close();self.assertFalse(a.current(q,*alias))
    def test_full_typed_canonical_receipt_and_malformed_early(self):
        b=h.ib.IdentityBinding();raw='entity[k] name[Ána] giver 12 kg not warning archive route'.encode();span=lambda literal:h.tg.Span(raw.index(literal),raw.index(literal)+len(literal));obs=h.tg.Observation('full',0,raw,span('Ána'.encode()),(h.tg.AField('mass',span(b'12'),0,100,'kg'),),(h.tg.BField('pragmatics','warning',False,span(b'not warning')),),span(b'giver'),(span(b'archive'),),(span(b'route'),));p=b.register('full',0,'group',raw);r=b.explicit(obs,p);self.assertEqual(_observation_sha_after_validation(obs),obs.receipt_sha());a=BatchFactor(b,3,516);old=h.OpaqueIdentityFactor(b,3,516);x=a.issue_many([(obs,p)]*8);y=old.issue(obs,p);self.assertTrue(all(q.observation_sha==y.observation_sha and q.factor_sha==y.factor_sha for q in x));before=a.stats();bad=dataclasses.replace(obs,a=(h.tg.AField('mass',span(b'12'),20,100,'kg'),))
        with self.assertRaises(ValueError):a.issue_many([(obs,p),(bad,p)])
        self.assertEqual(before,a.stats())
    def test_boundary_and_owner(self):
        b=h.ib.IdentityBinding();row=witness(b,'s',0,'id','Alice');a=BatchFactor(b,7,516,max_batch=2,max_stage_bytes=516);before=a.stats()
        for rows in ([],[row]*2,[row]*3,iter([row]),[[row[0],row[1]]]):
            with self.assertRaises(ValueError):a.issue_many(rows)
        self.assertEqual(before,a.stats());r=a.issue(*row);result=[]
        def t():result.append(a.current(r,*row))
        tr=threading.Thread(target=t);tr.start();tr.join();self.assertEqual(result,[False])
        async def f():return a.current(r,*row)
        self.assertFalse(asyncio.run(f()));self.assertTrue(a.current(r,*row))
    def test_no_cache_and_reference_corruption(self):
        b=h.ib.IdentityBinding();row=witness(b,'s',0,'id','Alice');a=BatchFactor(b,7,516,max_bytes=1);a.set_reference(*row);r=a.issue_many([row,row]);self.assertEqual(r[0].values,r[1].values);self.assertEqual(a.stats()['entries'],0);self.assertEqual(a.stats()['misses'],2)
        p,d=a._refpack;a._refpack=(bytes([p[0]^1])+p[1:],d);before=a.stats()
        self.assertFalse(a.current(r[0],*row));self.assertEqual(before,a.stats())
if __name__=='__main__':unittest.main()
