import dataclasses, threading, unittest
import numpy as np
import typed_geometry as v1
from cache_atlas import CachedAtlas64, observation_key, _NO_KEY, allocation_audit

def obs(i,rev=0,role='giver',ctx='lab',a='0.25',b='bright',path=('start','end'),low=-1):
    raw=bytearray()
    def token(s):
        start=len(raw);raw.extend(s.encode());x=v1.Span(start,len(raw));raw.extend(b' ');return x
    ident=token('obj'+str(i%4));aa=v1.AField('mass',token(a),low,1.0);bb=v1.BField('state','bright',b=='bright',token(b))
    rr=token(role);cc=token(ctx);pp=tuple(token(x)for x in path)
    return v1.Observation('src'+str(i),rev,bytes(raw),ident,(aa,),(bb,),rr,(cc,),pp)

def model_pair(cache_mode='full',**cache_kw):
    w=dict(seed=6011,min_fit_groups=2,min_cal_groups=2,max_coefficients=900)
    a=v1.TypedAtlas64(**w);b=CachedAtlas64(**w,cache_mode=cache_mode,**cache_kw)
    for i in range(16):
        for m in (a,b):m.observe(obs(i),split='fit'if i<8 else'cal')
    return a,b

class PerfTests(unittest.TestCase):
    def assert_receipt(self,a,b):
        self.assertEqual(a,b);self.assertEqual(a.typed_bytes,b.typed_bytes);self.assertEqual(a.vector_bytes,b.vector_bytes)
        self.assertFalse(b.typed.flags.writeable);self.assertFalse(b.vector.flags.writeable)
        self.assertEqual(len(b.vector_bytes),256)
        self.assertEqual(a.digest,b.digest)

    def test_exact_all_modes_and_receipts(self):
        for mode in ('code','typed','full'):
            a,b=model_pair(mode)
            self.assertEqual(a.fit(),b.fit());self.assertEqual(a.bridge_snapshot(),b.bridge_snapshot())
            self.assertTrue(b.verify_bridge_snapshot(a.bridge_snapshot()))
            g=np.random.default_rng(42)
            for x in (obs(0),obs(200),obs(201,b='!bright'),obs(202,path=('end','start'))):
                for base in (None,g.normal(size=64).astype(np.float32),np.zeros(64,np.float32)):
                    for variant in v1.VARIANTS:
                        r=a.encode(x,base,variant)
                        self.assert_receipt(r,b.encode(x,base,variant));self.assert_receipt(r,b.encode(x,base,variant))
            self.assertEqual(a.summary(),b.summary())
            stats=b.cache_stats()
            self.assertTrue(any(k.endswith('_hit')and val>0 for k,val in stats['tally'].items()))
    def test_changed_source_literal_schema_path_and_base(self):
        a,b=model_pair();a.fit();b.fit();q=np.arange(64,dtype=np.float32)
        srcs=[obs(101),obs(101,rev=1),obs(101,role='receiver'),obs(101,ctx='hall'),obs(101,path=('end','start')),
              obs(101,b='!bright'),obs(101,a='0.75'),obs(103)]
        receipts=[]
        for x in srcs:
            self.assert_receipt(a.encode(x,q),b.encode(x,q));receipts.append(b.encode(x,q).digest)
        self.assertEqual(len(set(receipts)),len(receipts))
        x=obs(101);old=b.encode(x,q,'adaptive');q[1]=-0.0
        self.assert_receipt(a.encode(x,q,'adaptive'),b.encode(x,q,'adaptive'))
        self.assertEqual(old,b.encode(x,np.arange(64,dtype=np.float32),'adaptive'))
        self.assert_receipt(a.encode(x,q[::-1],'adaptive'),b.encode(x,q[::-1],'adaptive'))
    def test_invalidation_on_observe_revoke_fit(self):
        a,b=model_pair();a.fit();b.fit()
        x=obs(99);b.encode(x);b.encode(x,variant='fixed')
        self.assertGreater(b.cache_stats()['entries'],0)
        for m in (a,b):m.observe(obs(0,rev=1,a='0.75'),'fit')
        self.assertEqual(b.cache_stats()['entries'],0)
        for m in (a,b):
            with self.assertRaises(ValueError):m.encode(x)
        self.assert_receipt(a.encode(x,variant='fixed'),b.encode(x,variant='fixed'))
        a.fit();b.fit();self.assertEqual(b.cache_stats()['entries'],0)
        self.assert_receipt(a.encode(x),b.encode(x));old=b.encode(x)
        a.revoke('src0',1);b.revoke('src0',1);self.assertEqual(b.cache_stats()['entries'],0)
        a.fit();b.fit();new=b.encode(x);self.assert_receipt(a.encode(x),new);self.assertNotEqual(old.model_sha,new.model_sha)
        b.encode(x)
        with self.assertRaises(ValueError):b.revoke('wrong',0)
        self.assertEqual(b.cache_stats()['entries'],0)
    def test_invalid_key_coercion_does_not_hit(self):
        a,b=model_pair();a.fit();b.fit()
        x=obs(1);b.encode(x)
        malformed=[
          dataclasses.replace(x,revision=True),
          dataclasses.replace(x,identity=v1.Span(True,x.identity.end)),
          dataclasses.replace(x,a=(dataclasses.replace(x.a[0],low=True),)),
          dataclasses.replace(x,b=(dataclasses.replace(x.b[0],present=1),)),
          dataclasses.replace(x,context=list(x.context)),
          dataclasses.replace(x,raw=bytearray(x.raw))]
        for y in malformed:
            self.assertIs(observation_key(y),_NO_KEY)
            for m in (a,b):
                with self.assertRaises(ValueError):m.encode(y)
        for q in (np.ones(63,np.float32),np.ones(64,np.float64),np.full(64,np.nan,np.float32)):
            for m in (a,b):
                with self.assertRaises(ValueError):m.encode(x,q)
        xa=obs(1,low=-1);xb=obs(1,low=-1.0)
        self.assertNotEqual(observation_key(xa),observation_key(xb))
        self.assert_receipt(a.encode(xa),b.encode(xa));self.assert_receipt(a.encode(xb),b.encode(xb))
    def test_public_tamper_no_cross_owner(self):
        a,b=model_pair();a.fit();b.fit();x=obs(99);base=np.ones(64,np.float32)
        r=b.encode(x,base)
        object.__setattr__(r,'digest','tamper')
        object.__setattr__(r.blocks[0],'norm',123)
        r2=b.encode(x,base);self.assert_receipt(a.encode(x,base),r2)
        object.__setattr__(r2.blocks[0],'sha','tamper')
        self.assert_receipt(a.encode(x,base),b.encode(x,base))
        l=b.layout;object.__setattr__(l,'identity',1);self.assertNotEqual(b.layout.identity,1)
        c=CachedAtlas64(seed=6013,min_fit_groups=2,min_cal_groups=2)
        self.assertEqual(c.cache_stats()['entries'],0)
        other=c.encode(x,base,variant='fixed')
        self.assertNotEqual(other.typed_bytes,b.encode(x,base,variant='fixed').typed_bytes)
        errors=[]
        def foreign():
            try:b.encode(x,base)
            except RuntimeError as e:errors.append(str(e))
        th=threading.Thread(target=foreign);th.start();th.join()
        self.assertEqual(len(errors),1)
    def test_bounded_eviction_and_oversize(self):
        for cap in (25000,1024):
            a,b=model_pair(max_entries=12,max_bytes=cap);a.fit();b.fit()
            for i in range(30,60):
                x=obs(i);q=np.ones(64,np.float32)*i
                self.assert_receipt(a.encode(x,q),b.encode(x,q))
                s=b.cache_stats();self.assertLessEqual(s['charged_bytes'],cap);self.assertLessEqual(s['entries'],12)
            t=b.cache_stats()['tally'];self.assertTrue(any(k.endswith('_evicted')or k.endswith('_oversize')for k in t))
    def test_allocation_actual_single_owner(self):
        a,b=model_pair();a.fit();b.fit();b.encode(obs(99))
        q=b.allocation_audit();p=allocation_audit(a)
        self.assertEqual(q['all_matrix_payload_bytes'],p['all_matrix_payload_bytes'])
        self.assertEqual(q['ledger'],p['ledger'])
        self.assertEqual(q['ledger']['rows'],16)
        self.assertGreater(q['ledger']['raw_unique_payload_bytes'],0)
        self.assertGreater(q['cache']['entries'],0)
        self.assertEqual(q['vector_bytes'],256)

if __name__=='__main__':unittest.main(verbosity=2)
