import dataclasses,unittest,copy
import numpy as np
import typed_geometry as v1
from cache_atlas import observation_key,_NO_KEY
from packed_cache import PackedAtlas64,packed_observation_key
from test_cache_atlas import obs
class P2(unittest.TestCase):
    def pair(self,mode='full',**cache):
        cfg=dict(seed=6011,min_fit_groups=2,min_cal_groups=2,max_coefficients=900)
        a=v1.TypedAtlas64(**cfg);b=PackedAtlas64(**cfg,packed_mode=mode,**cache)
        for i in range(16):
            for m in (a,b):m.observe(obs(i),split='fit'if i<8 else'cal')
        self.assertEqual(a.fit(),b.fit());self.assertEqual(a.bridge_snapshot(),b.bridge_snapshot())
        return a,b
    def test_packed_injective_on_distinct_observations(self):
        cases=[obs(1),obs(1,rev=1),obs(1,role='receiver'),obs(1,ctx='hall'),obs(1,path=('end','start')),
               obs(1,b='!bright'),obs(1,low=-1),obs(1,low=-1.0),obs(2)]
        keys={};reverse={}
        for x in cases:
            t=observation_key(x);p=packed_observation_key(x)
            self.assertIsNot(p,_NO_KEY)
            self.assertEqual(p,packed_observation_key(copy.deepcopy(x)))
            if t in keys:self.assertEqual(keys[t],p)
            if p in reverse:self.assertEqual(reverse[p],t)
            keys[t]=p;reverse[p]=t
        self.assertEqual(len(keys),len(reverse))
        self.assertNotEqual(packed_observation_key(obs(1,low=-1)),packed_observation_key(obs(1,low=-1.0)))
    def test_all_modes_exact_and_changes(self):
        for mode in ('full','typed','second_hit'):
            a,b=self.pair(mode)
            for x in (obs(99),obs(99,rev=1),obs(99,role='receiver'),obs(99,path=('end','start')),obs(101)):
                for q in (None,np.arange(64,dtype=np.float32),np.zeros(64,np.float32)):
                    for v in v1.VARIANTS:
                        expected=a.encode(x,q,v)
                        for _ in range(3):self.assertEqual(expected,b.encode(x,q,v))
            self.assertEqual(a.summary(),b.summary())
    def test_second_hit_admission_and_invalidation(self):
        a,b=self.pair('second_hit');x=obs(99);q=np.ones(64,np.float32)
        r=a.encode(x,q);self.assertEqual(r,b.encode(x,q))
        self.assertEqual(b.cache_stats()['entries_by_tier'].get('receipt',0),0)
        self.assertEqual(b.cache_stats()['entries_by_tier']['seen'],1)
        self.assertEqual(r,b.encode(x,q))
        self.assertEqual(b.cache_stats()['entries_by_tier']['receipt'],1)
        self.assertEqual(b.cache_stats()['entries_by_tier'].get('seen',0),0)
        self.assertEqual(r,b.encode(x,q));self.assertEqual(b.cache_stats()['tally']['receipt_hit'],1)
        a.observe(obs(0,rev=1));b.observe(obs(0,rev=1));self.assertEqual(b.cache_stats()['entries'],0)
        a.fit();b.fit();self.assertEqual(a.encode(x,q),b.encode(x,q))
    def test_malformed_fallback_and_bound(self):
        a,b=self.pair('second_hit',max_entries=12,max_bytes=16000);x=obs(99)
        expected=a.encode(x)
        for _ in range(3):self.assertEqual(expected,b.encode(x))
        for y in (dataclasses.replace(x,revision=True),dataclasses.replace(x,identity=v1.Span(True,x.identity.end)),
                  dataclasses.replace(x,b=(dataclasses.replace(x.b[0],present=1),)),
                  dataclasses.replace(x,a=(dataclasses.replace(x.a[0],low=True),))):
            self.assertIs(packed_observation_key(y),_NO_KEY)
            with self.assertRaises(ValueError):b.encode(y)
        for i in range(20):
            y=obs(100+i);self.assertEqual(a.encode(y),b.encode(y));s=b.cache_stats()
            self.assertLessEqual(s['entries'],12);self.assertLessEqual(s['charged_bytes'],16000)
    def test_receipt_tamper_no_private_corruption(self):
        a,b=self.pair('second_hit');x=obs(99)
        for _ in range(2):self.assertEqual(a.encode(x),b.encode(x))
        r=b.encode(x);object.__setattr__(r,'digest','bad');object.__setattr__(r.blocks[0],'norm',99)
        self.assertEqual(a.encode(x),b.encode(x))
if __name__=='__main__':unittest.main(verbosity=2)
