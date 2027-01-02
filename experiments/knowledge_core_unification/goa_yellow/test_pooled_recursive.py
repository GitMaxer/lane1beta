import os,unittest
try:
    from .benchmark_pooled_recursive import *
except ImportError:
    from benchmark_pooled_recursive import *

class PooledRecursiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('GOA_HKB_CORE_PATH')
        if not path:raise unittest.SkipTest('actual pinned HKB core path required')
        cls.core=load_core(path);cls.b=bind_hkb_read(cls.core.read)

    def test_pool_caps_and_no_mutation(self):
        xs=cases(self.b,self.core,305912,0,'held');versions=[x.c[0].version for x in xs]
        for p in STATIC+LEARNED:
            for cap in (0,8,4096,32768):
                d=run(self.b,xs,cap,p,{})
                self.assertLessEqual(d['work'],cap);self.assertEqual(d['exact'],sum(d['per_intent']));self.assertEqual(d['unsafe'],0)
        self.assertEqual(versions,[x.c[0].version for x in xs])
        self.assertTrue(all(x.session is None and x.step is None and x.cert is None for x in xs))

    def test_actual_independent_completion(self):
        xs=cases(self.b,self.core,305911,2,'cal')
        self.assertEqual(len({id(x.c[0]) for x in xs}),4)
        for p in STATIC+LEARNED:
            d=run(self.b,xs,524288,p,{})
            self.assertEqual(d['exact'],4,p);self.assertGreater(d['pin'],0);self.assertGreater(d['verify'],0)

    def test_metadata_independent_of_size_family(self):
        xs=cases(self.b,self.core,305911,1,'held');x=xs[0];k=x.key;p=x.progress
        x.size+=20;x.family='different';x.phase=0
        self.assertEqual(x.key,k);self.assertEqual(x.progress,p)
        self.assertEqual(estimate(x,{},True),1<<30)

    def test_new_owner_interiors_and_root_unchanged(self):
        x=cases(self.b,self.core,305101,0,'cal')[0]
        # Same residue in modulo-based template generator, genuinely new
        # interior observations from random seeded independent source groups.
        y=cases(self.b,self.core,305401,0,'cal')[0]
        self.assertEqual(x.family,y.family);self.assertEqual(x.size,y.size);self.assertEqual(x.key,y.key)
        self.assertNotEqual(x.c[0].version,y.c[0].version)
        a=x.c[0];b=y.c[0];roles=[r.name for r in a.roles if r.domain==a.entities['x0']]
        self.assertEqual(tuple(len(a.lookup(S,'x0',r)) for r in roles),tuple(len(b.lookup(S,'x0',r)) for r in roles))

if __name__=='__main__':unittest.main()
