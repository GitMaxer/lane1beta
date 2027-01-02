import os, unittest
from types import SimpleNamespace
try:
    from . import benchmark_uncertain_evidence as b
except ImportError:
    import benchmark_uncertain_evidence as b

class EvidenceLearningTests(unittest.TestCase):
    def test_meter_boundary(self):
        m=b.Meter(4);m.charge(4)
        with self.assertRaises(b.Bound):m.charge()
        self.assertEqual(m.n,4)
    def test_partitions_and_context(self):
        parts=[set(x) for x in b.PARTS.values()]
        self.assertEqual(sum(map(len,parts)),len(set.union(*parts)))
        o=SimpleNamespace(kind='head_observation',subject='a',predicate='h',object='d',id='x')
        for s in b.PARTS['held']:
            self.assertEqual(b.availability(s,'held',o),b.availability(s,'held',o))
    def test_training_uses_actual_label(self):
        key=(0,'head',1,0,False)
        model,w=b.train([(key,0.)]*20+[(key,1.)]*20)
        self.assertEqual(model[key],[40,20.,20.]);self.assertEqual(w,160)
        m=b.Meter()
        mean,supported=b.predict(model,key,.5,False,m)
        conservative,_=b.predict(model,key,.5,True,m)
        self.assertTrue(supported);self.assertEqual(mean,.5);self.assertLess(conservative,mean)
        self.assertEqual(b.predict(model,('missing',),.37,False,m),(.37,False))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_immutable_caps_and_repeat(self):
        core=b.load_core(os.environ['GOA_HKB_CORE_PATH'])
        for seed in (*b.PARTS['fit'][:3],*b.PARTS['held'][:3]):
            part='held' if seed in b.PARTS['held'] else 'fit'
            f=b.fixture(core,seed,part);before=f[0].dump();version=f[0].version
            for mode in b.MODES:
                a=b.episode(core,seed,part,f,6,mode,{})
                z=b.episode(core,seed,part,f,6,mode,{})
                self.assertEqual(a,z);self.assertLessEqual(a.cost,6);self.assertLessEqual(a.work,b.WORK)
                self.assertEqual(a.attempted,a.verified+a.refusal)
                self.assertLessEqual(a.incidental,a.gain)
                if f[1][0].fit_versions:self.assertEqual((a.gain,a.attempted),(0,0))
            self.assertEqual(before,f[0].dump());self.assertEqual(version,f[0].version)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_direct_oracle_conflict_and_stale_refuse(self):
        core=b.load_core(os.environ['GOA_HKB_CORE_PATH'])
        from dataclasses import replace
        seed=next(s for s in b.PARTS['fit'] if s%7)
        w,l,r,c=b.fixture(core,seed,'fit')
        stale=(replace(l[0],fit_versions=(('scope','wrong'),)),)
        self.assertFalse(b.checked(core,w,stale,b.Meter()))
        m=b.Meter(0)
        with self.assertRaises(b.Bound):b.checked(core,w,l,m)

if __name__=='__main__':unittest.main()
