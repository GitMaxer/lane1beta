import os,unittest
from dataclasses import replace
try:
    from . import benchmark_recursive_learning as b
except ImportError:
    import benchmark_recursive_learning as b

class RecursiveLearningTests(unittest.TestCase):
    def test_strict_calibration_and_owner_support(self):
        k=('narrow_mutual',('narrow','left_global','generic'),1,2,1,1,None,(0,0))
        data=[(str(i%3),k,(True,100),{'narrow':(True,100),'left_global':(True,80)}) for i in range(24)]
        safe,stats=b.calibrate(data,data);self.assertEqual(safe[k],'left_global')
        bad=list(data);bad[-1]=(str(2),k,(True,100),{'left_global':(False,80)})
        self.assertNotIn(k,b.calibrate(data,bad)[0])
    def test_disjoint_groups(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(len(set.union(*parts)),sum(map(len,parts)))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_actual_portfolio_and_private_selector_parity(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        for family in b.FAMILIES:
            c=b.make(binding,h,273101,family,8,24,False,'fit')
            for cap in (4096,32768):
                a=b.read_variant(binding,c,cap,'portfolio')
                z=b.read_variant(binding,c,cap,'forced',force=a.operator) if a.operator else b.read_variant(binding,c,cap,'gated_generic')
                if a.operator:
                    self.assertEqual((a.complete,a.operator,a.work),(z.complete,z.operator,z.work))
                self.assertLessEqual(a.work,cap);self.assertFalse(a.unsafe)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_hard_eligibility_and_catalog_omission(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        c=b.make(binding,h,273103,'mixed_general',8,0,False,'fit')
        z=b.read_variant(binding,c,32768,'forced',force='narrow')
        self.assertFalse(z.complete);self.assertEqual(z.reason,'forced_operator_ineligible')
        c=b.make(binding,h,273105,'narrow_right',8,0,False,'fit')
        bad=replace(c,laws=c.laws[:-1])
        z=b.read_variant(binding,bad,32768,'probe_mean',table={})
        self.assertFalse(z.complete);self.assertEqual(z.eligible,())
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_same_root_shape_different_depth(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        a=b.make(binding,h,273107,'narrow_left',7,24,False,'held')
        z=b.make(binding,h,273107,'narrow_left',48,24,True,'held')
        self.assertEqual(a.laws,z.laws)
        x=b.read_variant(binding,a,32768,'forced',force='narrow',probe_features=True,charge_model=True)
        y=b.read_variant(binding,z,32768,'forced',force='narrow',probe_features=True,charge_model=True)
        self.assertEqual(x.raw_shape,y.raw_shape);self.assertEqual(x.admission_work,y.admission_work)
        self.assertGreater(x.probe_work,0);self.assertGreater(y.probe_work,0)
        self.assertNotEqual(a.n,z.n);self.assertLessEqual(x.work,32768);self.assertLessEqual(y.work,32768)
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_empty_safe_no_fee_and_stale_refusal(self):
        h=b.load_core(os.environ['GOA_HKB_CORE_PATH']);binding=b.bind_hkb_read(h.read)
        c=b.make(binding,h,273109,'narrow_right',8,0,False,'fit')
        a=b.run_episode(binding,(c,),32768,'portfolio',{}, {})
        z=b.run_episode(binding,(c,),32768,'safe',{}, {})
        self.assertEqual(a,z)
        changed=c.world.revise(retract=(c.world.facts[0].key,))
        bad=replace(c,world=changed)
        z=b.read_variant(binding,bad,32768,'probe_mean',table={})
        self.assertFalse(z.complete);self.assertEqual(z.eligible,())

if __name__=='__main__':unittest.main()
