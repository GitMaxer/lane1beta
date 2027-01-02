import os,unittest
try:
    from . import benchmark_interval_metareasoning as b
except ImportError:
    import benchmark_interval_metareasoning as b

class IntervalMetareasoningTests(unittest.TestCase):
    def test_intersection_and_no_identity_authority(self):
        g=object();a=b.Interval(2,8,('audit-a',),g);z=b.Interval(4,6,('audit-b',),g)
        r=b.combine(a,z);self.assertEqual((r.lower,r.upper,r.gap),(4,6,2))
        self.assertEqual(len(r.receipts),2)
        self.assertLess(b.value(r,10,0),1.)
        self.assertGreaterEqual(b.value(r,10,2),1.)
        with self.assertRaises(ValueError):b.combine(a,b.Interval(1,2,(),object()))
        with self.assertRaises(ValueError):b.combine(a,b.Interval(9,10,(),g))
    def test_calibration_requires_independent_groups_and_safe_pairs(self):
        k=(1,1,1,1,False,1,True);acts={'cover':(.5,.2)}
        model,_=b.train([('one',k,acts)]*40)
        self.assertEqual(b.predict(k,'cover',model,False),-1.)
        samples=[(str(i%3),k,acts,(1,1.2,100),{'cover':(1,1.2,80)}) for i in range(24)]
        model,_=b.train((a,z,c) for a,z,c,_,_ in samples)
        safe,cal=b.calibrate(samples,samples,model)
        self.assertEqual(safe[k],'cover');self.assertTrue(cal['upper90_unbounded'])
        bad=list(samples);o,kk,aa,base,detail=bad[-1];bad[-1]=(o,kk,aa,base,{'cover':(0,.2,80)})
        self.assertFalse(b.calibrate(samples,bad,model)[0])
    def test_disjoint_groups(self):
        parts=[set(x) for x in b.SEEDS.values()]
        self.assertEqual(len(set.union(*parts)),sum(map(len,parts)))
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_current_graph_actual_audited_caps(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH'])
        for i,f in enumerate((*b.FIT_FAMILIES,*b.NOVEL)):
            g,opt,bw=b.graph_case(h,214103,i,f,12)
            for cap in (240,720,2400):
                for intent in b.INTENTS:
                    for m in (*b.STATIC,*b.MODELS):
                        r=b.evaluate(g,opt,bw,cap,intent,m,{}, {})
                        self.assertLessEqual(r['work'],bw+cap);self.assertEqual(r['unsafe'],0)
                        if r['valid']:self.assertLessEqual(r['lower'],opt);self.assertLessEqual(opt,r['upper'])
                        if r['exact']:self.assertEqual(r['lower'],r['upper'])
    @unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'pinned HKB core required')
    def test_empty_safe_table_zero_fee(self):
        h=b.load_actual(os.environ['GOA_HKB_CORE_PATH']);g,opt,bw=b.graph_case(h,214107,2,'mixed',16)
        a=b.evaluate(g,opt,bw,960,'interval','safe',{},{});z=b.evaluate(g,opt,bw,960,'interval','gap',{}, {})
        self.assertEqual(a,z)

if __name__=='__main__':unittest.main()
