import os,random,unittest
try:
    from .benchmark_active_shadow import *
except ImportError:
    from benchmark_active_shadow import *

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'actual pinned HKB required')
class ActiveShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_core(os.environ['GOA_HKB_CORE_PATH']);cls.b=bind_hkb_read(cls.h.read);cls.pool=generate(cls.h,'fit',1)
    def test_descriptor_only_and_budget(self):
        ds=[x.descriptor for x in self.pool];s={k:Stats() for k in STRATA}
        for p in POLICIES:
            d,fee=choose(ds,p,s,100000,random.Random(1));self.assertIsInstance(d,Descriptor);self.assertLessEqual(2*d.stratum[2]+fee,100000)
            self.assertIsNone(choose(ds,p,s,100,random.Random(1))[0])
    def test_actual_balanced_collected_receipts(self):
        c,s,rows,r=collect_fit(self.b,self.pool,'balanced',120000,1)
        self.assertGreater(r['pairs'],0);self.assertLessEqual(r['work'],120000);self.assertEqual(r['work'],r['actual_pair_work']+r['selection_work'])
        self.assertEqual(len({d.index for d,_,_,_ in rows}),len(rows))
        for d,receipt,work,_ in rows:
            self.assertTrue(c[d.stratum[:2]].audit_receipt(receipt));self.assertEqual(receipt.split,'fit');self.assertEqual(work,receipt.champion_work+receipt.challenger_work)
    def test_owner_balanced_control_not_strawman(self):
        ds=[Descriptor(0,STRATA[0],0),Descriptor(1,STRATA[0],1)];s={k:Stats() for k in STRATA};s[STRATA[0]].owner_counts[0]=1;s[STRATA[0]].n=1
        for m in ('balanced','coverage','uncertainty'):
            d,_=choose(ds,m,s,100000,random.Random(1));self.assertEqual(d.owner,1)
    def test_partitions_independent_and_no_held_selection(self):
        a={x.world.version for x in self.pool};b={x.world.version for x in generate(self.h,'held',1)};self.assertFalse(a&b)
        self.assertTrue(all(x.intent.request.owner.startswith('fit_') for x in self.pool))
        # Caller cannot feed held query into FIT shadow collector.
        c=collectors(self.b);x=generate(self.h,'held',1)[0];m,g,cap=x.descriptor.stratum
        self.assertEqual(c[m,g].observe(x.world,x.intent,cap=cap).reason,'foreign_owner_or_frozen_split')

if __name__=='__main__':unittest.main()
