import unittest,collections,copy
from run_stock_retention_v17f import *
from test_extended_stock_v17e import T as FixtureT
from test_acquired_stock_v17d import T as F
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        F.setUpClass();cls.panel=build_panel(F.f.f.f.tokenize)
    def test_exact_frozen_B96_and_full_strata(self):
        p=self.panel;ks=sum((fixed_B(p,w)for w in (1,2,3)),());self.assertEqual(len(ks),96);self.assertEqual(set(collections.Counter(ks).values()),{6});self.assertEqual(len(p.A),24);self.assertEqual(len(p.Btrain+p.Bheld),48);self.assertFalse(set(ks)&set(p.Bheld))
    def test_actual_A96_and_A192_physical_score_reproduction_join(self):
        h=historical_A(HERE/'results_v17e_actual/3719-A288.jsonl.gz')
        for tag,z in h.items():self.assertTrue(compare_checkpoint(z,z)['all_exact'])
        q=h['A192'];k=next(iter(q));p=copy.deepcopy(q[k]);e=next(r for r in p['events']if r['stage']=='physical');e['input']['sha256']='0'*64;z=compare_checkpoint(dict(q,**{k:p}),q);self.assertFalse(z['all_exact']);self.assertEqual([x['different']for x in z['rows']if not x['exact']],[['physical_pin']])
    def test_complete_source_retention_and_acquisition_distinct(self):
        p=self.panel;A=p.A;B=p.Btrain+p.Bheld
        def row(k,exact,eventful=True):
            target=p.targets[k].tokens[0];winner=target if exact else ((target+1)%50256)
            return dict(exact=exact,ranks=[dict(eventful=eventful,winner=winner)],actual=dict(learned_eos=exact,decision_ids=[winner,50256]if exact else [winner]))
        aa={k:row(k,True)for k in A};ap={k:row(k,i<12)for i,k in enumerate(A)};bb={k:row(k,False,i!=0)for i,k in enumerate(B)};bp={k:row(k,i<20)for i,k in enumerate(B)}
        z=score_transition(p,aa,ap,bb,bp);self.assertEqual(z['A']['retained'],12);self.assertEqual(z['B']['post_exact'],20);self.assertEqual(z['B']['strict_new'],19);self.assertEqual(z['B_held']['n'],32);self.assertFalse(z['active_phase'])
        with self.assertRaises((ValueError,RuntimeError)):score_transition(p,aa,ap,bb,{k:bp[k]for k in B[:-1]})
if __name__=='__main__':unittest.main()
