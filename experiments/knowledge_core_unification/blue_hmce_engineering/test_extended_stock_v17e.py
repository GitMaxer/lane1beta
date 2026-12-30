import unittest,gzip,json,collections
from run_extended_stock_v17e import *
from test_acquired_stock_v17d import T as FixtureT
class T(unittest.TestCase):
    def test_exact_fixed_288_and_original_first96(self):
        FixtureT.setUpClass();p=build_panel(FixtureT.f.f.f.tokenize);r=sum((fixed_A_extended(p,w)for w in range(1,10)),());self.assertEqual(len(r),288);self.assertEqual(set(collections.Counter(r).values()),{18})
        self.assertEqual(r[:96],sum((fixed_A(p,w)for w in (1,2,3)),()))
        for i in (0,96,192):self.assertEqual(set(collections.Counter(r[i:i+96]).values()),{6})
    def test_actual_archived_A96_join_detects_score_or_row_change(self):
        history=HERE/'results_v17d_actual/3719-A96.jsonl.gz';post={}
        with gzip.open(history,'rt')as f:
            for l in f:
                z=json.loads(l)
                if z.get('stage')=='v17_actual_free'and z['tag']=='A96':post[z['source_instance_sha']]=z
        z=join_historical_A96(post,history);self.assertTrue(z['all_exact']);self.assertEqual(len(z['rows']),24);self.assertFalse(z['historical_raw_owner_equivalence_claim'])
        p=next(iter(post.values()));p['ranks'][0]['score_f32_sha256']='0'*64
        z=join_historical_A96(post,history);self.assertFalse(z['all_exact']);self.assertEqual(sum(r['exact']for r in z['rows']),23);self.assertEqual([r['different']for r in z['rows']if not r['exact']],[['scores']])
if __name__=='__main__':unittest.main()
