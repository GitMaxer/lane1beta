"""Exact archived actual U16 counterfactual ceiling and pooled-work checks."""
import gzip,json,unittest
from pathlib import Path
from hashlib import sha256
try:
    from .benchmark_u16_operator_headroom import CAPS,METHODS,summary,select,winner
except ImportError:
    from benchmark_u16_operator_headroom import CAPS,METHODS,summary,select,winner
HERE=Path(__file__).parent
class HeadroomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=HERE/'U16_OPERATOR_HEADROOM_RESULTS.json.gz'
        assert sha256(p.read_bytes()).hexdigest()=='326ed849bb5518b2da955889d527970a31d193da8cf652e0f588fe92d56ca3d0'
        with gzip.open(p,'rt') as f:cls.d=json.load(f)
    def test_exact_paired_cap_inventory(self):
        for split in ('dev','held'):
            rows=self.d[split];self.assertEqual(len(rows),900)
            groups={r['group'] for r in rows};self.assertEqual(len(groups),9)
            self.assertTrue(all(sum(r['group']==g for r in rows)==100 for g in groups))
            self.assertEqual(len({str(r['shape']) for r in rows}),1)
            for r in rows:
                self.assertEqual(r['fee'],13)
                for c in CAPS:
                    for m in METHODS:
                        for f in ('0','1','13'):
                            t=r['trials'][str(c)][m][f]
                            self.assertLessEqual(t[1],c)
                            self.assertGreaterEqual(t[1],int(f))
                            if t[0]:self.assertEqual(t[2],r['oracle_status'])
    def test_frozen_dev_champions_and_held_ceiling(self):
        d=self.d;qualified=0
        for c in CAPS:
            dev=d['dev'];best=min(METHODS,key=lambda m:(-sum(x[0] for x in select(dev,c,m)),sum(x[1] for x in select(dev,c,m)),m))
            self.assertEqual(best,d['dev_summary'][str(c)]['champion'])
            for sp in ('dev','held'):
                s=summary(d[sp],c,best)
                self.assertEqual(s,d[sp+'_summary'][str(c)])
                for f in ('0','1','feature'):
                    v=s['oracle_'+f];self.assertEqual((v['wins'],v['losses']),(0,0))
                self.assertEqual(s['oracle_0']['paired_qualified_cost_saving'],0)
                if sp=='held':qualified+=s['fixed'][best]['qualified']
        self.assertEqual(qualified,2711)
    def test_oracle_priority_never_rewards_fast_refusal(self):
        self.assertEqual(winner([(False,0,'a'),(True,100,'b'),(True,50,'c')]),(True,50,'c'))
if __name__=='__main__':unittest.main()
