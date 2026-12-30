import json,gzip,unittest,copy
from pathlib import Path
from witness import candidate_set,pair_majority,permutation_closure,assess,choose,validate_receipt,dual_choose
from closure_probe import hash_vector
from certificate import canonical_certificate

PAIRS=[([5,x,6,y,99],[5,y,7,x,99]) for x,y in [(11,21),(12,22),(13,23),(14,24),(15,25)]]
WRONG=[(a,[5,a[1],7,a[3],99]) for a,b in PAIRS]
def read(n):
    p=Path(__file__).with_name(n+'.json')
    return json.loads(p.read_bytes() if p.exists() else gzip.decompress(p.with_suffix('.json.gz').read_bytes()))
class WitnessUnit(unittest.TestCase):
    def test_vote(self):
        self.assertEqual(assess([[1,0],[0,1]]),'support')
        self.assertEqual(assess([[0,1],[1,0]]),'contradict')
        self.assertEqual(assess([[.7,.7],[.7,.7]]),'unresolved')
        self.assertEqual(assess([[.5,0],[0,.5]]),'unresolved')
    def test_candidate_closure(self):
        c=candidate_set(WRONG)
        self.assertEqual(len(c),1)
        self.assertEqual(c[0][0][0]['slots'],[0,1])
        closed=permutation_closure(c,WRONG)
        self.assertEqual({tuple(m[0]['slots']):s for m,s in closed},{(0,1):5,(1,0):0})
        self.assertEqual(permutation_closure([],WRONG),[])
    def test_majority(self):
        c=candidate_set(WRONG[:3]+PAIRS[3:])
        self.assertEqual(pair_majority(c)[0]['slots'],[0,1])
    def test_duplicate(self):
        obs=[{'event_id':'same'}]*5
        result,rows,status=choose([],obs,lambda s,o:None)
        self.assertIsNone(result);self.assertEqual(status,'insufficient_independent_events')
class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=read('receipt');cls.second=read('closure_receipt')
    def test_physical_coverage(self):
        for obj,n in ((self.first,180),(self.second,240)):
            self.assertEqual(obj['physical_ticks'],n);self.assertEqual(obj['sll_updates'],0)
            by_seed={}
            for c in obj['captures']:
                f=[f for group in c['groups'].values() for o in group for f in o['frames']]
                by_seed.setdefault(c['seed'],[]).extend(f)
                self.assertTrue(all(x['input_sha']==x['context_sha'] for x in f))
            for f in by_seed.values():self.assertEqual(sorted(x['tick'] for x in f),list(range(1,n//2+1)))
    def test_clean_first(self):
        r=self.first['calibrations'];self.assertEqual(len(r),36)
        for x in r:
            want='correct' if x['corrupted_train']<=3 else 'abstain'
            self.assertEqual(x['decisions']['reversed_0']['orientation'],want)
            self.assertEqual(x['decisions']['reversed_1']['orientation'],want)
            self.assertEqual(x['decisions']['noise_1']['orientation'],want)
            for k in ('reversed_2','reversed_3','noise_2','erased_order','missing','duplicate'):
                self.assertEqual(x['decisions'][k]['orientation'],'abstain')
    def test_native_bank_safety_first(self):
        r=self.first['bank'];self.assertEqual(len(r),648)
        m=[x for x in r if x['policy']=='pair_majority' and x['kind']=='contrast']
        w=[x for x in r if x['policy']=='witness_clean' and x['kind']=='contrast']
        self.assertEqual(sum(x['shared'] for x in m),54)
        self.assertTrue(all(x['distinct'] and x['old_intact'] for x in w))
    def test_full_recovery(self):
        r=self.second['calibrations'];self.assertEqual(len(r),36)
        for x in r:
            self.assertEqual(x['decisions']['both_clean']['orientation'],'correct')
            self.assertEqual(x['decisions']['both_reversed']['orientation'],'wrong')
            for k in ('A_reversed','B_reversed','missing_B','renamed_duplicates','tampered_observation','reused_same_events'):
                self.assertEqual(x['decisions'][k]['orientation'],'abstain')
        r5=[x for x in r if x['corrupted_train']==5]
        self.assertTrue(all(next(s for m,s in x['candidates'] if m==x['decisions']['both_clean']['selected'])==0 for x in r5))
    def test_receipt_integrity(self):
        g=self.second['captures'][0]['groups']['A0']
        self.assertTrue(validate_receipt(g,hash_vector))
        self.assertFalse(validate_receipt([dict(g[0],event_id=str(i)) for i in range(5)],hash_vector))
        self.assertFalse(validate_receipt([dict(o,observed=o['observed'][::-1]) for o in g],hash_vector))
    def test_dual_bank(self):
        r=self.second['bank'];self.assertEqual(len(r),108)
        clean=[x for x in r if x['variant']=='both_clean']
        self.assertTrue(all(x['old_intact'] and (x['shared'] if x['kind']=='equivalent' else x['distinct']) for x in clean))
        bad=[x for x in r if x['variant']=='both_reversed' and x['kind']=='contrast']
        self.assertEqual(len(bad),18)
        self.assertTrue(all(x['shared'] and not x['old_intact'] for x in bad))
if __name__=='__main__':unittest.main()
