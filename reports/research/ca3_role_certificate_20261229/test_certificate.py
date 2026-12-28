import copy,gzip,json,unittest
from pathlib import Path
from certificate import fit_pair_maps,canonical_certificate,admit_retrieved
from ordered_followup import ordered_decision
from ziwago.cognition.language.role_alignment import transport_event
PAIRS=[([5,11,6,21,99],[5,21,7,11,99]),([5,12,6,22,99],[5,22,7,12,99]),([5,13,6,23,99],[5,23,7,13,99])]
def read(name):
    p=Path(__file__).with_name(name+'.json')
    return json.loads(p.read_bytes() if p.exists() else gzip.decompress(p.with_suffix('.json.gz').read_bytes()))
class CertificateTests(unittest.TestCase):
    def setUp(self):self.m=fit_pair_maps(PAIRS)
    def test_equivalent_and_multispan(self):
        a=[5,41,42,6,51,99];b=[5,51,7,41,42,99]
        self.assertEqual(canonical_certificate(a,[self.m]),canonical_certificate(b,[self.m]))
    def test_swap(self):
        a=[5,41,6,51,99]; b=[5,41,7,51,99]
        self.assertNotEqual(canonical_certificate(a,[self.m]),canonical_certificate(b,[self.m]))
    def test_tail_and_unknown(self):
        self.assertIsNone(canonical_certificate([5,51,7,41,99,88],[self.m]))
        self.assertIsNone(canonical_certificate([5,51,8,41,99],[self.m]))
        self.assertEqual(transport_event([5,51,7,41,99,88],[self.m[0]]),[5,41,6,51,99,88])
    def test_conflict(self):
        self.assertIsNone(canonical_certificate([5,51,7,41,99],[self.m,self.m]))
    def test_bad_inverse(self):
        m=copy.deepcopy(self.m);m[1]['slots']=[0,1]
        with self.assertRaises(ValueError):canonical_certificate([5,51,7,41,99],[m])
    def test_coherently_wrong_calibration(self):
        bad=[(a,[5,a[1],7,a[3],99]) for a,b in PAIRS]
        m=fit_pair_maps(bad)
        self.assertEqual(canonical_certificate([5,41,6,51,99],[m]),canonical_certificate([5,41,7,51,99],[m]))
    def test_uncertified_veto(self):
        self.assertEqual(ordered_decision((2,),False,[(1,)],[True],[.2],[.99]).action,'defer_uncertified_overlap')
        self.assertEqual(ordered_decision((2,),True,[(1,)],[True],[.2],[.99]).action,'allocate')
    def test_read_gate(self):
        self.assertEqual(admit_retrieved((1,),[(1,),(2,)],0),0)
        self.assertIsNone(admit_retrieved((1,),[(1,),(2,)],1))
        self.assertIsNone(admit_retrieved((3,),[(1,),(2,)],0))
class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=read('receipt');cls.follow=read('followup_receipt');cls.bank=read('bank_receipt_v2')
    def test_matrix(self):
        self.assertEqual(len(self.first['results']),510);self.assertEqual(len(self.follow['results']),456)
        for obj in (self.first,self.follow):
            self.assertEqual(obj['physical_ticks'],0)
            rows=obj['results']
            self.assertEqual(len({(r['seed'],r['family'],r['heldout'],r['kind'],r['reverse']) for r in rows}),len(rows))
    def test_licensed_first(self):
        rr=[r for r in self.first['results'] if r['kind']=='equivalent']
        self.assertEqual(len(rr),60)
        self.assertTrue(all(r['certificate_guard']['shared'] and r['raw_guard']['distinct'] for r in rr))
    def test_false_calibration(self):
        rr=self.first['wrong_calibration']
        self.assertEqual(len(rr),30)
        self.assertTrue(all(r['certifies_false_equivalence'] for r in rr))
    def test_ordered_followup_contrasts(self):
        rr=[r for r in self.follow['results'] if not r['equivalent']]
        self.assertEqual(len(rr),336)
        self.assertTrue(all(r['ordered_guard']['distinct'] and r['ordered_guard']['both_chosen_routes'] and r['ordered_guard']['old_intact'] for r in rr))
        self.assertEqual(sum(r['certificate_guard']['deferred'] for r in rr),96)
    def test_unknown_equivalence_defers(self):
        rr=[r for r in self.follow['results'] if r['kind']=='unseen_equivalent']
        self.assertEqual(len(rr),48)
        self.assertTrue(all(r['ordered_guard']['deferred'] and r['ordered_guard']['rows'][1]['before']==r['ordered_guard']['rows'][1]['after'] for r in rr))
    def test_multi_bank(self):
        for x in self.bank['cases']:
            self.assertEqual(x['ambiguous'],0)
            self.assertEqual(len(x['rows']),72)
            self.assertTrue(all(r['admitted_correct'] is not False for r in x['rows']))
            if x['arm']=='ordered_guard':
                self.assertEqual(x['poles'],48)
                self.assertEqual(sum(r['read_admitted'] for r in x['rows']),60)
                self.assertEqual(sum(r['read_admitted'] for r in x['rows'] if r['kind']=='unseen_equivalent'),0)
if __name__=='__main__':unittest.main()
