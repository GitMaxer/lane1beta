import unittest,dataclasses
from hashlib import sha256
from classifier import raw_check
from multimodal import TypingCore
from span_scope import ScopeAtlas,ScopeRow
from scope_benchmark import build,panel
from benchmark import world,PRIMARY
from scoped_typing import ScopedTyping
from strict_scope import StrictScopedTyping,qualified_rows,outer_coverage

class StrictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows,held,_=world(8209);cls.typing=TypingCore(rows);cls.atlas=build();cls.strict=StrictScopedTyping(cls.atlas,cls.typing)
        cls.known=next(v.payload[0] for _,vs,y,_ in held if y==1 for v in vs if v.kind=='text')
    def test_known_full_envelope_and_original_parity(self):
        raw=('confirmed: '+self.known+'.').encode();a=self.strict.classify(raw,'scene','one')
        self.assertEqual(a.status,'covered_candidate');self.assertEqual(a.proposal,ScopedTyping(self.atlas,self.typing).classify(raw,'scene','one'))
        self.assertFalse(a.inner_semantics_verified or a.authority or a.execution_permitted)
        self.assertTrue(self.strict.current(a,raw,'scene','one'))
    def test_exterior_denial_original_candidate_strict_refusal(self):
        raw=('denial: confirmed: '+self.known+'. /denial').encode()
        before=ScopedTyping(self.atlas,self.typing).classify(raw,'scene','one')
        self.assertEqual(before['units'][0].status,'candidate_only')
        a=self.strict.classify(raw,'scene','one'); self.assertEqual(a.status,'uncovered_exterior')
        self.assertIsNone(a.proposal);self.assertEqual(len(a.uncovered_ranges),2)
        for l,r,h in a.uncovered_ranges:self.assertEqual(h,sha256(raw[l:r]).hexdigest())
    def test_multilingual_outer_whitespace_and_composition(self):
        raw='  если 「東京の公園」 то \t confirmed: the device functions.\n'.encode()
        a=self.strict.classify(raw,'scene','one');self.assertEqual(a.status,'covered_candidate');self.assertEqual(len(a.covered_roots),2)
        self.assertEqual([x.status for x in a.proposal['units']],['scope_withheld','scope_withheld','candidate_only'])
        self.assertEqual(self.strict.classify('Ω '.encode()+raw,'scene','one').status,'uncovered_exterior')
    def test_no_nested_assertion_through_known_negation(self):
        raw=b'not that confirmed: the device functions.;'
        a=self.strict.classify(raw,'scene','one'); self.assertEqual(a.status,'covered_candidate')
        self.assertTrue(all(x.status=='scope_withheld' for x in a.proposal['units']))
    def test_unqualified_and_zero_width_outside_refuse(self):
        for raw in (b'if the structure collapses',b'bare text'):
            self.assertIsNone(self.strict.classify(raw,'scene','one').proposal)
        raw='\u200bconfirmed: the device functions.'.encode()
        self.assertEqual(self.strict.classify(raw,'scene','one').status,'uncovered_exterior')
    def test_raw_identity_and_stale_mutated_scope(self):
        atlas=build();c=StrictScopedTyping(atlas,self.typing);raw=b'confirmed: the device functions.'
        a=c.classify(raw,'scene','one');self.assertFalse(c.current(a,raw+b' ','scene','one'))
        atlas.openmap.clear();self.assertFalse(c.current(a,raw,'scene','one'))
        with self.assertRaises(ValueError):c.classify(raw,'scene','one')
    def test_bounded_and_duplicate_calibration(self):
        a=ScopeRow('a','g1','fit',b'confirmed: light.',0,11,16,17,'asserted')
        b=dataclasses.replace(a,source='b',group='g2',split='cal')
        with self.assertRaisesRegex(ValueError,'identical raw'):qualified_rows([a,b])
        with self.assertRaises(ValueError):qualified_rows(iter([a]))
        with self.assertRaises(ValueError):qualified_rows([a]*4097)
    def test_coverage_forged_crossing(self):
        raw=b'confirmed: light.'
        r=self.atlas.compile(raw);x=r['spans'][0]
        r['spans']=(x,dataclasses.replace(x,start=x.start+1,content_start=x.content_start+1))
        with self.assertRaises(ValueError):outer_coverage(raw,r)
