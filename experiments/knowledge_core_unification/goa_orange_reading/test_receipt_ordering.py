import unittest
from dataclasses import replace
from .ordering import OrderedConjunctiveSession
from .conjunction_fixtures import combination_bank,full_clauses
from .test_ordering import cases
from ziwago.memory.native_knowledge_core import Event,NativeKnowledgeCore


class CountingBank(NativeKnowledgeCore):
    calls=0
    @property
    def pages(self):
        self.calls+=1
        return super().pages


def observations(bank,codes):
    return cases(bank,codes,[(0,1,2),(1,2,0),(2,0,1),(3,2,1),(1,0,3),(2,1,3)]),('a','a','a','b','c','c')


def register(s,cal,groups):
    reads=[full_clauses(s,c) for c in cal]
    tokens=[s.pin_CAL_receipts(c,r,group=g,observation_id=f'obs-{i}') for i,(c,r,g) in enumerate(zip(cal,reads,groups))]
    return reads,tokens


class ReceiptOrderingTests(unittest.TestCase):
    def test_exact_fresh_policy_no_new_C_scoring_one_authority(self):
        b,codes,_=combination_bank(n=4,zones=4,bank_type=CountingBank);before=b.fingerprint();cal,groups=observations(b,codes)
        fresh=OrderedConjunctiveSession(b).fit_order_policy(cal,groups)
        s=OrderedConjunctiveSession(b);reads=[full_clauses(s,c) for c in cal];old=b.calls
        tokens=[s.pin_CAL_receipts(c,r,group=g,observation_id=f'obs-{i}') for i,(c,r,g) in enumerate(zip(cal,reads,groups))]
        self.assertEqual(b.calls,old)
        # There must not be even a single new C read during receipt reuse.
        original=s.read
        def no_read(*a,**kw):self.fail('receipt-only fit attempted new C scoring')
        s.read=no_read
        try:p=s.fit_order_from_receipts(tokens)
        finally:s.read=original
        self.assertEqual(b.calls-old,1);self.assertEqual(p.stats.authority_enumerations,1)
        self.assertEqual(fresh.method_orders,p.method_orders);self.assertEqual(fresh.estimates,p.estimates)
        self.assertEqual(p.stats.full_reads,18);self.assertEqual(p.stats.reused_full_reads,18);self.assertEqual(p.stats.new_score_payload_bytes,0);self.assertEqual(p.stats.new_source_digest_bytes,0)
        expected=sum(h.page.payload.nbytes for h in {h.source:h for case in reads for r in case for h in r.hits}.values())
        self.assertEqual(p.stats.qualification_hash_bytes,expected);self.assertLessEqual(expected,fresh.stats.qualification_hash_bytes)
        self.assertEqual(p.stats.score_payload_bytes,sum(r.counts.payload_bytes_read for case in reads for r in case))
        held=cases(b,codes,[(3,3,3)])[0];r=s.read_ordered(p,held,method='greedy-total',held_group='held');truth=s.intersection(*full_clauses(s,held));self.assertEqual(r.confirmed_sources,truth.sources)
        self.assertEqual(before,b.fingerprint())

    def test_group_pins_duplicate_and_forged_tokens_refuse(self):
        b,codes,_=combination_bank();s=OrderedConjunctiveSession(b);cal,groups=observations(b,codes);reads,tokens=register(s,cal,groups)
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cal[0],reads[0],group='different',observation_id='obs-x')
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cal[0],reads[0],group=groups[0],observation_id='obs-new')
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cal[0],full_clauses(s,cal[0]),group='different',observation_id='obs-0')
        with self.assertRaises(ValueError):s.fit_order_from_receipts(tokens+[tokens[0]])
        with self.assertRaises(ValueError):s.fit_order_from_receipts([replace(tokens[0]),*tokens[1:]])
        with self.assertRaises(ValueError):OrderedConjunctiveSession(b).fit_order_from_receipts(tokens)
        with self.assertRaises(ValueError):s.fit_order_from_receipts(tokens[:3])  # one independent group only
        with self.assertRaises(MemoryError):s.fit_order_from_receipts(tokens,max_mask_bytes=1)

    def test_topk_even_if_complete_partial_foreign_and_threshold_refuse(self):
        b,codes,_=combination_bank();s=OrderedConjunctiveSession(b);cal,groups=observations(b,codes);cl=cal[0];rr=full_clauses(s,cl)
        c=cl[0];top=s.read(c.code,c.activation,active=c.active,threshold=c.threshold,limit=len(b.pages)+1)
        self.assertTrue(top.complete_threshold_set)  # finite k still not reusable CAL
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cl,(top,*rr[1:]),group='a',observation_id='bad-top')
        part=s.read(c.code,c.activation,active=c.active,threshold=c.threshold,limit=None,zones=c.activation.zones[:1]);self.assertFalse(part.complete_threshold_set)
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cl,(part,*rr[1:]),group='a',observation_id='bad-partial')
        other=OrderedConjunctiveSession(b);foreign=full_clauses(other,cl)
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cl,foreign,group='a',observation_id='bad-foreign')
        with self.assertRaises(ValueError):s.pin_CAL_receipts((replace(c,threshold=.3),*cl[1:]),rr,group='a',observation_id='bad-threshold')
        changed=b.plan(c.code,[1.]*b.zones,[.9]*b.zones,[.5]*4,b.zones,adaptive=False)
        self.assertEqual(changed.weights,c.activation.weights)
        with self.assertRaises(ValueError):s.pin_CAL_receipts((replace(c,activation=changed),*cl[1:]),rr,group='a',observation_id='bad-activation')

    def test_source_census_mutation_and_revision_invalidate_reuse(self):
        b,codes,_=combination_bank();s=OrderedConjunctiveSession(b);cal,groups=observations(b,codes);reads,tokens=register(s,cal,groups)
        # Out-of-contract replacement even at a nonwinning key and same
        # revision must invalidate the single batch source qualification.
        p=b.pages[-1];b._pages[p.key]=replace(p)
        with self.assertRaises(ValueError):s.fit_order_from_receipts(tokens)
        b._pages[p.key]=p
        self.assertTrue(s.fit_order_from_receipts(tokens))
        c=cal[0][0];z=c.activation.zones[0];self.assertTrue(b.learn(c.activation,Event(c.code.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.fit_order_from_receipts(tokens)
        with self.assertRaises(ValueError):s.pin_CAL_receipts(cal[0],reads[0],group=groups[0],observation_id='stale')

    def test_reuse_complete_staged_receipts_same_cost_model(self):
        b,codes,_=combination_bank();cal,groups=observations(b,codes);s=OrderedConjunctiveSession(b);tokens=[]
        for i,(cs,g) in enumerate(zip(cal,groups)):
            full=tuple(s.read_staged(c.code,c.activation,stages=tuple((z,) for z in c.activation.zones),active=c.active,threshold=c.threshold,limit=None).receipt for c in cs)
            self.assertTrue(all(x.complete_threshold_set for x in full))
            tokens.append(s.pin_CAL_receipts(cs,full,group=g,observation_id=f'staged-{i}'))
        p=s.fit_order_from_receipts(tokens);fresh=OrderedConjunctiveSession(b).fit_order_policy(cal,groups)
        self.assertEqual(p.method_orders,fresh.method_orders);self.assertEqual(p.estimates,fresh.estimates)

if __name__=='__main__':unittest.main()
