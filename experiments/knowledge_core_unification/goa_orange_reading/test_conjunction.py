import unittest
from dataclasses import replace
import numpy as np
from .conjunction import ConjunctiveSession,ReadClause
from .fixtures import make_bank,activation,records
from .reading import LocalPhaseChart
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore


from .conjunction_fixtures import combination_bank,full_clauses,compare

class ConjunctionTests(unittest.TestCase):
    def test_exact_source_and_role_evidence_three_distinct_activations(self):
        b,codes,_=combination_bank();pin=b.fingerprint();c1=codes[1,0,0];c2=codes[0,2,0];c3=codes[0,0,3]
        clauses=tuple(ReadClause(c,b.plan(c,[1.]*4,[.1*i]*4,[.5]*4,4,adaptive=False),active=(i,),threshold=.8) for i,c in enumerate((c1,c2,c3)))
        s=ConjunctiveSession(b);r=s.read_conjunction(clauses);full=full_clauses(s,clauses);exact=compare(s,r,full)
        self.assertTrue(r.complete);self.assertTrue(exact.complete);self.assertEqual(len(r.candidates),1);self.assertEqual(r.confirmed_sources[0][0],'comb-01-02-03')
        self.assertEqual(len({x.activation_pin for x in r.stamps}),3);self.assertEqual(len({x.origin_sha for x in r.stamps}),3)
        self.assertLess(r.counts.payload_bytes_read,sum(x.counts.payload_bytes_read for x in full));self.assertIs(s.qualify_conjunction(r,clauses=clauses),r)
        self.assertEqual(pin,b.fingerprint())

    def test_global_finite_clause_tie_not_replaced_by_local_topk(self):
        rng=np.random.default_rng(42);lay=Layout();b=NativeKnowledgeCore(1,lay,capacity=2)
        c=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]);d=c.replace('context',-c.fields[2])
        for i,(name,code) in enumerate((('a-other',d),('z-target',c))):
            a=b.plan(code,[1.],[0.],[.5]*4,1,adaptive=False);self.assertTrue(b.acquire(name,code,a,Event(code.fingerprint,i+1,0,1,1,.95,True)))
        a=b.plan(c,[1.],[0.],[.5]*4,1,adaptive=False);s=ConjunctiveSession(b)
        clauses=(ReadClause(c,a,active=(2,),threshold=.8),ReadClause(c,a,active=(0,),threshold=-1,limit=1))
        r=s.read_conjunction(clauses);f=full_clauses(s,clauses);self.assertEqual(f[0].hits[0].page.key,'z-target');self.assertEqual(f[1].hits[0].page.key,'a-other')
        compare(s,r,f);self.assertFalse(r.complete);self.assertFalse(r.confirmed_sources);self.assertTrue(r.progress[1].truncated)
        exhaustive=(clauses[0],replace(clauses[1],limit=None));e=s.read_conjunction(exhaustive);compare(s,e,full_clauses(s,exhaustive));self.assertTrue(e.complete);self.assertEqual(e.confirmed_sources[0][0],'z-target')

    def test_disjoint_activations_and_empty_short_circuit(self):
        b,_=make_bank(n=32,zones=4);c=b.pages[0].code
        a=b.plan(c,[1.,0.,0.,0.],[0.]*4,[.5]*4,1);d=b.plan(c,[0.,1.,0.,0.],[0.]*4,[.5]*4,1)
        s=ConjunctiveSession(b);clauses=(ReadClause(c,a,active=(0,),threshold=-1),ReadClause(c,d,active=(1,),threshold=-1))
        r=s.read_conjunction(clauses);compare(s,r,full_clauses(s,clauses));self.assertTrue(r.complete);self.assertFalse(r.confirmed_sources);self.assertEqual(r.progress[1].counts.payload_bytes_read,0)
        # Guaranteed empty first threshold: no source has score 1 for an
        # independently generated arbitrary hypervector in this fixture.
        rng=np.random.default_rng(193);u=HarmonicCode.from_fields(b.layout,[rng.normal(size=w) for w in b.layout.roles]);uact=activation(b,u)
        empty=(ReadClause(u,uact,active=(0,),threshold=1.),ReadClause(c,activation(b,c),active=(1,),threshold=-1),ReadClause(c,activation(b,c),active=(2,),threshold=-1))
        e=s.read_conjunction(empty);compare(s,e,full_clauses(s,empty));self.assertTrue(e.complete);self.assertTrue(e.empty_certificate);self.assertFalse(e.confirmed_sources)
        self.assertTrue(all(x.skipped_empty and x.counts.payload_bytes_read==0 for x in e.progress[1:]))
        cut=s.read_conjunction(empty,max_clauses=1);self.assertFalse(cut.complete);self.assertFalse(cut.all_clauses_resolved)
        finite=s.read_conjunction((empty[0],replace(empty[1],limit=1)));self.assertFalse(finite.complete);self.assertTrue(finite.progress[1].truncated)
        partial=s.read_conjunction((empty[0],replace(empty[1],zones=empty[1].activation.zones[:1])));self.assertFalse(partial.complete)

    def test_partial_or_truncated_prior_cannot_claim_complete(self):
        b,codes,_=combination_bank();c=codes[1,2,3];a=activation(b,c);s=ConjunctiveSession(b)
        clauses=(ReadClause(c,a,active=(0,),threshold=-1,limit=1),ReadClause(c,a,active=(1,),threshold=-1),ReadClause(c,a,active=(2,),threshold=-1))
        prior=s.read(c,a,active=(0,),threshold=-1,limit=1,zones=a.zones[:2]);r=s.read_conjunction(clauses,initial=prior)
        self.assertFalse(r.complete);self.assertTrue(r.all_clauses_resolved);self.assertEqual(len(r.confirmed_sources),1)
        with self.assertRaises(ValueError):s.read_conjunction(clauses,initial=replace(prior))
        with self.assertRaises(ValueError):s.read_conjunction((replace(clauses[0],active=(1,)),*clauses[1:]),initial=prior)
        with self.assertRaises(ValueError):s.read_conjunction(clauses,initial=ConjunctiveSession(b).read(c,a,active=(0,),threshold=-1,limit=1))
        f=(replace(clauses[0],limit=None),replace(clauses[1],zones=a.zones[:1]),clauses[2])
        restricted=s.read_conjunction(f);compare(s,restricted,full_clauses(s,f));self.assertFalse(restricted.complete)
        budgeted=s.read_conjunction((replace(clauses[0],limit=None),*clauses[1:]),max_clauses=2)
        self.assertTrue(budgeted.candidates);self.assertFalse(budgeted.complete);self.assertFalse(budgeted.confirmed_sources)

    def test_fpe_pair_conjunction_and_current_authority_guards(self):
        b,rng=make_bank(n=96,zones=4,width=512);b0=b.fingerprint();c=b.pages[3].code;chart=LocalPhaseChart.gaussian(b.layout,2,seed=738)
        q=chart.orient(c,[-.3,-.4]);a=activation(b,q);s=ConjunctiveSession(b)
        clauses=(ReadClause(q,a,active=(0,1),threshold=.2,chart=chart,delta=(.3,.4)),ReadClause(c,activation(b,c),active=(1,2),threshold=.2),ReadClause(c,activation(b,c),active=(2,),threshold=.2))
        r=s.read_conjunction(clauses);compare(s,r,full_clauses(s,clauses));self.assertTrue(r.complete);self.assertIs(s.qualify_conjunction(r,clauses=clauses),r);self.assertEqual(b.fingerprint(),b0)
        with self.assertRaises(ValueError):s.qualify_conjunction(replace(r))
        with self.assertRaises(ValueError):ConjunctiveSession(b).qualify_conjunction(r)
        with self.assertRaises(ValueError):s.qualify_conjunction(r,clauses=(replace(clauses[0],delta=(.3,.5)),*clauses[1:]))
        same_weights=b.plan(q,[1.]*4,[.3]*4,[.5]*4,4,adaptive=False)
        with self.assertRaises(ValueError):s.qualify_conjunction(r,clauses=(replace(clauses[0],activation=same_weights),*clauses[1:]))
        # Model an out-of-contract source replacement without revision bump.
        non=next(p for p in b.pages if p.key not in {h.source[0] for h in r.candidates});b._pages[non.key]=replace(non)
        with self.assertRaises(ValueError):s.qualify_conjunction(r)
        b._pages[non.key]=non;z=a.zones[0];self.assertTrue(b.learn(a,Event(q.fingerprint,200,z,1,1,.95,True)))
        with self.assertRaises(ValueError):s.qualify_conjunction(r)

    def test_exhaustive_all_pages_no_hidden_prune(self):
        b,_=make_bank(n=24,zones=4);c=b.pages[2].code;a=activation(b,c);s=ConjunctiveSession(b)
        clauses=tuple(ReadClause(c,a,active=(i,),threshold=-1) for i in range(3));r=s.read_conjunction(clauses);full=full_clauses(s,clauses)
        compare(s,r,full);self.assertTrue(r.complete);self.assertEqual(len(r.candidates),len(b.pages));self.assertEqual(r.counts.payload_bytes_read,sum(x.counts.payload_bytes_read for x in full))
        self.assertLess(r.counts.source_fingerprint_bytes,sum(x.counts.source_fingerprint_bytes for x in full))

if __name__=='__main__':unittest.main()
