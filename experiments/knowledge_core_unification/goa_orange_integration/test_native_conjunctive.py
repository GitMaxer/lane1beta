import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,Event
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ..goa_orange_reading.reading import LocalReadingSession
from .native_selection import select_native_roles
from .native_conjunctive import select_same_page,select_same_page_conjunction
from ..goa_orange_reading.conjunction import ConjunctiveSession,ReadClause

class Owner:
    def __init__(self):self.moe_cortex=SimpleNamespace(n_columns=1,columns=[],_last_col_spikes={})


def fixture(duplicate=False):
    rng=np.random.default_rng(413);bank=NativeKnowledgeCore(1,Layout(),capacity=6);context=rng.normal(size=16)
    codes=[HarmonicCode.from_fields(bank.layout,[rng.normal(size=24),rng.normal(size=24),context])for _ in range(2)]
    if duplicate:codes.append(codes[0])
    for i,c in enumerate(codes):
        a=bank.plan(c,[1.],[0.],[.5]*4,1,adaptive=False);assert bank.acquire(f'p{i}',c,a,Event(c.fingerprint,i+1,0,1,1,.95,True))
    owner=Owner();view=CoordinateView(owner,bank);return NKB2GeometryPort(owner,bank,view),codes


def read(a,c,threshold=.9,limit=None):
    act=a.bank.plan(c,[1.],[0.],[.5]*4,1,adaptive=False);s=LocalReadingSession(a.bank);return s,act,tuple(s.read(c,act,threshold=threshold,limit=limit,active=(i,))for i in range(3))

class JointTests(unittest.TestCase):
    def test_explicit_same_page_resolves_shared_role_not_mixed_default(self):
        a,c=fixture();s,z,r=read(a,c[0]);strict=select_native_roles(a,s,r,activation=z);self.assertEqual(strict.status,'ambiguous_role_candidate')
        q=select_same_page(a,s,r,activation=z);self.assertEqual(q.status,'candidate_only');self.assertEqual([x.key for x in q.prepared.role_pins],['p0']*3);self.assertFalse(q.execution_permitted)

    def test_mixed_no_common_and_duplicate_joint_tie(self):
        a,c=fixture();mixed=HarmonicCode.from_fields(a.bank.layout,[c[0].fields[0],c[1].fields[1],c[0].fields[2]]);s,z,r=read(a,mixed);self.assertEqual(select_same_page(a,s,r,activation=z).status,'no_common_source')
        a,c=fixture(duplicate=True);s,z,r=read(a,c[0]);self.assertEqual(select_same_page(a,s,r,activation=z).status,'ambiguous_joint_candidate')

    def test_restricted_conjunction_exact_lease_and_role_order(self):
        a,c=fixture();s,z,r=read(a,c[0]);direct=select_same_page(a,s,r,activation=z)
        q=ConjunctiveSession(a.bank);clauses=tuple(ReadClause(c[0],z,active=(i,),threshold=.9,limit=None)for i in (2,1,0));out=q.read_conjunction(clauses)
        got=select_same_page_conjunction(a,q,out,clauses=clauses)
        self.assertEqual(got.common_sources,direct.common_sources);self.assertEqual(got.prepared.selection_pin,direct.prepared.selection_pin);self.assertEqual(got.winner_rank,direct.winner_rank)
        partial=q.read_conjunction(clauses,max_clauses=2)
        self.assertEqual(select_same_page_conjunction(a,q,partial,clauses=clauses).status,'incomplete_role_conjunction')

    def test_partial_and_changed_activation_refusal(self):
        a,c=fixture();s,z,r=read(a,c[0],limit=1);self.assertEqual(select_same_page(a,s,r,activation=z).status,'incomplete_role_conjunction')
        s,z,r=read(a,c[0]);new=replace(z,features=z.features.copy());new.features[0,0]+=np.float32(.1)
        with self.assertRaises(ValueError):select_same_page(a,s,r,activation=new)

if __name__=='__main__':unittest.main()
