import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .knowledge_bundle import BundleOwners,seal_bundle
from .fast_knowledge_fork import fork_knowledge
class TestFastFork(unittest.TestCase):
    def test_exact_fork_independent_mutation_and_unknown_schema(self):
        g=np.random.default_rng(42);keys=g.normal(size=(8,64));proj=g.normal(size=(8,256));fit=[Packet.observe('fit',[[0,1,2,3,4,5,6,7]])];support=[Packet.observe(str(i),[[0,1,2,3,4,5,6,7]]) for i in range(3)]
        b=ContextBank(keys,proj,fit,support,min_sources=2);c=ContextComposer(b,np.ones(8));a=RelationAtlas(tuple('lex:'+str(i) for i in range(8))+('s','t','u'),('has_sense','hypernym'),370,1024,packed=True,packed_popcount=True);s=SenseRecord.observe('s','a'*64,[0],['w']);enc=lambda _:keys[0];o=LexicalSenseAuthority(b,c,a,[s],enc,merkle_pin=True);j=TypedSourceJournal(a,[RelationSource.observe('s','a'*64,[('hypernym','t')])]);orig=BundleOwners(b,c,j,o);q=fork_knowledge(orig);p=b.pin();l=o.pin();t=j.owner.pin();ep='f'*64
        self.assertEqual(seal_bundle(b,j,o,expected_corpus=p,expected_typed=t,expected_lexical=l,encoder_pin=ep),seal_bundle(q.corpus,q.typed,q.lexical,expected_corpus=p,expected_typed=t,expected_lexical=l,encoder_pin=ep));self.assertIs(b._keys,q.corpus._keys);self.assertFalse(np.shares_memory(b._fields,q.corpus._fields))
        q.corpus.add(Packet.observe('new',[[0,2,3]]),expected_pin=p);q.lexical.refresh_context(expected_pin=l);q.typed.admit(RelationSource.observe('t','b'*64,[('hypernym','u')]),expected_pin=t)
        self.assertEqual((b.pin(),o.pin(),j.owner.pin()),(p,l,t));self.assertNotEqual(q.corpus.pin(),p)
        b.unknown_schema_attribute=True
        with self.assertRaises(ValueError):fork_knowledge(orig)
