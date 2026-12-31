import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .knowledge_bundle import BundleOwners
from .knowledge_generation_store import KnowledgeGenerationStore,ObservedMutation
class TestKnowledgeGeneration(unittest.TestCase):
    def test_late_failure_preserves_previous(self):
        for mode in (False,True):self.check_stage(mode)
    def check_stage(self,mode):
        g=np.random.default_rng(42);keys=g.normal(size=(8,64));proj=g.normal(size=(8,256));fit=[Packet.observe('fit',[[0,1,2,3,4,5,6,7]])];support=[Packet.observe(str(i),[[0,1,2,3,4,5,6,7]]) for i in range(3)]
        b=ContextBank(keys,proj,fit,support,min_sources=2);c=ContextComposer(b,np.ones(8));a=RelationAtlas(tuple('lex:'+str(i) for i in range(8))+('s','t','u'),('has_sense','hypernym'),366,1024,packed=True,packed_popcount=True);s=SenseRecord.observe('s','a'*64,[0],['w']);enc=lambda _:keys[0];o=LexicalSenseAuthority(b,c,a,[s],enc,merkle_pin=True);j=TypedSourceJournal(a,[RelationSource.observe('s','a'*64,[('hypernym','t')])]);store=KnowledgeGenerationStore(BundleOwners(b,c,j,o),keys,proj,np.ones(8),enc,encoder_pin='f'*64,fast_fork=mode);p=store.pin();old=(b.pin(),j.owner.pin(),o.pin())
        row=Packet.observe('new',[[0,2,3,4]]);t=RelationSource.observe('t','b'*64,[('hypernym','u')]);new=SenseRecord.observe('s','c'*64,[0,3],['w']);prefix=(ObservedMutation('corpus.add',row),ObservedMutation('typed.admit',t))
        with self.assertRaises(ValueError):store.prepare(prefix+(ObservedMutation('lexical.replace',new,expected_source='bad'),),expected_pin=p)
        self.assertEqual(store.pin(),p);self.assertEqual((b.pin(),j.owner.pin(),o.pin()),old)
        rec=store.prepare(prefix+(ObservedMutation('lexical.replace',new,expected_source=s.digest()),),expected_pin=p)
        with store.current(expected_pin=p) as x:self.assertIs(x.corpus,b)
        store.abort(rec)
        with self.assertRaises(ValueError):store.publish(rec,expected_pin=p)
        rec=store.prepare(prefix+(ObservedMutation('lexical.replace',new,expected_source=s.digest()),),expected_pin=p);q=store.publish(rec,expected_pin=p)
        with store.current(expected_pin=p) as x:self.assertIsNone(x)
        with store.current(expected_pin=q) as x:self.assertNotEqual(x.corpus.pin(),old[0]);self.assertEqual(x.lexical.pin().context,x.corpus.pin())
        self.assertEqual((b.pin(),j.owner.pin(),o.pin()),old)
