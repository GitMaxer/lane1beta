import unittest,tempfile
from pathlib import Path
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .hierarchical_source_field import RELW
from .knowledge_bundle import seal_bundle,restore_bundle,write_new_bundle
class TestKnowledgeBundle(unittest.TestCase):
    def test_coherent_receivers_and_next_update(self):
        rng=np.random.default_rng(42);keys=rng.normal(size=(8,64));proj=rng.normal(size=(8,256));fit=[Packet.observe('fit',[[0,1,2,3,4,5,6,7]])];support=[Packet.observe(str(i),[[0,1,2,3,4,5,6,7]]) for i in range(3)]
        b=ContextBank(keys,proj,fit,support,min_sources=2);c=ContextComposer(b,np.ones(8));ids=tuple('lex:'+str(i) for i in range(8))+('s','t','u');roles=tuple(RELW)+('has_sense',);a=RelationAtlas(ids,roles,358,1024);s=SenseRecord.observe('s','a'*64,[0],['w']);t=SenseRecord.observe('t','b'*64,[1],['w']);enc=lambda _:keys[0];ep='f'*64;o=LexicalSenseAuthority(b,c,a,[s,t],enc,merkle_pin=True);j=TypedSourceJournal(a,[RelationSource.observe('s','a'*64,[('hypernym','t')])]);p=j.owner.pin();p=j.admit(RelationSource.observe('t','b'*64,[('hypernym','u')]),expected_pin=p)
        l=o.pin();b.add(Packet.observe('new',[[0,2,3,4]]),expected_pin=b.pin());l=o.refresh_context(expected_pin=l);new=SenseRecord.observe('s','c'*64,[0,3],['w']);l=o.replace_source(new,expected_pin=l,expected_source=s.digest())
        blob,r=seal_bundle(b,j,o,expected_corpus=b.pin(),expected_typed=p,expected_lexical=l,encoder_pin=ep);packed=RelationAtlas(ids,roles,358,1024,packed=True,packed_popcount=True);out=restore_bundle(blob,keys,proj,np.ones(8),packed,enc,expected=r,encoder_pin=ep);x=LexicalHierarchyField(LexicalPathAuthority(o,j.owner));y=LexicalHierarchyField(LexicalPathAuthority(out.lexical,out.typed.owner));hx=x.read(keys[0],(),expected_lexical=l,expected_paths=p);hy=y.read(keys[0],(),expected_lexical=l,expected_paths=p);self.assertEqual(hx.field_pin,hy.field_pin);self.assertTrue(y.verify(hy,keys[0],(),expected_lexical=l,expected_paths=p))
        self.assertEqual(seal_bundle(out.corpus,out.typed,out.lexical,expected_corpus=b.pin(),expected_typed=p,expected_lexical=l,encoder_pin=ep),(blob,r))
        with self.assertRaises(ValueError):restore_bundle(blob,keys,proj,np.ones(8)*2,packed,enc,expected=r,encoder_pin=ep)
        with self.assertRaises(ValueError):restore_bundle(blob+b'x',keys,proj,np.ones(8),packed,enc,expected=r,encoder_pin=ep)
        with tempfile.TemporaryDirectory() as tmp:
            pth=Path(tmp)/'bundle';write_new_bundle(pth,blob,r);self.assertEqual(pth.read_bytes(),blob)
            with self.assertRaises(FileExistsError):write_new_bundle(pth,blob,r)
