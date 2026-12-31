import unittest
import numpy as np
from dataclasses import replace
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .lexical_hierarchy_field import LexicalHierarchyField
from .hierarchical_source_field import RELW
class TestLexicalHierarchy(unittest.TestCase):
    def test_mixed_senses_partial_and_stale(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);base=ContextBank(keys,proj,fit,[a,b],min_sources=1,radius=1);comp=ContextComposer(base,np.ones(5));atlas=RelationAtlas(('s1','s2','s3','s4','s5')+tuple(f'lex:{i}' for i in range(5)),tuple(RELW)+('has_sense',),21,1024);senses=[SenseRecord.observe('s1','a'*64,[0],['w1']),SenseRecord.observe('s2','b'*64,[0],['w2'])];lex=LexicalSenseAuthority(base,comp,atlas,senses,lambda w:keys[int(w[1:])]);src=[RelationSource.observe('s1','a'*64,[('hypernym','s3')]),RelationSource.observe('s2','b'*64,[('hypernym','s4')]),RelationSource.observe('s3','c'*64,[('hypernym','s5')]),RelationSource.observe('s4','d'*64,[('hypernym','s5')])];p=TypedRelationComposition(atlas,src,prepared_prefix=True,shard_fallback=True);f=LexicalHierarchyField(LexicalPathAuthority(lex,p));l=lex.pin();g=p.pin();x=f.read(keys[0],(),expected_lexical=l,expected_paths=g);self.assertEqual(len(x.hierarchy),2);self.assertTrue(x.partial);self.assertIsNone(f.read(keys[0],(),expected_lexical=l,expected_paths=g,allow_partial=False));self.assertTrue(f.verify(x,keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,execution_permitted=True),keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,hierarchy=()),keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,hierarchy=x.hierarchy[::-1]),keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,hierarchy=(replace(x.hierarchy[0],execution_permitted=True),)+x.hierarchy[1:]),keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,hierarchy=(replace(x.hierarchy[0],evidence=()),)+x.hierarchy[1:]),keys[0],(),expected_lexical=l,expected_paths=g));n=p.admit_source(RelationSource.observe('s5','e'*64,[]),expected_pin=g);self.assertFalse(f.verify(x,keys[0],(),expected_lexical=l,expected_paths=n));y=f.read(keys[0],(),expected_lexical=l,expected_paths=n,allow_partial=False);self.assertIsNotNone(y);self.assertTrue(np.array_equal(x.field,y.field))
