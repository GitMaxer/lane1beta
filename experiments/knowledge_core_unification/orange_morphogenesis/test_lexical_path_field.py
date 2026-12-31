import unittest
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .lexical_path_field import LexicalPathField
class TestPathField(unittest.TestCase):
    def test_exact_field_and_empty_after_revoke(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);base=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);comp=ContextComposer(base,np.ones(5));atlas=RelationAtlas(('s1','s2','s3','s4','s5')+tuple(f'lex:{i}' for i in range(5)),('has_sense','hypernym'),21,1024);senses=[SenseRecord.observe('s1','a'*64,[0],['w1']),SenseRecord.observe('s2','b'*64,[3],['w4'])];lex=LexicalSenseAuthority(base,comp,atlas,senses,lambda w:keys[int(w[1:])]);src=[RelationSource.observe('s1','a'*64,[('hypernym','s3')]),RelationSource.observe('s2','b'*64,[('hypernym','s4')]),RelationSource.observe('s3','c'*64,[('hypernym','s5')]),RelationSource.observe('s4','d'*64,[('hypernym','s5')])];p=TypedRelationComposition(atlas,src);a=LexicalPathAuthority(lex,p);f=LexicalPathField(a);l=lex.pin();g=p.pin();roles=('hypernym','hypernym');x=f.read(keys[0],(),roles,expected_lexical=l,expected_paths=g);y=f.read(keys[3],(),roles,expected_lexical=l,expected_paths=g);self.assertTrue(f.verify(x,keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(f.verify(replace(x,execution_permitted=True),keys[0],(),expected_lexical=l,expected_paths=g));self.assertFalse(x.field.flags.writeable);self.assertTrue(np.array_equal(f.read(keys[0],(),roles,expected_lexical=l,expected_paths=g,kind='endpoint').field,f.read(keys[3],(),roles,expected_lexical=l,expected_paths=g,kind='endpoint').field));self.assertFalse(np.array_equal(x.field,y.field));g2=p.revoke('s3','hypernym','s5',expected_pin=g,expected_source=src[2].digest());self.assertFalse(f.verify(x,keys[0],(),expected_lexical=l,expected_paths=g2));n=f.read(keys[0],(),roles,expected_lexical=l,expected_paths=g2);self.assertTrue(np.all(n.field==0));self.assertTrue(np.array_equal(y.field,f.read(keys[3],(),roles,expected_lexical=l,expected_paths=g2).field))
