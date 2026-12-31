import unittest
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
class TestLexicalPathAuthority(unittest.TestCase):
    def test_dual_pins_and_ambiguous_path(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);base=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);comp=ContextComposer(base,np.ones(5));atlas=RelationAtlas(('s1','s2','s3','s4','s5')+tuple(f'lex:{i}' for i in range(5)),('has_sense','hypernym'),21,1024)
        senses=[SenseRecord.observe('s1','a'*64,[0],['w1']),SenseRecord.observe('s2','b'*64,[0],['w2']),SenseRecord.observe('s3','c'*64,[3],['w4'])];lex=LexicalSenseAuthority(base,comp,atlas,senses,lambda w:keys[int(w[1:])]);src=[RelationSource.observe('s1','a'*64,[('hypernym','s3')]),RelationSource.observe('s2','b'*64,[('hypernym','s4')]),RelationSource.observe('s3','c'*64,[('hypernym','s5')]),RelationSource.observe('s4','d'*64,[('hypernym','s5')])];paths=TypedRelationComposition(atlas,src);au=LexicalPathAuthority(lex,paths);lp=lex.pin();pp=paths.pin();roles=('hypernym','hypernym');x=au.query(keys[0],(),roles,expected_lexical=lp,expected_paths=pp);self.assertEqual(x.status,'ambiguous-sense');self.assertEqual({y[0] for y in x.paths},{'s1','s2'});self.assertTrue(au.verify(x,keys[0],(),expected_lexical=lp,expected_paths=pp));self.assertFalse(au.verify(replace(x,execution_permitted=True),keys[0],(),expected_lexical=lp,expected_paths=pp));self.assertEqual(au.query(keys[0],(),roles,expected_lexical=lp,expected_paths=pp,sense_limit=1).status,'sense-limit')
        p2=paths.revoke('s3','hypernym','s5',expected_pin=pp,expected_source=src[2].digest());self.assertIsNone(au.query(keys[0],(),roles,expected_lexical=lp,expected_paths=pp));y=au.query(keys[0],(),roles,expected_lexical=lp,expected_paths=p2);self.assertEqual(x.lexical,y.lexical);self.assertEqual({v[0]:v[3].paths for v in y.paths}['s1'],());self.assertEqual({v[0]:v[3].paths for v in y.paths}['s2'],(('s2','s4','s5'),))
        l2=lex.revoke('s1',expected_pin=lp,expected_source=senses[0].digest());self.assertIsNone(au.query(keys[0],(),roles,expected_lexical=lp,expected_paths=p2));z=au.query(keys[0],(),roles,expected_lexical=l2,expected_paths=p2);self.assertEqual(z.status,'single-observed-sense')
