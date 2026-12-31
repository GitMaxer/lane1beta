import unittest
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
class TestLexicalSenseAuthority(unittest.TestCase):
    def test_numeric_membership_rank_and_two_source_lifecycle(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]])
        base=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);comp=ContextComposer(base,np.ones(5));atlas=RelationAtlas(('s1','s2','s3')+tuple(f'lex:{i}' for i in range(5)),('has_sense',),21,1024)
        src=[SenseRecord.observe('s1','a'*64,[0],['w1']),SenseRecord.observe('s2','b'*64,[0],['w2']),SenseRecord.observe('s3','c'*64,[3],['w4'])]
        au=LexicalSenseAuthority(base,comp,atlas,src,lambda w:keys[int(w[1:])]);p=au.pin()
        q=au.query(keys[0],[keys[1]],expected_pin=p);self.assertIsNotNone(q);self.assertEqual({x[0] for x in q.hypotheses},{'s1','s2'});self.assertTrue(q.inferred);self.assertFalse(q.execution_permitted)
        self.assertEqual(au.requalify(q,keys[0],[keys[1]],expected_pin=p),q);self.assertIsNone(au.requalify(q,keys[0],[keys[2]],expected_pin=p))
        old=au.diagnostic_membership(3);pp=au.revoke('s1',expected_pin=p,expected_source=src[0].digest());self.assertIsNone(au.requalify(q,keys[0],[keys[1]],expected_pin=p));self.assertEqual(old,au.diagnostic_membership(3));qq=au.query(keys[0],[keys[1]],expected_pin=pp);self.assertEqual(tuple(x[0] for x in qq.hypotheses),('s2',))
        base.revoke('a',expected_pin=base.pin());self.assertIsNone(au.query(keys[0],[keys[1]],expected_pin=pp));new=au.refresh_context(expected_pin=pp);self.assertNotEqual(pp,new)
