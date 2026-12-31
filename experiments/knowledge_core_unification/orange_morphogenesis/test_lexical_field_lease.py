import unittest,threading
from dataclasses import replace
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .compositional_context_authority import ContextComposer
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
from .typed_relation_composition import TypedRelationComposition
from .lexical_path_authority import LexicalPathAuthority
from .lexical_path_field import LexicalPathField
from .lexical_field_lease import LexicalFieldLease
class TestFieldLease(unittest.TestCase):
    def fixture(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=Packet.observe('b',[[0,2,0,1]]);c=Packet.observe('c',[[3,4,3,4]]);base=ContextBank(keys,proj,fit,[a,b,c],min_sources=1,radius=1);comp=ContextComposer(base,np.ones(5));atlas=RelationAtlas(('s1','s2','s3','s4','s5')+tuple(f'lex:{i}' for i in range(5)),('has_sense','hypernym'),21,1024);senses=[SenseRecord.observe('s1','a'*64,[0],['w1'])];lex=LexicalSenseAuthority(base,comp,atlas,senses,lambda w:keys[int(w[1:])]);src=[RelationSource.observe('s1','a'*64,[('hypernym','s3')]),RelationSource.observe('s3','c'*64,[('hypernym','s5')])];p=TypedRelationComposition(atlas,src);a=LexicalPathAuthority(lex,p);f=LexicalPathField(a);l=lex.pin();g=p.pin();x=f.read(keys[0],(),('hypernym','hypernym'),expected_lexical=l,expected_paths=g);return keys,p,src,f,l,g,x
    def test_owner_cue_lifecycle(self):
        keys,p,src,f,l,g,x=self.fixture();q=LexicalFieldLease(f,x,keys[0],(),expected_lexical=l,expected_paths=g)
        with self.assertRaises(ValueError):LexicalFieldLease(f,replace(x,execution_permitted=True),keys[0],(),expected_lexical=l,expected_paths=g)
        with q.current(f,keys[0],()) as a:self.assertTrue(np.array_equal(a,x.field));self.assertFalse(a.flags.writeable)
        with q.current(f,keys[1],()) as a:self.assertIsNone(a)
        with q.current(LexicalPathField(f.authority),keys[0],()) as a:self.assertIsNone(a)
        p.revoke('s3','hypernym','s5',expected_pin=g,expected_source=src[1].digest())
        with q.current(f,keys[0],()) as a:self.assertIsNone(a)
        q.close()
    def test_scope_serializes_other_thread_writer(self):
        keys,p,src,f,l,g,x=self.fixture();q=LexicalFieldLease(f,x,keys[0],(),expected_lexical=l,expected_paths=g);started=threading.Event();done=threading.Event()
        def writer():started.set();p.revoke('s3','hypernym','s5',expected_pin=g,expected_source=src[1].digest());done.set()
        with q.current(f,keys[0],()) as a:
            t=threading.Thread(target=writer);t.start();self.assertTrue(started.wait(1));self.assertFalse(done.wait(.02));self.assertTrue(np.array_equal(a,x.field))
        t.join(1);self.assertTrue(done.is_set())
        with q.current(f,keys[0],()) as a:self.assertIsNone(a)
