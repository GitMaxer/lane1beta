import unittest
from unittest.mock import patch
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import SenseRecord,LexicalSenseAuthority
class TestLexicalRevision(unittest.TestCase):
    def test_exact_membership_and_atomic_failure(self):
        for mode in (False,True):self.check_revision(mode)
    def check_revision(self,mode):
        rng=np.random.default_rng(42);keys=rng.normal(size=(8,64));proj=rng.normal(size=(8,256));fit=[Packet.observe('fit',[[0,1,2,3,4,5,6,7]])];support=[Packet.observe(str(i),[[0,1,2,3,4,5,6,7]]) for i in range(3)]
        b=ContextBank(keys,proj,fit,support,min_sources=2);c=ContextComposer(b,np.ones(8));a=RelationAtlas(tuple('lex:'+str(i) for i in range(8))+('s','t','u'),('has_sense',),354,1024,packed=True,packed_popcount=True)
        s=SenseRecord.observe('s','a'*64,[0],['w']);t=SenseRecord.observe('t','b'*64,[2],['w']);old=LexicalSenseAuthority(b,c,a,[s,t],lambda _:keys[0],merkle_pin=mode);p=old.pin();x=old.query(keys[0],(),expected_pin=p);y=old.query(keys[2],(),expected_pin=p);self.assertEqual(x.hypotheses[0][0],'s');self.assertEqual(y.hypotheses[0][0],'t')
        z=SenseRecord.observe('u','c'*64,[0,1],['w'])
        with patch.object(LexicalSenseAuthority,'_pin_for',side_effect=RuntimeError('injected late fault')):
            with self.assertRaises(RuntimeError):old.admit_source(z,expected_pin=p)
        self.assertEqual(old.pin(),p);self.assertEqual(old.query(keys[0],(),expected_pin=p),x)
        q=old.admit_source(z,expected_pin=p);self.assertIsNone(old.query(keys[0],(),expected_pin=p));self.assertEqual({v[0] for v in old.query(keys[0],(),expected_pin=q).hypotheses},{'s','u'})
        y2=old.query(keys[2],(),expected_pin=q);self.assertEqual(y.membership_receipt,y2.membership_receipt);self.assertEqual(y.hypotheses,y2.hypotheses)
        rev=SenseRecord.observe('u','d'*64,[1],['new']);r=old.replace_source(rev,expected_pin=q,expected_source=z.digest());self.assertEqual({v[0] for v in old.query(keys[0],(),expected_pin=r).hypotheses},{'s'})
        with self.assertRaises(ValueError):old.replace_source(z,expected_pin=r,expected_source=rev.digest())
        r2=old.revoke('u',expected_pin=r,expected_source=rev.digest())
        with self.assertRaises(ValueError):old.admit_source(z,expected_pin=r2)
