import unittest
import numpy as np
from .corpus_context_bank import Packet,ContextBank
from .context_composer import ContextComposer
from .typed_semantic_microzone import RelationAtlas
from .lexical_sense_authority import LexicalSenseAuthority,SenseRecord
from .lexical_source_archive import export_lexical_archive,restore_lexical_archive
class TestLexicalArchive(unittest.TestCase):
    def test_exact_restore_history(self):
        rng=np.random.default_rng(42);keys=rng.normal(size=(8,64));proj=rng.normal(size=(8,256));fit=[Packet.observe('fit',[[0,1,2,3,4,5,6,7]])];support=[Packet.observe(str(i),[[0,1,2,3,4,5,6,7]]) for i in range(3)]
        b=ContextBank(keys,proj,fit,support,min_sources=2);c=ContextComposer(b,np.ones(8));a=RelationAtlas(tuple('lex:'+str(i) for i in range(8))+('s','t','u'),('has_sense',),358,1024,packed=True,packed_popcount=True);enc=lambda _:keys[0];ep='f'*64
        for mode in (False,True):
            s=SenseRecord.observe('s','a'*64,[0],['w']);t=SenseRecord.observe('t','b'*64,[2],['w']);o=LexicalSenseAuthority(b,c,a,[s,t],enc,merkle_pin=mode);p=o.pin();z=SenseRecord.observe('u','c'*64,[0,1],['w']);q=o.admit_source(z,expected_pin=p);rev=SenseRecord.observe('u','d'*64,[1],['new']);q=o.replace_source(rev,expected_pin=q,expected_source=z.digest());q=o.revoke('t',expected_pin=q,expected_source=t.digest());blob,h=export_lexical_archive(o,expected_pin=q,encoder_pin=ep)
            k=restore_lexical_archive(blob,b,c,a,enc,expected_archive=h,expected_owner=q,expected_encoder=ep)
            self.assertEqual(export_lexical_archive(k,expected_pin=q,encoder_pin=ep),(blob,h));self.assertEqual(o.query(keys[1],(),expected_pin=q),k.query(keys[1],(),expected_pin=q))
            with self.assertRaises(ValueError):k.replace_source(z,expected_pin=q,expected_source=rev.digest())
            with self.assertRaises(ValueError):k.admit_source(t,expected_pin=q)
            with self.assertRaises(ValueError):restore_lexical_archive(blob,b,c,a,enc,expected_archive=h,expected_owner=q,expected_encoder='e'*64)
            with self.assertRaises(ValueError):restore_lexical_archive(blob+b'bad',b,c,a,enc,expected_archive=h,expected_owner=q,expected_encoder=ep)
