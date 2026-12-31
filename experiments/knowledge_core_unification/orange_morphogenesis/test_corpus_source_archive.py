import unittest
from hashlib import sha256
import numpy as np
from .corpus_context_bank import Packet,PackedPacket,ContextBank
from .corpus_source_archive import export_source_archive,restore_source_archive
class TestCorpusSourceArchive(unittest.TestCase):
    def test_strict_roundtrip_lifecycle(self):
        keys=np.eye(64)[:5];proj=np.eye(5);fit=[Packet.observe('fit',[[0,1,2,3,4,0,1,2]])];a=Packet.observe('a',[[0,1,0,1]]);b=PackedPacket.observe('b',[[0,2,0,1]]);c=PackedPacket.observe('c',[[3,4,3,4]])
        bank=ContextBank(keys,proj,fit,[a,b],min_sources=1,radius=1);p=bank.replace('a',c,expected_pin=bank.pin(),expected_old=a.pin)
        blob,sha=export_source_archive(bank,expected_pin=p);self.assertEqual(export_source_archive(bank,expected_pin=p),(blob,sha))
        new=restore_source_archive(blob,keys,proj,expected_archive=sha,expected_owner=p);self.assertEqual(new.pin(),p);self.assertEqual(new.diagnostic_state(),bank.diagnostic_state())
        with self.assertRaises(ValueError):new.add(a,expected_pin=p)
        for wrong in [(blob,keys,proj,sha,'0'*64),(blob+b'x',keys,proj,sha,p),(blob,keys,proj*2,sha,p),(blob[:-2],keys,proj,sha256(blob[:-2]).hexdigest(),p)]:
            x,k,z,h,o=wrong
            with self.assertRaises(ValueError):restore_source_archive(x,k,z,expected_archive=h,expected_owner=o)
        q=new.revoke('fit',expected_pin=p);b0,h0=export_source_archive(new,expected_pin=q);m=restore_source_archive(b0,keys,proj,expected_archive=h0,expected_owner=q);self.assertIsNone(m.admit(keys[3],expected_pin=q))
