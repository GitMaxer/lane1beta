import unittest,tempfile
from pathlib import Path
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
class TestTypedJournal(unittest.TestCase):
    def test_exact_restore_and_no_overwrite(self):
        ids=tuple(map(str,range(40)));a=RelationAtlas(ids,('r',),357,1024);s=RelationSource.observe('0','a'*64,[('r','1')]);j=TypedSourceJournal(a,[s]);p=j.owner.pin();s1=RelationSource.observe('1','b'*64,[('r','2')]);q=j.admit(s1,expected_pin=p);s2=RelationSource.observe('1','c'*64,[('r','3'),('r','4')]);q=j.replace(s2,expected_pin=q,expected_source=s1.digest());q=j.revoke('1','r','4',expected_pin=q,expected_source=s2.digest());x=j.owner.query('0',('r','r'),expected_pin=q)
        packed=RelationAtlas(ids,('r',),357,1024,packed=True,packed_popcount=True);b=j.seal(expected_pin=q);k=TypedSourceJournal.restore(packed,b,expected_pin=q);self.assertEqual(x,k.owner.query('0',('r','r'),expected_pin=q));self.assertEqual(k.seal(expected_pin=q),b)
        with self.assertRaises(ValueError):k.replace(s1,expected_pin=q,expected_source=s2.digest())
        with self.assertRaises(ValueError):TypedSourceJournal.restore(packed,b,expected_pin=p)
        with self.assertRaises(ValueError):TypedSourceJournal.restore(packed,b[:-1]+bytes([b[-1]^3]),expected_pin=q)
        with self.assertRaises(ValueError):TypedSourceJournal.restore(packed,b+b'x',expected_pin=q)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'journal';h=j.write_new(path,expected_pin=q);self.assertEqual(TypedSourceJournal.restore(packed,path.read_bytes(),expected_pin=q,expected_archive=h).owner.pin(),q)
            with self.assertRaises(FileExistsError):j.write_new(path,expected_pin=q)
        p2=j.owner.revoke('1','r','3',expected_pin=q,expected_source=s2.digest())
        with self.assertRaises(ValueError):j.seal(expected_pin=p2)
