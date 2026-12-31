import unittest,tempfile
from pathlib import Path
from hashlib import sha256
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
from .typed_journal_segments import seal_segment,write_new_segment,recover_segments
class TestSegments(unittest.TestCase):
    def test_exact_segment_replay_and_gap(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r',),360,1024);s=RelationSource.observe('0','a'*64,[('r','1')]);j=TypedSourceJournal(a,[s]);p=j.owner.pin();base=j.seal(expected_pin=p);h=sha256(base).hexdigest();r=RelationSource.observe('1','b'*64,[('r','2')]);q=j.admit(r,expected_pin=p);b0,h0=seal_segment(j,start=0,end=1,expected_pin=q,anchor_archive=h)
        q2=j.revoke('1','r','2',expected_pin=q,expected_source=r.digest());b1,h1=seal_segment(j,start=1,end=2,expected_pin=q2,anchor_archive=h)
        x=recover_segments(a,base,(b0,b1),base_archive=h,base_pin=p,expected_segments=(h0,h1),expected_final=q2);self.assertEqual(x.seal(expected_pin=q2),j.seal(expected_pin=q2))
        for seg,dig in [((b1,),(h1,)),((b0,),(h0,)),((b1,b0),(h1,h0)),((b0+b'x',b1),(h0,h1))]:
            with self.assertRaises(ValueError):recover_segments(a,base,seg,base_archive=h,base_pin=p,expected_segments=dig,expected_final=q2)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'seg';write_new_segment(path,b0,h0);self.assertEqual(path.read_bytes(),b0)
            with self.assertRaises(FileExistsError):write_new_segment(path,b0,h0)
