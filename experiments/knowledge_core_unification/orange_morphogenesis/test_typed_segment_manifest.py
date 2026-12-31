import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_source_journal import TypedSourceJournal
from .typed_journal_segments import seal_segment,write_new_segment
from .typed_segment_manifest import manifest_bytes,publish_manifest,recover_manifest
class TestManifest(unittest.TestCase):
    def test_commit_marker_last_and_orphan(self):
        a=RelationAtlas(tuple(map(str,range(40))),('r',),367,1024);s=RelationSource.observe('0','a'*64,[('r','1')]);j=TypedSourceJournal(a,[s]);p=j.owner.pin()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);base=j.write_new(d/'base',expected_pin=p);m0,h0=manifest_bytes(sequence=0,base_archive=base,base_pin=p,segment_hashes=(),final_pin=p);publish_manifest(d,m0,expected_hash=h0)
            q=j.admit(RelationSource.observe('1','b'*64,[('r','2')]),expected_pin=p);b,h=seal_segment(j,start=0,end=1,expected_pin=q,anchor_archive=base);write_new_segment(d/'seg-00000000',b,h)
            m1,h1=manifest_bytes(sequence=1,base_archive=base,base_pin=p,segment_hashes=(h,),final_pin=q,parent=h0)
            with patch('experiments.knowledge_core_unification.orange_morphogenesis.typed_journal_segments.os.link',side_effect=OSError('injected before commit')):
                with self.assertRaises(OSError):publish_manifest(d,m1,expected_hash=h1)
            self.assertFalse((d/'manifest-00000001').exists());self.assertEqual(recover_manifest(a,d,0,expected_hash=h0,expected_final=p).owner.pin(),p)
            bad,bh=manifest_bytes(sequence=1,base_archive=base,base_pin=p,segment_hashes=(h,),final_pin='0'*64,parent=h0)
            with self.assertRaises(ValueError):publish_manifest(d,bad,expected_hash=bh)
            publish_manifest(d,m1,expected_hash=h1);self.assertEqual(recover_manifest(a,d,1,expected_hash=h1,expected_final=q).owner.pin(),q)
            q2=j.revoke('1','r','2',expected_pin=q,expected_source=j.owner._sources['1'].digest());b2,h2=seal_segment(j,start=1,end=2,expected_pin=q2,anchor_archive=base);m2,h22=manifest_bytes(sequence=2,base_archive=base,base_pin=p,segment_hashes=(h,h2),final_pin=q2,parent=h1)
            with self.assertRaises(FileNotFoundError):publish_manifest(d,m2,expected_hash=h22)
            self.assertFalse((d/'manifest-00000002').exists());write_new_segment(d/'seg-00000001',b2,h2);publish_manifest(d,m2,expected_hash=h22);self.assertEqual(recover_manifest(a,d,2,expected_hash=h22,expected_final=q2).seal(expected_pin=q2),j.seal(expected_pin=q2))
