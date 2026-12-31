import json,tempfile,unittest
from pathlib import Path
from .materialize_native_candidate import prepare,runtime_digest,REVIEWED,CANDIDATE,MARKER,PAYLOADS,sha

class NativeCandidateMaterializerTest(unittest.TestCase):
    def test_isolated_copy_and_immutable_reviewed_source(self):
        root=Path(__file__).resolve().parents[3]
        # Full candidate-suite execution occurs in the explicitly marked copy.
        # This test verifies that copy identity, not recursively materializing
        # a second candidate; ordinary reviewed source separately exercises
        # the materialization and refusal contract.
        if (root/MARKER).is_file():
            info=json.loads((root/MARKER).read_text());self.assertEqual(runtime_digest(root),CANDIDATE);self.assertFalse(info['production_qualified']);self.assertFalse(info['wave42_qualified']);self.assertFalse((root/'.git').exists())
            for k,v in PAYLOADS.items():self.assertEqual(sha((root/'ziwago/cortex'/k).read_bytes()),v)
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):prepare(root,Path(td)/'second-candidate')
            return
        self.assertEqual(runtime_digest(root),REVIEWED)
        with tempfile.TemporaryDirectory() as td:
            dest=Path(td)/'candidate';info=prepare(root,dest);self.assertEqual(runtime_digest(root),REVIEWED);self.assertEqual(runtime_digest(dest),CANDIDATE);self.assertFalse((dest/'.git').exists());self.assertFalse(info['production_qualified']);self.assertTrue((dest/MARKER).is_file());self.assertFalse((dest/'tools').exists())
            for k in PAYLOADS:self.assertFalse((root/'ziwago/cortex'/k).exists())
            with self.assertRaises(ValueError):prepare(root,dest)
            with self.assertRaises(ValueError):prepare(dest,Path(td)/'second-candidate')
