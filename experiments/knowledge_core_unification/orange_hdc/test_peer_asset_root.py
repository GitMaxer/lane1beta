import os,tempfile,shutil,unittest
from pathlib import Path
from peer_asset_root import peer_asset_root,exact_bytes,ASSETS
class PeerAssetRoot(unittest.TestCase):
 @unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'exact BPE assets')
 def test_actual_flat_nested_and_cleanup(self):
    root=Path(os.environ['ORANGE_BPE_ASSETS']);actual=exact_bytes(root)
    with peer_asset_root(root)as peer:
        self.assertEqual(exact_bytes(peer/'data'/'gpt2'),actual)
        with peer_asset_root(peer)as same:self.assertEqual(same,peer)
    self.assertFalse(peer.exists());self.assertEqual(exact_bytes(root),actual)
 def test_invalid_missing_and_no_nested_fallback(self):
    with tempfile.TemporaryDirectory()as d:
      p=Path(d)
      with self.assertRaises(RuntimeError):
        with peer_asset_root(p):self.fail('missing allowed')
      for name in ASSETS:(p/name).write_bytes(b'wrong')
      with self.assertRaises(RuntimeError):
        with peer_asset_root(p):self.fail('wrong allowed')
      nested=p/'data'/'gpt2';nested.mkdir(parents=True)
      with self.assertRaises(RuntimeError):
        with peer_asset_root(p):self.fail('malformed nested allowed')
