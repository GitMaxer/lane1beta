import copy,json,sys,unittest
from pathlib import Path
from review_g13e import inv,RESEARCH
vocab=Path(sys.argv.pop(1));packet=json.loads((RESEARCH/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())
class T(unittest.TestCase):
 def test_original(self):
  _,z=inv(packet,vocab);self.assertEqual(len(z['query_marker_pairs']),24);self.assertEqual(len(z['train_sources']),8)
 def test_tampered_marker(self):
  q=copy.deepcopy(packet);q['rows'][0]['query']['marker']['literal']='last'
  with self.assertRaises(RuntimeError):inv(q,vocab)
 def test_tampered_bpe(self):
  q=copy.deepcopy(packet);q['rows'][0]['bpe']['ids'][0]+=1
  with self.assertRaises(RuntimeError):inv(q,vocab)
if __name__=='__main__':unittest.main()
