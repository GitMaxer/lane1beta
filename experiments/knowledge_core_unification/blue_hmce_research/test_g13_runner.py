import json,unittest,copy
from run_g13_chronology_native import PACKET,source_inventory,signature,route_observation,coverage
class Inventory:
 def __init__(self,rows):self.ids={r['raw']:r['bpe']['ids']for r in rows};self.ids.update({e['span']['literal']:e['standalone_expected_bpe']['ids']for r in rows for e in (*r['events'],r['query'])})
 def encode_text(self,raw):return list(self.ids[raw])
class Tests(unittest.TestCase):
 def test_source_inventory(self):
  p=json.loads(PACKET.read_text());self.assertEqual(len(source_inventory(Inventory(p['rows']),p)),48)
 def test_caller_parity_only(self):
  a=dict(actual={},events=[dict(stage='stimulus_vector',caller=['native',2],ids=[1],vector='abc')],ranks=[],receipts=[]);b=copy.deepcopy(a);b['events'][0]['caller']=['wrapper',4];self.assertEqual(signature(a),signature(b));b['events'][0]['vector']='wrong';self.assertNotEqual(signature(a),signature(b))
 def test_no_physical(self):
  p=json.loads(PACKET.read_text());self.assertIsNone(route_observation(p['rows'][0],[],{'owner_after':'x','W_after':'y'},'x','y'));self.assertEqual(coverage([])['fit']['chronology'],dict(pairs=0,groups=0))
if __name__=='__main__':unittest.main()
