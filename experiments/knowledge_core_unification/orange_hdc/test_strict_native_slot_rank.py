import unittest,json
from pathlib import Path
from strict_native_slot_rank import rank_slot
from source_bound_sbc import rank
class LiveSlotMetric(unittest.TestCase):
 def test_archived_actual_current_slot_and_scores(self):
    x=json.loads((Path(__file__).parent/'HDC136_NATIVE_13603.json').read_text());self.assertEqual(x['status'],'complete')
    table={r['episode_id']:{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in x['historical_address_roster']};n=x['geometry'][1];bl=x['geometry'][2]
    for r in x['arms']['cue_token_bound']['actual_retrieval']:
     key=table[r['slot_ids'][0]]['key'];query=tuple(tuple(c)for c in r['raw_query'])
     actual=rank_slot(query,table,key,n,bl,5)
     self.assertEqual([(i,s)for i,s,h in actual],rank(query,[v for v in table.values()if v['key']==key],n,bl))
     self.assertEqual([(i,round(s/x['geometry'][0],4))for i,s,h in actual],[(i,s)for i,s in zip(r['returned'],r['returned_scores'])if i in r['slot_ids']])
     self.assertTrue(all(i in r['slot_ids']and 1<=h<=4 for i,s,h in actual))
     self.assertEqual(rank_slot(query,table,key,n,bl,1),actual[:1])
     with self.assertRaises((ValueError,RuntimeError)):rank_slot(query,table,key,n,bl,0)
     bad={**table};i=r['slot_ids'][0];bad[i]={**bad[i],'salience':float('nan')}
     with self.assertRaises((ValueError,RuntimeError)):rank_slot(query,bad,key,n,bl,5)
