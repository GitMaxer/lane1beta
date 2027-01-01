import json,collections
from pathlib import Path
P=Path(__file__).parent
def count(path,k):
 c=collections.Counter()
 for d in json.loads(path.read_text()):
  for a in d['arms']:c.update(a[k])
 return c
def test_primary():
 c=count(P/'actual.json','positive')
 assert c['pairs']==90 and c['any_spike']==43 and c['local_same_all']==85
 assert c['pairs']==c['branch_equal']==c['zone_spike_equal']==c['mesh_mask_equal']==c['event_equal']==c['qual_equal']
def test_repeat():
 for k,n in [('positive',32),('zero',39)]:
  c=count(P/'repeated.json',k);assert c['pairs']==c['zone_spike_equal']==c['mesh_mask_equal']==c['event_equal']==n
