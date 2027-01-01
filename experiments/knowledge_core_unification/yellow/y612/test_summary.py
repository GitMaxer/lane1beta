import json
from pathlib import Path
def test_archived_event_transfer():
 x=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in x['owners']]==[28601,28603,28607]
 assert x['already_counted_committed']==6228 and x['committed']==x['speculative']==0
 assert x['strict_archived_varied_event_potential'] and x['full_observation_coverage']
 p=x['pooled']; b=p[x['best_baseline']]; a=p['logistic']
 assert a['rows']==b['rows']==6144 and a['nonempty_actual']==2090
 assert abs(x['pooled_gain']-(1-a['nll']/b['nll']))<1e-12
 assert all(r['gain']>=.05 for r in x['owners'])
 for c in x['contexts']:
  assert c['logistic']['rows']==1536 and c['logistic']['nll']<min(v['nll'] for k,v in c.items() if 'beta' in k)
 assert x['switch_first']['logistic']['rows']==765
 assert not x['physical_authority'] and not x['production_activation']
