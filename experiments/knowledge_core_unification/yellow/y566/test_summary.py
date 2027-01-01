import json
from pathlib import Path
def test_prospective_opportunity_negative():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert a['physical_ticks']==180 and a['source_attempts']==a['mapped']==6 and a['robust_changed']==0
 assert [o['seed'] for o in a['owners']]==[28371,28373,28377]
 for k in ('fast','slow','mix'):
  r=a['comparison'][k];assert r['faster']==0 and r['tie']==2 and r['slower']==4
  assert r['remaining_prefix_better']==0 and r['remaining_prefix_equal']==29 and r['remaining_prefix_worse']==7
 r=a['comparison']['robust'];assert r['faster']==r['slower']==0 and r['tie']==6 and r['remaining_prefix_equal']==36
