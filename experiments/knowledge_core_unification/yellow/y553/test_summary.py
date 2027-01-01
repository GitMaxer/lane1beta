import json
from pathlib import Path
def test_compact_fresh_held_cohort():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in a]==[28331,28333,28337]
 assert sum(r['initial_ticks']+r['robust_ticks'] for r in a)==5000
 assert sum(r['training_ticks'] for r in a)==120 and sum(r['score_rows'] for r in a)==507
 for r in a:
  assert r['evidence_rows']==24 and r['control']['admitted'] and r['control']['offset']==1 and r['control']['raw_max_drift']<=2e-6
  assert r['held']['robust']['correct']==12
  for x in r['held'].values():assert x['total']==x['natural_eos']==x['matched_initial']==12 and x['old_correct']==6
 for k in ('baseline','duration0_null','all_span_null'):
  assert sum(r['held'][k]['correct'] for r in a)==26 and sum(r['held'][k]['new_correct'] for r in a)==8
 assert sum(r['held']['robust']['new_correct'] for r in a)==18
