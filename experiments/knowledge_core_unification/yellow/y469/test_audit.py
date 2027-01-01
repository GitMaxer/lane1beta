import json
from pathlib import Path

def test_frozen_actual_counterfactuals():
 p=Path(__file__).parent;a=json.loads((p/'actual.json').read_text());q=json.loads((p/'interrupted.json').read_text());assert len(a)==3 and sum(r['ticks'] for r in a)==3048 and q['archived_ticks']==516
 for r in a:
  assert all(r[k] for k in ('B_full_restore_bitwise','C_same_bitwise','final_C_rollback_exact'))
  for name in ('B_prior','B_full_restore'):assert sum(v['correct'] and v['eos'] for v in r['arms'][name]['held']['rows'])==4
  for name in ('pyramidal','dendrite','chemistry','all','same'):
   assert r['arms'][name]['swap']['all_nonselected_bytes_exact'] and not any(v['correct'] for v in r['arms'][name]['held']['rows'] if v['phase'] in ('B','C'))
