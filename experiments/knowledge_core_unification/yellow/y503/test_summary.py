import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());o=d['owners'];assert d['physical_ticks']==1772 and [a['seed'] for a in o]==[28041,28043,28047];rows=[r for a in o for r in a['attempts']]
 assert len(rows)==12 and sum(r['arms']['no_drive']['status']=='shadow_complete' for r in rows)==12
 for arm in ('branch_stock','active','tonic_sham'):assert sum(r['arms'][arm]['field']['qualified'] for r in rows)==4
 assert sum(r['strict_active_sham']['strict'] for r in rows)==10
 assert sum(r['arms']['active']['tonic_spent_units'] for r in rows)==1638
 assert sum(r['arms']['active']['counts']['actual_tonic_nonzero'] for r in rows)==2
 assert sum(r['arms'][m]['counts']['local_calls'] for r in rows for m in ('branch_stock','active','tonic_sham'))==172
 assert all(r['arms'][m]['branch_inverse_error']==0 for r in rows for m in ('branch_stock','active','tonic_sham'))
