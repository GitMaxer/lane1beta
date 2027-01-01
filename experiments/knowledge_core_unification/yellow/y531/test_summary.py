import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('audit.json').read_text());assert d['committed_ticks']==36 and d['preview_ticks']==8 and d['full_exact_restore']==d['root_exact_restore']==8
 assert d['nonzero_actual_preview_local']==2 and d['preview_tonic_units']==461 and d['preview_actual_events']==16 and d['stock_actual_events']==14
 assert all(r['pre_sha']==r['restored_sha'] and r['snapshot_sha']==r['restored_snapshot_sha'] for r in d['rows'])
