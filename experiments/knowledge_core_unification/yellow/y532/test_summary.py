import json
from pathlib import Path
def test_actual_parity():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());assert d['status']=='complete' and d['committed_ticks']==8 and d['preview_ticks']==3 and len(d['rows'])==3
 assert all(r['before_sha']==r['before_fast']==r['restored_sha']==r['restored_fast'] and r['changed_sha']!=r['before_sha'] for r in d['rows'])
