import json
from pathlib import Path
def test_actual_scope():
 d=json.loads(Path(__file__).with_name('actual.json').read_text());assert d['status']=='complete' and d['committed_ticks']==8 and d['preview_ticks']==3 and len(d['rows'])==3
 assert all(r['before_sha']==r['restored_sha'] and r['result']['equal'] and not r['changed']['equal'] for r in d['rows'])
