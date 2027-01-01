import json
from pathlib import Path
def test_actual_easy_stock_control():
 a=json.loads(Path(__file__).with_name('summary.json').read_text())
 assert [r['seed'] for r in a]==[28361,28363,28367]
 assert sum(r['committed'] for r in a)==129 and sum(r['speculative'] for r in a)==69
 s=[v for r in a for v in r['sources']];assert len(s)==6
 for r in s:
  u,v,w=[r['arms'][k] for k in ('stock','joint','joint_sham')]
  assert u['field']==v['field']=='qualified_support_assisted' and w['field']=='refused'
  assert u['committed']==v['committed'] and u['speculative']==v['speculative']
  assert v['tonic_units']==w['tonic_units']==0
  assert v['counts']['active_preview']==w['counts']['active_preview']==0
 assert sum(r['joint_sham_matched']['same_window'] for r in s)==5
