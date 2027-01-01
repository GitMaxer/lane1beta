"""Post-seal exact comparison of prequential decisions; no fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.trace.read_bytes();x=json.loads(raw);out={}
for m,arms in x.items():
 adaptive=arms['adaptive'];frozen=arms['frozen'];assert len(adaptive)==len(frozen);gain=lost=diff=changes=0;prev={}
 for u,v in zip(adaptive,frozen):
  assert (u['owner'],u['zone'],u['index'])==(v['owner'],v['zone'],v['index']) and u['update']['actual']==v['update']['actual'];k=(u['owner'],u['zone']);d,e=u['decision'],v['decision'];ev=u['update']['actual'];gain+=d['accepted'] and not e['accepted'] and ev;lost+=e['accepted'] and not d['accepted'] and ev;diff+=d['threshold']!=e['threshold']
  if k in prev:changes+=d['threshold']!=prev[k]
  prev[k]=d['threshold']
 out[m]=dict(gained_tp=gain,lost_tp=lost,threshold_diff_rows=diff,effective_threshold_changes=changes)
a.out.write_text(json.dumps(dict(trace_sha=sha256(raw).hexdigest(),models=out),indent=2));print(out)
