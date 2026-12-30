"""Read-only summary of frozen G13e ordered donor phase mismatch."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np
from prior_ordered_reference import PREFIX_SHA,PREFIX_LINES,PREFIX_BYTES
def decode(r):
 b=base64.b64decode(r['b64'],validate=True);assert hashlib.sha256(b).hexdigest()==r['sha256']
 a=np.frombuffer(b,dtype=r['dtype']).reshape(r['shape']);assert np.isfinite(a).all();return a
def analyze(path):
 h=hashlib.sha256();n=z=0;lessons=[];panels=[];terminal=None
 for l in Path(path).open('rb'):
  r=json.loads(l);h.update(l);n+=1;z+=len(l)
  if r['stage']=='lesson_complete' and r['arm']=='ordered':lessons.append(r)
  if r['stage']=='panel' and r['arm']=='ordered_natural':panels.append(r)
  if r['stage']=='arm_terminal'and r['arm']=='ordered':terminal=r;break
 assert n==PREFIX_LINES and z==PREFIX_BYTES and h.hexdigest()==PREFIX_SHA and len(lessons)==48 and len(panels)==24 and terminal['status']=='COMPLETE'
 teacher=collections.defaultdict(list)
 for r in lessons:
  pos=collections.defaultdict(list)
  for e in r['events']:
   if e['stage']=='physical'and not e['prep'] and e['position']in (0,1):pos[e['position']].append(int(np.count_nonzero(decode(e['spikes']))))
  for p,spikes in pos.items():teacher[(r['wave'],p)].append(spikes)
 panel_rows=[]
 for r in panels:
  q=r['receipts'][0];p=[e for e in r['events']if e['stage']=='physical'and not e['prep']and e['position']==0];sp=[int(np.count_nonzero(decode(e['spikes'])))for e in p]
  panel_rows.append(dict(key=r['key'],split=r['split'],status=q['status'],eventful=q['eventful'],window_ticks=[w['actual_ticks']for w in q['windows']],actual_spikes=sp,source_route_proof=r['read_route_proof']['qualified'],source_ledger_route=r['ledger_route']['qualified']))
 groups={}
 for (wave,p),v in teacher.items():
  assert len(v)==8
  groups[f'wave{wave}-position{p}']=dict(lesson_count=len(v),tick_lengths=collections.Counter(map(len,v)),any_spikes_per_tick=[sum(i<len(x)and x[i]>0 for x in v)for i in range(max(map(len,v)))],spikes_by_lesson=v)
 return dict(donor_prefix_sha=PREFIX_SHA,ordered_lessons=48,ordered_native_train_ticks=terminal['train_ticks'],trained_W=terminal['W'],trained_historical_owner=terminal['owner'],teacher=groups,free_panel=dict(n=len(panel_rows),eventful=sum(x['eventful']for x in panel_rows),route_proof=sum(x['source_route_proof']for x in panel_rows),source_ledger=sum(x['source_ledger_route']for x in panel_rows),windows=collections.Counter('+'.join(map(str,x['window_ticks']))for x in panel_rows),cases=panel_rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=analyze(a.raw);a.out.write_text(json.dumps(d,indent=2));print({q:d['teacher'][q]for q in ('wave6-position0','wave6-position1')});print({k:v for k,v in d['free_panel'].items()if k!='cases'})
