"""Posthoc detached physical availability localization, exact frozen seed3677 receipt."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
EXPECTED='02c91b3fe4b36436774319909803c993dfab52b287c9a2efd7adc1fc7fdfb7ba'
def tensor(z):
 b=base64.b64decode(z['b64'],validate=True)
 assert hashlib.sha256(b).hexdigest()==z['sha256']
 a=np.frombuffer(b,dtype=z['dtype']).reshape(z['shape'])
 assert np.isfinite(a).all()
 return a
def analyze(path):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED
 out={}
 for line in path.open():
  r=json.loads(line)
  if r['stage']!='panel' or r['tag']!='post-A':continue
  p=[e for e in r['events']if e['stage']=='physical' and e['position']==0]
  assert p and [e['tick']for e in p]==list(range(p[0]['tick'],p[-1]['tick']+1))
  spikes=[int(np.count_nonzero(tensor(e['spikes'])))for e in p]
  mesh=float(np.linalg.norm(tensor(p[-1]['mesh'])))
  sel=[e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
  apical=[e for e in r['scoped']if e['stage']=='scoped_apical' and e.get('trace_status')=='unique']
  assert len(sel)==1 and len(apical)==(2 if r['exact']else 1) and all(e['row']==sel[0]['row']for e in apical)
  rec=r['receipts'][0];wins=[w['final_zonal_event']for w in rec['windows']]
  if r['exact']:
   assert rec['eventful'] and wins==[True]and sum(spikes)>0 and r['actual']['learned_eos']
  else:
   assert rec['status']=='no_mesh_event' and wins==[False,False] and spikes==[0]*6 and not r['actual']['learned_eos']
  out[r['key']]=dict(exact=r['exact'],first_status=rec['status'],windows=wins,spikes_per_tick=spikes,first_spikes_total=sum(spikes),final_spikes=spikes[-1],final_mesh_l2=mesh,authority_row=sel[0]['row'],apical_row=apical[0]['row'])
 assert len(out)==24
 groups={}
 for k,good in [('success',True),('failure',False)]:
  c=[r for r in out.values()if r['exact']==good];assert len(c)==12
  groups[k]=dict(n=len(c),actual_authority_and_unique_apical=len(c),minmax={f:[min(r[f]for r in c),max(r[f]for r in c)]for f in ('first_spikes_total','final_spikes','final_mesh_l2')})
 return dict(source_sha256=EXPECTED,posthoc=True,scope='first native token position only',groups=groups,cases=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=analyze(a.input);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['groups'])
