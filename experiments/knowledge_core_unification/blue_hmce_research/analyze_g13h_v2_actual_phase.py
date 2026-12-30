#!/usr/bin/env python3
"""Posttest exact physical-frame factorial localization; no owner or fitting."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np
PIN='82c050345d278c03586a7fd8cb43b1b2f151f31c9493df1ee7dc9721e638368c'
FIELDS=('input','router','spikes','mesh','weights','final','winner')
CONTRASTS=(('order_at_A','AB_A','BA_A'),('order_at_B','AB_B','BA_B'),('motor_at_AB','AB_A','AB_B'),('motor_at_BA','BA_A','BA_B'))
def digest(x):return hashlib.sha256(x).hexdigest()
def frame(e):
 out={}
 for k in FIELDS:
  x=e[k];b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);assert digest(b)==x['sha256']and np.isfinite(a).all();out[k]=dict(sha=x['sha256'],dtype=x['dtype'],shape=x['shape'],nonzero=int(np.count_nonzero(a)))
 return dict(tick=e['tick'],fields=out,active=e['active'])
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();cs=collections.defaultdict(dict);iso=[];t=None
 with a.raw.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='event_observation':iso.extend(dict(source=r['source'],frame=frame(x))for x in r['receipt']['actual_events']if x['stage']=='physical')
   elif r['stage']=='panel' and not r['bare']:
    assert r['proof']['qualified']and r['committed_first_read'];ps=[e for e in r['events']if e['stage']=='physical'];pre=[frame(e)for e in ps if e['prep']];assert len(pre)==3;cs[r['key']][r['cell']]=dict(pre=pre,all=[frame(e)for e in ps],physical_raw=ps,proof=r['proof'],read=r['committed_first_read']['read_sha'],score=r['ranks'][0]['score_f32_sha256'])
   elif r['stage']=='terminal':t=r
 assert h.hexdigest()==PIN and t['status']=='COMPLETE_READ_ONLY_ORDER_MOTOR_FACTORIAL'and len(cs)==12 and all(len(v)==4 for v in cs.values());rows=[];zero=[]
 for k,v in cs.items():
  for cell,r in v.items():zero.append(dict(source=k,cell=cell,prep=r['pre']))
  for name,aa,bb in CONTRASTS:
   x,y=v[aa],v[bb];same=[]
   for i,(l,r)in enumerate(zip(x['pre'],y['pre'])):same.append(dict(frame=i,exact={k:l['fields'][k]['sha']==r['fields'][k]['sha']for k in FIELDS}))
   if name.startswith('order'):assert same[2]['exact']['input']and not same[0]['exact']['input']and not same[1]['exact']['input']
   else:assert all(all(x['exact'].values())for x in same[:2])and not same[2]['exact']['input']
   rows.append(dict(source=k,contrast=name,frames=same,same_committed_read=x['read']==y['read'],same_full_first_score=x['score']==y['score']))
 cross=[]
 for z in t['opposite_literal_same_cell']:
  x,y=cs[z['left']][z['cell']],cs[z['right']][z['cell']];cross.append(dict(left=z['left'],right=z['right'],cell=z['cell'],all_actual_physical_equal=x['physical_raw']==y['physical_raw'],committed_read_equal=x['read']==y['read'],full_first_score_equal=x['score']==y['score']))
 summary={}
 for name,_,_ in CONTRASTS:
  z=[r for r in rows if r['contrast']==name];summary[name]=dict(pairs=len(z),frame_different=[{k:sum(not r['frames'][i]['exact'][k]for r in z)for k in FIELDS}for i in range(3)],read_different=sum(not r['same_committed_read']for r in z),score_different=sum(not r['same_full_first_score']for r in z))
 out=dict(raw_sha256=h.hexdigest(),source_observation_frames=len(iso),isolated_zero_spike_mesh=sum(all(x['frame']['fields'][k]['nonzero']==0 for k in ('spikes','mesh'))for x in iso),factorial_panels=len(zero),zero_spike_mesh_each_prep=[sum(all(z['prep'][i]['fields'][k]['nonzero']==0 for k in ('spikes','mesh'))for z in zero)for i in range(3)],phase_contrasts=summary,rows=rows,actual_prep_frames=zero,isolated_frames=iso,opposite_literal_same_cell=cross,scope='Actual same-owner first two event physical output vs identical/changed third motor contrasts. Zero initial zonal spikes/Mesh does not prove no internal latent state. No inferred causal router substrate, learning, hidden answer or tuning.')
 a.out.write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n');print(json.dumps({k:v for k,v in out.items()if k in ('raw_sha256','source_observation_frames','isolated_zero_spike_mesh','factorial_panels','zero_spike_mesh_each_prep','phase_contrasts')},sort_keys=True))
if __name__=='__main__':main()
