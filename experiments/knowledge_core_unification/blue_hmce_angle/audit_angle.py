import argparse,base64,gzip,hashlib,json,math,collections
from pathlib import Path
import numpy as np
def req(v,m):
 if not v:raise RuntimeError(m)
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:
  for l in f:yield json.loads(l)
def unpack(d):
 b=base64.b64decode(d['b64'],validate=True);a=np.frombuffer(b,dtype=d['dtype']);req(a.shape==(64,)and hashlib.sha256(b).hexdigest()==d['sha256']and np.isfinite(a).all(),'exact 64D bytes');return a
def one(p):
 raw=list(read(p));s=raw[0];t=raw[-1];req(t['stage']=='terminal'and t['status']=='COMPLETE'and t['train_ticks']==0 and t['owner']==s['owner'],'no native training and restored')
 ps=[x for x in raw if x['stage']=='panel'];req(len(ps)==80,'exact free panel inventory')
 rows=collections.defaultdict(dict)
 for z in ps:
  req(z['owner_after']==s['owner']and z['W_after']==s['W'],'same pristine owner W')
  for q,v in zip(z['ranks'],z['receipts']):
   b=base64.b64decode(q['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');req(len(a)==50257 and hashlib.sha256(b).hexdigest()==q['score_f32_sha256']and np.isfinite(a).all(),'full-vocab native score')
   if q['eventful']:req(int(a.argmax())==q['winner']==v['argmax'],'actual native rank')
  e=next(e for e in z['geometry']if e['stage']=='hmce_cleanup'and e['ordinal']==1)
  q=unpack(e['raw']);r=unpack(e['actual']);selected=next(e for e in z['geometry']if e['stage']=='hmce_selected')
  geom=next(e for e in z['geometry']if e['stage']=='hmce_begin')
  rows[z['tag']][z['key']]=dict(raw=e['raw']['sha256'],q=e['actual']['sha256'],selected=selected['selected_query']['sha256'],q_norm=float(np.linalg.norm(r)),angle=float(math.acos(np.clip(q.astype(float)@r.astype(float)/(np.linalg.norm(q.astype(float))*np.linalg.norm(r.astype(float))),-1.,1.))),read_sha=z['ranks'][0]['feature_sha256'],score=z['ranks'][0]['score_f32_sha256'],eventful=z['ranks'][0]['eventful'],ticks=z['actual']['physical_ticks'],exact=z['exact'])
 stock=rows['angle-stock'];out={}
 for tag,group in rows.items():
  if tag=='angle-stock':continue
  comp=[(stock[k],v)for k,v in group.items()]
  out[tag]=dict(n=len(comp),raw_same=sum(a['raw']==b['raw']for a,b in comp),actual_q_diff=sum(a['q']!=b['q']for a,b in comp),selected_diff=sum(a['selected']!=b['selected']for a,b in comp),read_diff=sum(a['read_sha']!=b['read_sha']for a,b in comp),full_score_diff=sum(a['score']!=b['score']for a,b in comp),both_eventful=sum(a['eventful']and b['eventful']for a,b in comp),ticks_equal=sum(a['ticks']==b['ticks']for a,b in comp),exact=sum(b['exact']is True for a,b in comp))
 ca=next(x for x in raw if x['stage']=='calibration');ev=[x for x in raw if x['stage']=='detached_eval']
 return dict(native_train_ticks=0,free_calls=len(ps),physical_ticks=sum(z['actual']['physical_ticks']for z in ps),calibration=ca,detached_eval=ev,actual_compare=out,terminal=t)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.write_text(json.dumps(one(a.path),indent=2,allow_nan=False))
