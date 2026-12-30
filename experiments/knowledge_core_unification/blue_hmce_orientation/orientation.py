"""Actual captured native q orientation geometry + exact isolated CA3 writer arithmetic."""
import argparse,base64,hashlib,json,gzip,math,collections
from pathlib import Path
import numpy as np
import torch
import native_adapter as na,source_panel as sp
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
GRID=(0.,.0625,.125,.25,.35,.5,.75);TH=.985;SEED=3407
PIN_BANK='dfece18a5a04bd6b06e59fd911cd47dc79738433aea055f163f608529f1f2294'
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def unpack(t):
 b=base64.b64decode(t['b64'],validate=True);a=np.frombuffer(b,dtype=t['dtype']);req(a.shape==(64,)and np.isfinite(a).all()and sha(b)==t['sha256'],'exact observed q bytes');return a.copy()
def read(p):
 with (gzip.open(p,'rt')if p.suffix=='.gz'else p.open())as f:
  for l in f:yield json.loads(l)
def key(s,with_context=True):
 f=sp.parse(s.raw);req(f is not None,'source literal witness')
 p=tuple(x.identity.resolve(s.raw).decode()for x in f.participants);q=f.query_marker.resolve(s.raw).decode()
 # Grammar marker semantics supplied as literal map, not learned answer.
 role='sender'if q in ('Who sent','sender')else'recipient'if q in ('Who received','recipient')else None
 req(role is not None,'known source marker');facet='badge'if b'badge color'in f.question.resolve(s.raw)else'identity'
 return p,role,facet,f.situation.resolve(s.raw).decode()if with_context else None
def pairs(ss):
 orientation=[];query=[]
 for i,s in enumerate(ss):
  a,r,f,c=key(s)
  for t in ss[i+1:]:
   b,u,g,d=key(t)
   if f!=g or c!=d:continue
   if a==b[::-1]and r==u:orientation.append((s.source_id,t.source_id))
   if a==b and r!=u:query.append((s.source_id,t.source_id))
 return orientation,query
def cos(x,y):return float(x.astype(float)@y.astype(float)/(np.linalg.norm(x.astype(float))*np.linalg.norm(y.astype(float))))
def metric(q,ss):
 o,r=pairs(ss);ov=[cos(q[a],q[b])for a,b in o];rv=[cos(q[a],q[b])for a,b in r]
 return dict(orientation_pairs=len(o),orientation_separated=sum(x<TH for x in ov),orientation_cos=ov,orientation_ids=o,query_pairs=len(r),query_separated=sum(x<TH for x in rv),query_cos=rv)
def transform(q,d,theta,mode):
 if theta==0:return q.copy()
 old=na.ANGLE;na.ANGLE=theta
 try:return na.transport(q,d,mode)[0]
 finally:na.ANGLE=old
class Bank:
 def __init__(self):
  self.w_ca3_attractors=torch.empty((0,64),dtype=torch.float32);self.w_ca3_sdr=torch.empty((0,2048),dtype=torch.float32);self.w_ca3_salience=torch.empty(0,dtype=torch.float32);self.sdr_column_usage=torch.ones(2048,dtype=torch.float32)
 def _compute_cortical_sdr2048(self,ids,normalize=True):return ReadoutMath.compute_cortical_sdr2048(ids,normalize)
 def subset(self,indices):
  b=Bank()
  for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):setattr(b,k,getattr(self,k)[indices].clone())
  b.sdr_column_usage=self.sdr_column_usage.clone();return b
 def digest(self):return sha(b''.join(getattr(self,k).numpy().tobytes()for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')))
def writer_experiment(q,ss,held,stim,mode):
 b=Bank();labels=[];events=[];id_to_key={s.source_id:key(s)for s in ss}
 if mode=='source_sham':id_to_key={s.source_id:('opaque_control',sha(('sham/'+s.source_id).encode()))for s in ss}
 for epoch in (0,1):
  for s in ss:
   k=id_to_key[s.source_id];v=torch.from_numpy(q[s.source_id].copy());v=v/v.norm()
   before=len(labels)
   if mode=='stock':
    row=ReadoutBanks._imprint_ca3_pole(b,v,stim[s.source_id],[],1.)
   else:
    # Eligible subset only and actual native arithmetic. Global row IDs preserved.
    idx=[i for i,l in enumerate(labels)if l==k];sub=b.subset(idx)
    local=ReadoutBanks._imprint_ca3_pole(sub,v,stim[s.source_id],[],1.)
    if local<len(idx):
     row=idx[local]
     for f in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):getattr(b,f)[row].copy_(getattr(sub,f)[local])
    else:
     req(local==len(idx),'actual native append subset')
     row=len(labels)
     for f in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):setattr(b,f,torch.cat([getattr(b,f),getattr(sub,f)[local:local+1]],dim=0))
    b.sdr_column_usage=sub.sdr_column_usage.clone()
   conflict=row<before and labels[row]!=k
   if row==before:labels.append(k)
   events.append(dict(epoch=epoch,source=s.source_id,row=int(row),new=row==before,cross_signature_merge=conflict,bank_sha=b.digest()))
 # Existing native retrieval arithmetic inside actual bank tensor fixture.
 ev=[]
 for s in ss+held:
  k=id_to_key.get(s.source_id,('unseen_sham',s.source_id)) if mode=='source_sham'else key(s);v=torch.from_numpy(q[s.source_id].copy());sdr=b._compute_cortical_sdr2048(stim[s.source_id])
  idx=list(range(len(labels))) if mode=='stock'else [i for i,l in enumerate(labels)if l==k]
  if not idx:ev.append(dict(source=s.source_id,eligible=0,selected=None,exact_scope=False,authority=False));continue
  sub=b.subset(idx)
  result,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,v,sdr)
  sel=sub.last_top_pole_idx;row=idx[sel]if sel>=0 else None
  ev.append(dict(source=s.source_id,eligible=len(idx),selected=row,exact_scope=row is not None and labels[row]==k,authority=False,no_match=sub.last_ca3_no_match))
 return dict(rows=len(labels),cross_signature_merges=sum(x['cross_signature_merge']for x in events),events=events,read=ev,final_bank_sha=b.digest(),sdr_tokens=float(b.sdr_column_usage.sum()),source_only_no_target=True)
def main():
 import inspect
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 req(sha(Path(inspect.getsourcefile(ReadoutBanks)).read_bytes())==PIN_BANK,'exact native bank arithmetic')
 rows=list(read(a.raw));start=rows[0];req(rows[-1]['stage']=='terminal'and rows[-1]['status']=='COMPLETE','completed actual q source')
 ss={z['key']:sp.Source(z['key'],0,z['raw'].encode(),z['split'],z['phase'],z['template'])for z in start['sources']}
 q={};stim={};native={}
 for z in rows:
  if z['stage']!='panel':continue
  k=z['key'];e=next(x for x in z['geometry']if x['stage']=='hmce_cleanup'and x['ordinal']==1)
  if z['tag']=='angle-stock':q[k]=unpack(e['raw']);stim[k]=next(x['prompt_ids']for x in z['geometry']if x['stage']=='hmce_begin')
  else:native[(z['tag'],k)]=unpack(e['actual'])
 req(len(q)==48,'actual complete source query inventory')
 cal=[s for s in ss.values()if s.split=='cal'];heldA=[s for s in ss.values()if s.phase=='A'and s.split=='heldout'];B=[s for s in ss.values()if s.phase=='B']
 atlas,_=na.make_atlas('A',seed=SEED);dirs={k:na.direction(atlas,s,'adaptive')[0]for k,s in ss.items()}
 def qgrid(theta,mode):return {k:transform(v,dirs[k],theta,mode)for k,v in q.items()}
 cm={str(t):metric(qgrid(t,'adaptive'),cal)for t in GRID};sm={str(t):metric(qgrid(t,'sham'),cal)for t in GRID};best=next((t for t in GRID if cm[str(t)]['orientation_separated']==cm[str(t)]['orientation_pairs']and cm[str(t)]['query_separated']>=cm['0.0']['query_separated']),None)
 result=dict(calibration=cm,sham_cal=sm,selected=best,held={},actual_fixed_parity={},writer={})
 for name,s in [('heldA',heldA),('B',B)]:
  result['held'][name]=dict(stock=metric(q,s),fixed=metric(qgrid(.35,'adaptive'),s),fixed_sham=metric(qgrid(.35,'sham'),s),selected=metric(qgrid(best or 0.,'adaptive'),s),selected_sham=metric(qgrid(best or 0.,'sham'),s))
 for mode in ('adaptive','sham'):
  x=qgrid(.35,mode);z=[np.array_equal(v,x[k])for (tag,k),v in native.items()if tag==f'angle-0.35-{mode}'];result['actual_fixed_parity'][mode]=dict(n=len(z),exact=sum(z))
 for name,xx,mode in [('stock',q,'stock'),('typed',qgrid(best if best is not None else .35,'adaptive'),'stock'),('sham',qgrid(best if best is not None else .35,'sham'),'stock'),('keyed_raw',q,'keyed'),('keyed_typed',qgrid(best if best is not None else .35,'adaptive'),'keyed'),('source_sham_raw',q,'source_sham')]:
  result['writer'][name]=writer_experiment(xx,cal,heldA+[s for s in B if s.split=='heldout'],stim,mode)
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
