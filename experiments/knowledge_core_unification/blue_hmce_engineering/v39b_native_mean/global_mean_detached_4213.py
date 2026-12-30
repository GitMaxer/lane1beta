#!/usr/bin/env python3
"""Posthoc fixed-policy re-score on actual disposable V39b W and first reads; no owner or training."""
import argparse,ast,base64,gzip,hashlib,json,sys,struct,collections
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import run_v39b as v
RAW='d6a54b40d003a88266970987b7dd0cb42507959146bd9aa47b8aea3d1c926fc1'
CHECKS={'A-acquired':'fdca674978cac807bd596236b4d29a7b2a837a4eff1b471e59f456bcfad97e48','B96-owner':'d30a7c598408f4927ed7113c1a97b6f6c694dac6562a73addd9babec93920362'}
def sha(x):return hashlib.sha256(x).hexdigest()
def require(v,m):
 if not v:raise RuntimeError(m)
def read_hash(b):
 raw=str(('torch.float32',(516,))).encode('ascii')+b'\0'+hashlib.sha256(b).digest();return sha(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(raw))+raw)
def raw_tensor(x,n):
 b=base64.b64decode(x['b64'],validate=True);a=np.frombuffer(b,dtype='<f4').copy();require(a.shape==(n,) and sha(b)==x.get('sha256',x.get('raw_sha')) and np.isfinite(a).all(),'actual tensor hash');return a,b
def W(path,name):
 require(hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==CHECKS[name],'exact own generated checkpoint required')
 # Only exact locally generated test snapshots are accepted; never load outside files.
 z=torch.load(path,map_location='cpu',weights_only=False);require(z['schema']=='blue-v39b-disposable-owner-v1' and z['seed']==4213,'disposable seed')
 w=z['snapshot'][0]['spiking_language_loop']['w_projector'];require(tuple(w.shape)==(516,50257) and w.dtype==torch.float32 and v.h.h(w)==z['snapshot'][1].W,'exact numeric endpoint');return w.clone(),z['snapshot'][1].W

def first(z):
 r=z['ranks'][0];require(r['eventful']and r['target'] is None,'eventful actual free first read');s=base64.b64decode(r['score_f32_b64'],validate=True);require(sha(s)==r['score_f32_sha256'],'exact full actual score');score=np.frombuffer(s,dtype='<f4').copy();require(score.shape==(50257,) and score.argmax()==r['winner'],'actual argmax');q=next(w for w in z['source_receipts'] if w['stage']=='v17_source_selected');qv,qb=raw_tensor(q['postcleanup'],64);hits=[]
 for e in z['events']:
  if e['stage']=='decoder_component'and e['pos']==0:
   x,xb=raw_tensor(e['read'],516)
   if read_hash(xb)==r['feature_sha256']:hits.append(x)
 require(hits,'exact native read join');return {'read':hits[-1],'scores':score,'target':z['expected'][0],'exact':z['exact'],'source':z['source_id'],'form':int(z['source_id'].rsplit('-',1)[1]),'dyad':tuple(sorted(ast.literal_eval(q['source_key'])[0])),'address':(q['selected_row'],sha(qb))}
def run(a):
 torch.set_num_threads(1);require(hashlib.file_digest(a.raw.open('rb'),'sha256').hexdigest()==RAW,'exact complete raw')
 WA,ha=W(a.checkpoints/'A-acquired.pt','A-acquired');WB,hb=W(a.checkpoints/'B96-owner.pt','B96-owner');A={};B={};M={};P={};new=set();terminal=False
 with gzip.open(a.raw,'rb')as f:
  for l in f:
   z=json.loads(l)
   if z['stage']=='terminal':terminal=z['status']=='ACTUAL_V39B_READ_ONLY_COMPLETE' and z['original_restore']
   if z['stage'] not in ('v17_actual_free','v39b_actual_free'):continue
   tag=z['tag'];k=z['source_instance_sha']
   if tag=='A-pristine':P[k]=z['exact'];continue
   if tag=='B-after' and z['exact']:new.add(z['expected'][0]);continue
   if tag=='A192':A[k]=first(z)
   if tag=='A-after-B':B[k]=first(z)
   if tag=='ledger_mean' and z['category'].startswith('A_'):M[k]=first(z)
 require(terminal and set(A)==set(B)==set(M)==set(P) and len(A)==24,'complete A, native terminal');require(all(A[k]['address']==B[k]['address']==M[k]['address']for k in A),'exact prior address')
 models={};details={};ds=sorted({x['dyad'] for x in A.values()});require(len(ds)==2,'two fixed dyads')
 for held in ds:
  fit=[k for k,z in A.items()if z['dyad']!=held and z['form']==0];cal=[k for k,z in A.items()if z['dyad']!=held and z['form']==1];require(len(fit)==len(cal)==4,'frozen partition');D=np.stack([A[k]['read']for k in fit]).astype('float64')-np.stack([B[k]['read']for k in fit]);cap=float(np.median(np.linalg.norm(D,axis=1)));mean=D.mean(0);mean*=min(1,cap/max(np.linalg.norm(mean),1e-12));C=np.stack([A[k]['read']for k in cal]).astype('float64')-np.stack([B[k]['read']for k in cal]);base=np.linalg.norm(C,axis=1);alpha=0.
  for strength in (.25,.5,.75,1.):
   if np.all(np.linalg.norm(C-strength*mean,axis=1)<base-1e-12):alpha=strength
  models[held]=(mean*alpha).astype('<f4');details[str(held)]=dict(alpha=alpha,fit=[A[k]['source']for k in fit],cal=[A[k]['source']for k in cal],cap=cap,fit_held_overlap=len({A[k]['address']for k in fit}&{z['address']for z in A.values()if z['dyad']==held}),cal_held_overlap=len({A[k]['address']for k in cal}&{z['address']for z in A.values()if z['dyad']==held}))
 def score(x,w):return (torch.from_numpy(x)@w).numpy()
 def metric(s,t):
  win=int(s.argmax());other=s.copy();other[t]=-np.inf;return {'winner':win,'category':'correct'if win==t else 'EOS'if win==50256 else 'B-intrusion'if win in new else 'other','target_margin':float(s[t]-other.max()),'target_minus_eos':float(s[t]-s[50256])}
 rows=[]
 for k in A:
  a0,b,m=A[k],B[k],M[k];AA=score(a0['read'],WA);BB=score(b['read'],WB);MM=score(b['read']+models[a0['dyad']],WB)
  require(np.array_equal(AA,a0['scores']) and np.array_equal(BB,b['scores']) and np.array_equal(MM,m['scores']),'exact stock and actual native mean score endpoints; no new native rollout')
  rs={'stock':metric(BB,a0['target']),'cross_native_mean':metric(MM,a0['target'])}
  for held in ds:rs['fixed_'+str(held)]=metric(score(b['read']+models[held],WB),a0['target'])
  rows.append(dict(source=a0['source'],dyad=a0['dyad'],address=a0['address'],genuine_prior=bool(a0['exact'] and not P[k]),target=a0['target'],metrics=rs))
 def summary(rows,key):
  c=collections.Counter(z['metrics'][key]['category']for z in rows);return {'n':len(rows),'counts':dict(c),'median_target_margin':float(np.median([z['metrics'][key]['target_margin']for z in rows])) if rows else None}
 prior=[z for z in rows if z['genuine_prior']];out={'scope':'detached exact endpoint re-score; no live owner, no held selection; fixed policies named by held dyad, same dyad as FIT/CAL for other cases; no EOS continuation claim','W_A_sha':ha,'W_B_sha':hb,'native_endpoint_exact_counts':{'AA':24,'BB':24,'cross_mean':24},'new_B_token_ids':sorted(new),'model_details':details,'prior':len(prior),'stock':summary(prior,'stock'),'cross_native_mean':summary(prior,'cross_native_mean'),'fixed':{},'rows':rows}
 for held in ds:
  key='fixed_'+str(held);out['fixed'][key]={'all_prior':summary(prior,key),'independent_held_prior':summary([z for z in prior if z['dyad']==held],key),'fit_cal_dyad_prior':summary([z for z in prior if z['dyad']!=held],key)}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--checkpoints',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in d.items()if k!='rows'},indent=2))
