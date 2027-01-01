"""Sequential four-source native acquisition, known source registry only.
FIT-only protected global full-vocab margins from prior admitted projector.
Never force EOS, use held inputs to choose a candidate, or create source IDs.
"""
import argparse,json,random,dataclasses
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.native_adapter import scoped
from ..y450.run import read,arr,set_projector
from ..y450.protect import errors,basis
from ..y458.chart import fit,transmit
from ..y459.multi_margin import solve
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(27591,27593,27597);MARGIN=.02;GUARD=2e-6;OLD_TOL=2e-6

def clean(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,tuple):return [clean(v) for v in x]
 if isinstance(x,list):return [clean(v) for v in x]
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 return x

def norm(a,b):
 return sum(float(((a[:,i:i+1024].double()-b[:,i:i+1024].double())**2).sum()) for i in range(0,a.shape[1],1024))**.5

def candidate(A,B,X,rows):
 Z=np.stack([arr(r['x']) for r in rows]);y=np.array([r['target'] for r in rows],dtype=np.int64);cap=norm(B,A)
 r=solve(A.numpy(),X,Z,y,eventful=[True]*len(y),earned_eos=[r['earned_eos'] for r in rows],margin=MARGIN,guard=GUARD,cap=cap,scope='fit_only')
 info={f.name:clean(getattr(r,f.name)) for f in dataclasses.fields(r) if f.name not in ('candidate_columns','delta_columns')};info['exact_cap']=cap
 if r.status!='fit_only_candidate':return None,info
 cols=list(r.columns);D=A.clone()
 if cols:D[:,cols]=torch.from_numpy(np.asarray(r.candidate_columns).copy())
 n=norm(D,A);old=errors(X,A,D);mm=[];wins=[]
 for x,t in zip(Z,y):
  scores=torch.as_tensor(x,dtype=torch.float32)@D;other=scores.clone();other[t]=-torch.inf;mm.append(float(scores[t]-other.max()));wins.append(int(scores.argmax()))
 info.update(actual_norm=n,old_fit_logits=old,actual_margins=mm,actual_winners=wins,candidate_sha=data_sha256(D))
 if n>cap+1e-7 or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners'] or min(mm)<MARGIN-1e-6 or wins!=list(y):info['native_materialization']='refused';return None,info
 info['native_materialization']='admitted';return D,info

def sham(A,D,cols,X,seed):
 if not cols:return None,dict(status='zero_update')
 delta=D[:,cols].double()-A[:,cols].double();_,s,v=torch.linalg.svd(delta,full_matrices=False);rank=int((s>s[0]*1e-12).sum());U,_=basis(X);rg=np.random.default_rng(seed);q=torch.from_numpy(rg.normal(size=(A.shape[0],rank)));q-=U@(U.T@q);R,_=torch.linalg.qr(q,mode='reduced');S=A.clone();S[:,cols]=(A[:,cols].double()+(R*s[:rank])@v[:rank]).float();target=norm(D,A);n=norm(S,A);S[:,cols]=(A[:,cols].double()+target/max(n,1e-30)*(S[:,cols].double()-A[:,cols].double())).float();n=norm(S,A);old=errors(X,A,S)
 info=dict(status='matched_sham',norm=n,target=target,rank=rank,old=old)
 if abs(n-target)>1e-6 or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners']:info['status']='refused';return None,info
 return S,info

def panel(seed,arm,assets,outpath):
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);rng=np.random.default_rng(seed+123);names=rng.permutation(sorted(w.states))[:4].tolist();answers=rng.permutation(['copper','marble','velvet','amber'])[:4].tolist();sources=[];fits=[];held=[]
 for i,(name,answer) in enumerate(zip(names,answers)):
  phase='ABCD'[i];src=dict(id=name,phase=phase,answer=answer,fit=(f'Record the measurement of source {name}.',f'Store the measurement of source {name}.'),held=(f'Report the measurement of source {name}.',f'What measurement was recorded for source {name}?'));sources.append(src)
  for j,p in enumerate(src['fit']):fits.append(dict(id=name+f'-fit{j}',phase=phase,train=p,test=p,answer=answer))
  for j,p in enumerate(src['held']):held.append(dict(id=name+f'-held{j}',phase=phase,train=src['fit'][j],test=p,answer=answer))
 core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);lex,chart=fit(core,m,tuple(w.states),(ASSETS['vocab.json'],ASSETS['merges.txt']));C=type(core);poles=C.compute_clause_attractor_poles;result=dict(seed=seed,arm=arm,scope='known source registry, four actual native lessons and FIT-only projector admission; no unseen-source claim',chart_sha=chart.map_sha,sources=sources,fit=fits,held=held,stages=[],transports=[])
 @wraps(poles)
 def pw(self,prompt,*a,**kw):
  p=poles(self,prompt,*a,**kw)
  if self is not core or len(p)!=1:return p
  q,meta=transmit(core,lex,chart,m,prompt,p[0]);result['transports'].append(dict(prompt=prompt,**meta));return [q]
 def save():outpath.write_text(json.dumps(result,allow_nan=False))
 try:
  loop=core.spiking_language_loop;loop.ensure_tokens(list(range(50257)));assert list(loop.token_ids)==list(range(50257));core.configure_online_learning(enabled=False);prior=None
  with scoped(C,'compute_clause_attractor_poles',pw):
   for i,src in enumerate(sources):
    phase=src['phase'];t=int(core.chemistry.tick);pairs=[TokenizedDialogPair('source-owned-zap-fit',core.encode_text(p),core.encode_text(src['answer'])) for p in src['fit']]
    core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i+1,training_modules=('spiking','hippocampus','dendritic'));B=loop.w_projector.detach().clone();stage=dict(phase=phase,training_ticks=int(core.chemistry.tick)-t,poles=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0]),arms={},solves=[]);result['stages'].append(stage)
    observed=fits[:2*(i+1)]
    if i==0 or arm=='stock':
     stage['arms']['committed']=read(core,held);stage['status']='stock';prior=B;save();print(seed,arm,phase,[(r['observed_output'],r['completed_correct']) for r in stage['arms']['committed']['report']['rows']],flush=True);continue
    stage['arms']['stock_update']=read(core,held) # diagnostic, never used for fit
    A=prior;set_projector(core,A);fit_read=read(core,observed,fit=True);stage['fit_prior']=fit_read;oldids={c['id'] for c in observed[:-2]};newids={c['id'] for c in observed[-2:]};oldout=[r for r in fit_read['report']['rows'] if r['case_id'] in oldids]
    if len(oldout)!=2*i or not all(r['completed_correct'] for r in oldout):stage['status']='old_fit_refused';stage['arms']['prior']=read(core,held);save();break
    oldrows=[r for r in fit_read['rows'] if r['id'] in oldids and r['event'] and r['native_eventful']];X=np.stack([arr(r['x']) for r in oldrows]);newrows=[]
    for c in observed[-2:]:
     f=next((r for r in fit_read['rows'] if r['id']==c['id'] and r['position']==0 and r['event'] and r['native_eventful']),None)
     if f is None:break
     newrows.append(dict(id=c['id'],x=f['x'],target=core.encode_text(c['answer'])[0],earned_eos=False))
    if len(newrows)!=2:stage['status']='new_fit_event_refused';stage['arms']['prior']=read(core,held);save();break
    D,info=candidate(A,B,X,newrows);stage['solves'].append(dict(info,rows=newrows));save();print(seed,arm,phase,'solve',info['status'],info.get('actual_norm'),info['exact_cap'],flush=True)
    if D is None:stage['status']='candidate_refused';stage['arms']['prior']=read(core,held);save();break
    set_projector(core,D);fitD=read(core,observed,fit=True);stage['fit_candidate']=fitD
    if not all(r['completed_correct'] for r in fitD['report']['rows']):
     # Only actual intended new token and genuine next event allow EOS rows.
     eos=[]
     for old in newrows:
      z=[r for r in fitD['rows'] if r['id']==old['id']];r0=next((r for r in z if r['position']==0 and r['event'] and r['native_eventful']),None);r1=next((r for r in z if r['position']==1 and r['event'] and r['native_eventful']),None)
      if r0 is None or r0['selected']!=old['target'] or r0['x']['sha']!=old['x']['sha'] or r1 is None:break
      eos.append(dict(id=old['id'],x=r1['x'],target=core.eos_token_id,earned_eos=True))
     if len(eos)==2:
      D2,i2=candidate(A,B,X,newrows+eos);stage['solves'].append(dict(i2,rows=newrows+eos))
      if D2 is not None:D=D2;info=i2;set_projector(core,D);fitD=read(core,observed,fit=True);stage['fit_joint']=fitD
    if not all(r['completed_correct'] for r in fitD['report']['rows']):stage['status']='fit_not_complete';set_projector(core,A);stage['arms']['prior']=read(core,held);save();break
    S,si=sham(A,D,info['columns'],X,seed+i*173);stage['sham']=si;stage['seal']=dict(fit_only=True,candidate_sha=data_sha256(D),sham_sha=None if S is None else data_sha256(S));save()
    if S is not None:set_projector(core,S);stage['arms']['matched_sham']=read(core,held)
    set_projector(core,D);stage['arms']['committed']=read(core,held);prior=D;stage['status']='FIT_admitted';save();print(seed,arm,phase,[(r['observed_output'],r['completed_correct']) for r in stage['arms']['committed']['report']['rows']],flush=True)
  result['status']='complete' if len(result['stages'])==4 and result['stages'][-1]['status'] in ('FIT_admitted','stock') else 'blocked_prior';save()
 except BaseException as ex:result.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();assert a.seed in SEEDS
 for arm in ('stock','protected'):panel(a.seed,arm,a.assets,a.directory/f'{a.seed}-{arm}.json')
if __name__=='__main__':main()
