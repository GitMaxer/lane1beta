"""Actual native acquisition snapshots and absolute full-vocabulary margin receipts."""
import argparse,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from actual import probe
from ziwago.organism.trainer_handoff import runtime_source_sha256
G,Q,P,EOS=11376,5897,3108,50256
TRACK=(G,Q,P,EOS);WAVES=(1,2,4,8,12)
HIST=((),('outside weather',),('unrelated note','ambient silence','quiet background'))
def score(ids,logits,target):
 assert len(ids)==len(logits)==50257 and all(t in ids for t in TRACK)
 cols=[ids.index(t) for t in TRACK];top=torch.topk(logits,2);args=[int(ids[j]) for j in top.indices.tolist()]
 r=dict(track=list(TRACK),scores=[float(logits[j]) for j in cols],argmax=int(ids[int(logits.argmax())]),logit_sha=sha(logits),top2=[(int(ids[j]),float(v)) for j,v in zip(top.indices,top.values)])
 if target is not None:
  j=ids.index(target); rival=int(top.indices[0]) if int(top.indices[0])!=j else int(top.indices[1])
  r.update(target=int(target),target_score=float(logits[j]),rival=int(ids[rival]),rival_score=float(logits[rival]),margin=float(logits[j]-logits[rival]),rank=1+int((logits>logits[j]).sum()))
 return r
def numeric_probe():
 return edit(probe,[("features_sha=sha(l.last_features),state=state(c),evidence=evidence[-1],fresh=bool(l.last_spike_nonzero),vocab_size=len(ids)","features_sha=sha(l.last_features),state=state(c),evidence=evidence[-1],fresh=bool(l.last_spike_nonzero),vocab_size=len(ids),absolute=_score(ids,lg,target),read=vals(l.decoder_input(l.last_features))")],"absolute-native-probe",dict(_score=score))
def rng():
 n=np.random.get_state();return (hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),hashlib.sha256(n[1].tobytes()+repr((n[0],*n[2:])).encode()).hexdigest(),sha(torch.random.get_rng_state()))
def frozen(o,c,source,targets,hist,teacher,p):
 before=state(c);rr=rng()
 q=p(o,c,source,targets,hist,teacher,max_tokens=5)
 assert state(c)==before and rng()==rr,"observer changed native state or RNG"
 result=dict(source=source,targets=targets,history=list(hist),teacher=teacher,decisions=q['decisions'],complete=q['complete'],ticks=q['ticks'],rows=[])
 for z in q['rows']:
  r=dict(pos=z['pos'],prefix=z['prefix'],fresh=z['fresh'],input_sha=z['input'],read=z['read'],read_sha=sha(torch.tensor(z['read'],dtype=torch.float32)),correct_prefix=z['prefix']==targets[:z['pos']],**z['absolute'])
  assert r['logit_sha']==z['logit_sha'] and r['argmax']==z['argmax'] and r.get('rank')==z['rank']
  result['rows'].append(r)
 return result
def feasible(a,b,others):
 # Two exact constraints for relative W-column direction only. Chosen training references empty-history teacher reads, no holdout.
 if not a['fresh'] or not b['fresh']:return dict(status='eventless')
 X=torch.stack([torch.tensor(a['read'],dtype=torch.float64),-torch.tensor(b['read'],dtype=torch.float64)])
 assert a['pos']==b['pos']==0
 m=torch.tensor([a['scores'][0]-a['scores'][1],b['scores'][1]-b['scores'][0]],dtype=torch.float64)
 target=.1-m;gram=X@X.T;cs=[]
 if bool((m>=.1).all()):cs.append((torch.zeros(X.shape[1],dtype=X.dtype),[]))
 for ix in ((0,),(1,),(0,1)):
  r=X[list(ix)];z=target[list(ix)];coef=torch.linalg.pinv(r@r.T,rtol=1e-12)@z;u=r.T@coef
  if bool(((X@u)>=target-1e-8).all()) and float((r@u-z).abs().max())<1e-8 and bool((coef>=-1e-8).all()):cs.append((u,list(ix)))
 if not cs:return dict(status='infeasible_or_degenerate',gram=gram.tolist(),old=m.tolist())
 u,ix=min(cs,key=lambda z:float(z[0].norm()))
 result=dict(status='feasible_pairwise_only',gram=gram.tolist(),old=m.tolist(),new=(m+X@u).tolist(),delta_norm=float(u.norm()),active=ix,read_cos=float(torch.nn.functional.cosine_similarity(X[0],-X[1],dim=0)),other=[])
 for z in others:
  x=torch.tensor(z['read'],dtype=torch.float64);m0=z['scores'][0]-z['scores'][1];y=float(x@u);t=z['target'];assert t in (G,Q)
  result['other'].append(dict(target=t,fresh=z['fresh'],old=m0 if t==G else -m0,new=m0+y if t==G else -(m0+y)))
 return result
def execute(a):
 original=fc.run;trace=[];snap=[];p=numeric_probe()
 def observe_learn(l,co,target,fn,args,kw,st):
  ids=list(l.token_ids);w=l.w_projector;read=l.decoder_input(l.last_features).detach().clone();assert len(ids)==50257
  fresh=bool(l.last_spike_nonzero);pre=score(ids,read.to(w)@w,int(target));begin=clock(capture['c'])
  r=fn(co,target,*args,**kw);post=score(ids,read.to(l.w_projector)@l.w_projector,int(target))
  if r.get('loss_status')=='scored':assert fresh and r['predicted_before_update']==pre['argmax']
  else:assert pre['logit_sha']==post['logit_sha']
  trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=int(target),tick=begin,fresh=fresh,status=r.get('loss_status'),actual_w_norm=r.get('readout_applied_delta_norm',0),pre=pre,post=post,input_sha=sha(co.presented_input),read_sha=sha(read)))
  return r
 def observe_wave(o,c,cases,prompts,wave):
  if wave not in WAVES:return
  qs=[]
  for i in (0,1):
   for j,hist in enumerate(HIST):
    t=cases[i]['alternative']+[EOS]
    for teacher in (False,True):
     q=frozen(o,c,prompts[i],t,hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)
  trows=[q['rows'][0] for q in qs if q['teacher'] and q['history_index']==0]
  other=[q['rows'][0] for q in qs if q['teacher'] and q['history_index']!=0]
  snap.append(dict(wave=wave,clock=clock(c),W_sha=sha(c.spiking_language_loop.w_projector),owner_state=state(c)['owners_sha'],queries=qs,feasibility=feasible(*trows,other)))
  print('wave snapshot',a.seed,wave,[(q['i'],q['history_index'],q['complete'],q['rows'][0]['fresh'],q['rows'][0].get('margin')) for q in qs if not q['teacher']],flush=True)
 capture={};orig_setup=fc.setup
 def setup_hook(a,seed):
  o,c=orig_setup(a,seed);capture['c']=c;return o,c
 fc.setup=setup_hook
 fc.run=edit(original,[("n=len(updates);r=orig_learn(co,target_token,*args,**kw)","n=len(updates);r=observe_learn(l,co,target_token,orig_learn,args,kw,state)"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","observe_wave(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"absolute-acquisition-observer",dict(observe_learn=observe_learn,observe_wave=observe_wave))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=original;fc.setup=orig_setup
 refpath=a.raw/f'fresh_{a.seed}_stock.json';ref=json.loads(refpath.read_text())['result']['base'];assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==ref,"prior stock base no longer exact"
 assert [s['wave'] for s in snap]==list(WAVES) and len(trace)==sum(len(x['credit']) for x in base['training'])
 scored=[r for r in trace if r['status']=='scored'];assert len(scored)==base['sll']==len(base['updates'])
 for z,r in zip(base['updates'],scored):assert (z['wave'],z['i'],z['position'],z['target'],z['tick'])==(r['wave'],r['i'],r['pos'],r['target'],r['tick'])
 final=snap[-1];assert final['W_sha']==base['projector']
 for q in final['queries']:
  old=(base['teacher'] if q['teacher'] else base['free'])[q['i']*3+q['history_index']]
  assert q['decisions']==old['decisions'] and q['complete']==old['complete'] and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in old['rows']]
 # Retain hashes and scalar receipts only. Full local actual reads used in feasibility.
 for s in snap:
  for q in s['queries']:
   for r in q['rows']:r.pop('read')
 return dict(seed=a.seed,source=PIN,source_digest=runtime_source_sha256(),stock_archive_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest(),base_sha=base['projector'],scored=base['sll'],trace=trace,snapshots=snap,base_physical_ticks=base['physical_ticks'],extra_probe_ticks=sum(q['ticks'] for s in snap for q in s['queries']),physical_ticks=base['physical_ticks']+sum(q['ticks'] for s in snap for q in s['queries']),rollback_verified=True,final_original_replay=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=execute(a);f=a.out/f'{a.seed}_trace.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
