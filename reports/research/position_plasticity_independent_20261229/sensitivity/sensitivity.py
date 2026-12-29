"""One real joint-wave position-allocation perturbation after exact native prefix replay."""
import argparse,hashlib,json
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from adaptive_credit import Contract,factor,mixed,nominal
from absolute_onset import numeric_probe,frozen,rng,score,HIST,G,Q,P,EOS
from ziwago.organism.trainer_handoff import runtime_source_sha256
def run(a):
 old=fc.run;oldsetup=fc.setup;capture={};trace=[];events=[];snaps=[];p=numeric_probe()
 prior=json.loads((a.prior/f'{a.seed}_fast.json').read_text());assert prior['mode']=='fast'
 stop=a.boundary+1;share=a.share
 def setup_hook(a,seed):
  o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c
 def at_wave(cases,wave):
  keys={str(t) for t in mixed(cases)};assert keys=={str(G)}
  shares=prior['schedule'][wave-1]['shares'] if wave<=a.boundary else {str(G):share}
  assert set(shares)==keys and all(abs(v-1)<1e-10 for v in nominal(cases,shares).values())
  return shares
 def learn_wrap(l,co,target,fn,args,kw,st,cases):
  ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases);r=fn(co,target,*args,**kw);z=ctr.end(r);z.update(status=r.get('loss_status'),actual_w_norm=r.get('readout_applied_delta_norm',0));events.append(z);return r
 def before_write(w,features,error,st):capture['contract'].write(w,features,error,st)
 def credit_factor(cases,y,pos,wave):return factor(cases,y,pos,at_wave(cases,wave))
 def dose(st,r,g,f,features,x):
  trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],factor=f,gain=g,actual_update_norm=float(r[1]),read_sha=sha(features),direction_sha=sha(x)))
 def measure(o,c,cases,prompts,wave):
  if wave not in (a.boundary,stop):return
  qs=[]
  for i in range(len(cases)):
   for j,hist in enumerate(HIST):
    t=cases[i]['alternative']+[EOS]
    for teacher in (False,True):
     q=frozen(o,c,prompts[i],t,hist,teacher,p);q.update(i=i,history_index=j);qs.append(q)
  ss=dict(wave=wave,state=state(c),rng=rng(),queries=qs)
  snaps.append(ss);l=c.spiking_language_loop
  if wave==a.boundary:
   old_s=next(z for z in prior['snapshots'] if z['wave']==wave)
   assert ss['state']['W']==old_s['W_sha'] and ss['state']['owners_sha']==old_s['owner_state']
   for q,z in zip(qs,old_s['queries']):
    assert (q['i'],q['history_index'],q['teacher'],q['decisions'],q['complete'])==(z['i'],z['history_index'],z['teacher'],z['decisions'],z['complete'])
    assert [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in z['rows']]
   actual=trace[:];expected=[r for r in prior['trace'] if r['wave']<=a.boundary];assert actual==expected,"prefix actual native receipt mismatch"
   capture['W0']=l.w_projector.detach().clone();capture['ids']=list(l.token_ids);assert sha(capture['W0'])==ss['state']['W']
  else:
   capture['W1']=l.w_projector.detach().clone();assert list(l.token_ids)==capture['ids'] and sha(capture['W1'])==ss['state']['W']
  print('sensitivity snapshot',a.seed,a.boundary,share,wave,'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)
 fc.setup=setup_hook
 fc.run=edit(old,[("n=len(updates);r=orig_learn(co,target_token,*args,**kw)","n=len(updates);r=local_learn(l,co,target_token,orig_learn,args,kw,state,cases)"),("factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor","local_before_write(weights,features,error,state);factor=local_factor(cases,y,state['pos'],state['wave']);g=float(gain)*factor"),("r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)","r=orig_update(weights,x,error,g if factor!=1. else gain,**kw);local_dose(state,r,g,factor,features,x)"),("for wave in range(1,13):","for wave in range(1,local_stop+1):"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","local_measure(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"paired-native-budget-sensitivity",dict(local_learn=learn_wrap,local_before_write=before_write,local_factor=credit_factor,local_dose=dose,local_measure=measure,local_stop=stop))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=old;fc.setup=oldsetup
 assert capture['initial']==prior['initial'] and list(capture['rng'])==prior['rng']
 ref=json.loads((a.raw/f'fresh_{a.seed}_stock.json').read_text())['result']['base'];assert base['cases']==ref['cases'] and base['owners']==ref['owners'] and len(base['training'])==2*stop
 assert len(trace)==base['sll']==len(base['updates'])==sum(z['used'] for z in events) and len(events)==7*stop and capture['contract'].event is None
 for r,z in zip(trace,base['updates']):assert (r['wave'],r['i'],r['pos'],r['target'],r['factor'],r['gain'])==(z['wave'],z['i'],z['position'],z['target'],z['factor'],z['gain'])
 assert len(snaps)==2 and snaps[-1]['state']['W']==base['projector']
 for q in snaps[-1]['queries']:
  old=(base['teacher'] if q['teacher'] else base['free'])[q['i']*3+q['history_index']]
  assert q['decisions']==old['decisions'] and q['complete']==old['complete'] and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in old['rows']]
 W0,W1=capture['W0'],capture['W1'];ids=capture['ids'];cross=[]
 for i,pos in ((0,0),(1,1)):
  for j in range(3):
   qs=[next(q for q in ss['queries'] if q['teacher'] and q['i']==i and q['history_index']==j) for ss in snaps]
   x,y=[next(r for r in q['rows'] if r['pos']==pos) for q in qs];assert x['target']==y['target']==G and x['correct_prefix'] and y['correct_prefix']
   row=dict(i=i,pos=pos,history_index=j,fresh=[x['fresh'],y['fresh']])
   if x['fresh'] and y['fresh']:
    xs=[torch.tensor(z['read'],dtype=W0.dtype) for z in (x,y)];cs=[]
    for ri,u in enumerate(xs):
     for wi,w in enumerate((W0,W1)):
      z=score(ids,u@w,G)
      if ri==wi:assert z['logit_sha']==(x,y)[ri]['logit_sha']
      cs.append(dict(read_stage=ri,W_stage=wi,**z))
    row.update(cross=cs,read_cos=float(torch.nn.functional.cosine_similarity(*xs,dim=0)),read_norms=[float(v.norm()) for v in xs])
   cross.append(row)
 for ss in snaps:
  for q in ss['queries']:
   for r in q['rows']:r.pop('read')
 return dict(seed=a.seed,boundary=a.boundary,share=share,source=PIN,source_digest=runtime_source_sha256(),prefix_reference_sha256=hashlib.sha256((a.prior/f'{a.seed}_fast.json').read_bytes()).hexdigest(),initial=capture['initial'],rng=capture['rng'],trace=trace,events=events,snapshots=snaps,cross=cross,scored=base['sll'],base_physical_ticks=base['physical_ticks'],extra_probe_ticks=sum(q['ticks'] for ss in snaps for q in ss['queries']),physical_ticks=base['physical_ticks']+sum(q['ticks'] for ss in snaps for q in ss['queries']),rollback_verified=True,prefix_exact=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--boundary',type=int,choices=(2,8),required=True);p.add_argument('--share',type=float,choices=(.65,.70,.75),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.prior=a.prior.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.boundary}_{round(a.share*100)}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.boundary,a.share,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
