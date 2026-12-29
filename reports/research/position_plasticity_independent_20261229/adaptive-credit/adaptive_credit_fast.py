"""Front-loaded integral adaptive position-credit control (exposed second candidate)."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from absolute_onset import numeric_probe,frozen,rng,HIST,EOS
from ziwago.organism.trainer_handoff import runtime_source_sha256
def mixed(cases):
 on=collections.Counter(q['alternative'][0] for q in cases)
 cont=collections.Counter(t for q in cases for t in q['alternative'][1:])
 return {t:(on[t],cont[t]) for t in on if cont[t]}
def propose(a,on,cont):
 assert type(a) in (float,int) and math.isfinite(a) and .25<=a<=.75
 if on is None or cont is None:return float(a),dict(reason='eventless',deficit=None,desired=float(a))
 assert math.isfinite(on) and math.isfinite(cont)
 x=max(0.,.1-on);y=max(0.,.1-cont);desired=a+.125*(x-y)/(x+y+.05);nexta=max(.25,min(.75,desired))
 assert .25<=nexta<=.75
 return nexta,dict(reason='margin',deficit=[x,y],desired=desired)
def factor(cases,t,pos,shares):
 if t==EOS:return 1.
 assert type(t) is int and type(pos) is int and pos>=0
 freq=collections.Counter(v for q in cases for v in q['alternative']);assert t in freq
 m=mixed(cases)
 if t in m:
  a=shares[str(t)];assert .25<=a<=.75 and math.isfinite(a)
  return a/m[t][0] if pos==0 else (1-a)/m[t][1]
 return 1./freq[t]
def nominal(cases,shares):
 res=collections.defaultdict(float)
 for q in cases:
  for i,t in enumerate(q['alternative']):res[str(t)]+=factor(cases,t,i,shares)
 assert all(abs(v-1)<1e-10 for v in res.values())
 return dict(res)
class Contract:
    """Process-local observer scope: actual loop identity, one scored writer, no inferred DHT owner."""
    def __init__(self,l,c):self.l=l;self.c=c;self.event=None;self.seen=set();self.last_tick=-1
    def begin(self,l,co,target,st,cases):
        assert self.event is None and l is self.l
        w,i,p=st['wave'],st['i'],st['pos'];assert type(w) is int and 1<=w<=12 and type(i) is int and 0<=i<len(cases) and type(p) is int
        path=cases[i]['alternative']+[EOS];assert 0<=p<len(path) and type(target) is int and target==path[p] and target in l.token_to_col
        onset=co.language_onset;assert type(onset) is bool and onset==(p==0)
        tick=clock(self.c);key=(w,i,p);assert key not in self.seen and tick>self.last_tick
        self.seen.add(key);self.last_tick=tick;self.event=dict(key=key,target=target,onset=onset,tick=tick,fresh=bool(l.last_spike_nonzero),used=False,read_sha=sha(st['current']))
    def write(self,weights,features,error,st):
        assert self.event is not None and not self.event['used'] and self.event['fresh'] and weights is self.l.w_projector
        z=self.event;assert (st['wave'],st['i'],st['pos'])==z['key'] and st['target']==z['target'] and sha(features)==z['read_sha']
        assert weights.ndim==2 and weights.shape==(516,50257) and features.shape==(516,) and error.shape==(50257,)
        assert all(torch.is_floating_point(x) and bool(torch.isfinite(x).all()) for x in (weights,features,error))
        assert len(self.l.token_ids)==50257 and len(self.l.token_to_col)==50257 and self.l.token_ids[self.l.token_to_col[z['target']]]==z['target']
        self.event['used']=True
    def end(self,result):
        z=self.event;assert z is not None and z['used']==(result.get('loss_status')=='scored')
        self.event=None;return z
def run(a):
 old=fc.run;oldsetup=fc.setup;capture={};trace=[];events=[];feedback=[];snap=[];schedule=[];p=numeric_probe()
 prior=None
 if a.mode=='fastshift':
  prior=json.loads((a.out/f'{a.seed}_fast.json').read_text());assert prior['mode']=='fast' and len(prior['schedule'])==12
  shift=[z['shares'] for z in prior['schedule'][3:]+prior['schedule'][:3]]
 state_alloc={}
 def setup_hook(a,seed):
  o,c=oldsetup(a,seed);capture.update(initial=state(c),rng=rng(),contract=Contract(c.spiking_language_loop,c));return o,c
 def at_wave(cases,wave):
  keys={str(t) for t in mixed(cases)};assert keys
  if len(schedule)<wave:
   assert len(schedule)==wave-1
   shares=shift[wave-1].copy() if a.mode=='fastshift' else ({k:.75 for k in keys} if wave==1 else state_alloc.copy())
   assert set(shares)==keys
   schedule.append(dict(wave=wave,shares=shares,nominal=nominal(cases,shares)))
  assert schedule[-1]['wave']==wave
  return schedule[-1]['shares']
 def learn_wrap(l,co,target,fn,args,kw,st,cases):
  ctr=capture['contract'];ctr.begin(l,co,int(target),st,cases)
  r=fn(co,target,*args,**kw);z=ctr.end(r)
  z.update(status=r.get('loss_status'),actual_w_norm=r.get('readout_applied_delta_norm',0));events.append(z)
  return r
 def before_write(w,features,error,st):capture['contract'].write(w,features,error,st)
 def credit_factor(cases,y,pos,wave):return factor(cases,y,pos,at_wave(cases,wave))
 def dose(st,r,g,f,features,x):
  trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],factor=f,gain=g,actual_update_norm=float(r[1]),read_sha=sha(features),direction_sha=sha(x)))
 def measure(o,c,cases,prompts,wave):
  shares=at_wave(cases,wave);qs=[];teacher_empty=[]
  for i in range(len(cases)):
   t=cases[i]['alternative']+[EOS]
   histories=range(3) if wave in (2,4,8,12) else (0,)
   for j in histories:
    for teacher in ((False,True) if wave in (2,4,8,12) else (True,)):
     q=frozen(o,c,prompts[i],t,HIST[j],teacher,p);q.update(i=i,history_index=j)
     if teacher and j==0:teacher_empty.append(q)
     for r in q['rows']:r.pop('read')
     qs.append(q)
  fb={}
  for t,(no,nc) in mixed(cases).items():
   pair=[[],[]]
   for q in teacher_empty:
    assert q['teacher'] and q['history']==[]
    for z in q['rows']:
     assert z['correct_prefix']
     if z['target']==t:pair[int(z['pos']!=0)].append(z)
   assert [len(v) for v in pair]==[no,nc]
   margin=[min(z['margin'] for z in v) if all(z['fresh'] for z in v) else None for v in pair]
   new,meta=propose(shares[str(t)],*margin);fb[str(t)]=dict(margins=margin,old=shares[str(t)],proposed=new,evidence=[[dict(pos=z['pos'],fresh=z['fresh'],target=z['target'],rival=z['rival'],rank=z['rank'],margin=z['margin'],logit_sha=z['logit_sha']) for z in v] for v in pair],**meta)
   if a.mode=='fast':state_alloc[str(t)]=new
  feedback.append(dict(wave=wave,feedback=fb,used=a.mode=='fast' and wave<12))
  snap.append(dict(wave=wave,W_sha=sha(c.spiking_language_loop.w_projector),owner_state=state(c)['owners_sha'],queries=qs))
  print('adaptive feedback',a.seed,a.mode,wave,shares,{k:(v['margins'],v['proposed']) for k,v in fb.items()},'complete',sum(q['complete'] for q in qs if not q['teacher']),flush=True)
 fc.setup=setup_hook
 fc.run=edit(old,[("n=len(updates);r=orig_learn(co,target_token,*args,**kw)","n=len(updates);r=adaptive_learn(l,co,target_token,orig_learn,args,kw,state,cases)"),("factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor","adaptive_before_write(weights,features,error,state);factor=adaptive_factor(cases,y,state['pos'],state['wave']);g=float(gain)*factor"),("r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)","r=orig_update(weights,x,error,g if factor!=1. else gain,**kw);adaptive_dose(state,r,g,factor,features,x)"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","adaptive_measure(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"causal-adaptive-position-budget",dict(adaptive_learn=learn_wrap,adaptive_before_write=before_write,adaptive_factor=credit_factor,adaptive_dose=dose,adaptive_measure=measure))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=old;fc.setup=oldsetup
 ref=json.loads((a.raw/f'fresh_{a.seed}_stock.json').read_text())['result']['base'];assert base['cases']==ref['cases'] and base['owners']==ref['owners'] and len(base['training'])==24
 assert len(trace)==base['sll']==len(base['updates'])==sum(z['used'] for z in events) and len(events)==84
 assert len(schedule)==len(feedback)==len(snap)==12 and capture['contract'].event is None
 for r,z in zip(trace,base['updates']):assert (r['wave'],r['i'],r['pos'],r['target'],r['factor'],r['gain'])==(z['wave'],z['i'],z['position'],z['target'],z['factor'],z['gain'])
 final=snap[-1]
 for q in final['queries']:
  old=(base['teacher'] if q['teacher'] else base['free'])[q['i']*3+q['history_index']]
  assert q['decisions']==old['decisions'] and q['complete']==old['complete'] and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in old['rows']]
 assert final['W_sha']==base['projector']
 assert a.mode!='fastshift' or (capture['initial']==prior['initial'] and list(capture['rng'])==prior['rng'])
 return dict(seed=a.seed,mode=a.mode,source=PIN,source_digest=runtime_source_sha256(),initial=capture['initial'],rng=capture['rng'],post=state(c),cases=base['cases'],schedule=schedule,feedback=feedback,events=events,trace=trace,scored=base['sll'],snapshots=snap,base_physical_ticks=base['physical_ticks'],extra_probe_ticks=sum(q['ticks'] for s in snap for q in s['queries']),physical_ticks=base['physical_ticks']+sum(q['ticks'] for s in snap for q in s['queries']),rollback_verified=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--mode',choices=('fast','fastshift'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.mode}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
