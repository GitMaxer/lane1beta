"""Actual native W gain redistribution for mixed onset/continuation token identities."""
import argparse,collections,hashlib,json
from pathlib import Path
import torch
from probe import clock,sha,PIN
from drift_run import state
from independent_run import fresh_base,edit,fc
from absolute_onset import numeric_probe,frozen,rng,HIST,G,Q,P,EOS
from ziwago.organism.trainer_handoff import runtime_source_sha256
def phase_factor(cases,target,pos,mode):
 freq=collections.Counter(t for q in cases for t in q['alternative'])
 if target==EOS:return 1.
 on=sum(q['alternative'][0]==target for q in cases);cont=sum(q['alternative'][1:].count(target) for q in cases)
 assert freq[target]==on+cont and freq[target]>0
 if on and cont:
  onset=.75 if mode=='onset' else .25
  return onset/on if pos==0 else (1-onset)/cont
 return 1./freq[target]
def run(a):
 old=fc.run;old_setup=fc.setup;capture={};trace=[];snap=[];p=numeric_probe()
 def setup_hook(a,seed):
  o,c=old_setup(a,seed);capture['initial']=state(c);capture['rng']=rng();return o,c
 def dose(st,r,g,f,features,x):
  trace.append(dict(wave=st['wave'],i=st['i'],pos=st['pos'],target=st['target'],factor=f,gain=g,actual_update_norm=float(r[1]),read_sha=sha(features),direction_sha=sha(x)))
 def measure(o,c,cases,prompts,wave):
  if wave not in (2,12):return
  qs=[]
  for i in (0,1):
   for j,hist in enumerate(HIST):
    t=cases[i]['alternative']+[EOS]
    for teacher in (False,True):
     q=frozen(o,c,prompts[i],t,hist,teacher,p);q.update(i=i,history_index=j)
     for r in q['rows']:r.pop('read')
     qs.append(q)
  snap.append(dict(wave=wave,clock=clock(c),W_sha=sha(c.spiking_language_loop.w_projector),owner_state=state(c)['owners_sha'],queries=qs))
  print('allocation snapshot',a.seed,a.mode,wave,[(q['i'],q['history_index'],q['complete'],q['rows'][0]['fresh'],q['rows'][0].get('margin')) for q in qs if not q['teacher']],flush=True)
 fc.setup=setup_hook
 fc.run=edit(old,[("factor=1./freq[y] if scaled and y!=es else 1.;g=float(gain)*factor","factor=allocation_factor(cases,y,state['pos'],allocation_mode);g=float(gain)*factor"),("r=orig_update(weights,x,error,g if factor!=1. else gain,**kw)","r=orig_update(weights,x,error,g if factor!=1. else gain,**kw);allocation_dose(state,r,g,factor,features,x)"),("if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)","allocation_measure(o,c,cases,prompts,wave)\n        if wave in (1,4,8,12):print('frequency',seed,scaled,wave,clock(c),flush=True)")],"absolute-positional-token-allocation",dict(allocation_factor=phase_factor,allocation_mode=a.mode,allocation_dose=dose,allocation_measure=measure))
 try:o,c,base=fresh_base(a,a.seed,True,True)
 finally:fc.run=old;fc.setup=old_setup
 ref=json.loads((a.raw/f'fresh_{a.seed}_stock.json').read_text())['result']['base'];assert base['cases']==ref['cases'] and base['owners']==ref['owners'] and len(base['training'])==len(ref['training'])==24
 assert len(trace)==base['sll']==len(base['updates']) and [q['wave'] for q in snap]==[2,12]
 for r,z in zip(trace,base['updates']):assert (r['wave'],r['i'],r['pos'],r['target'],r['factor'],r['gain'])==(z['wave'],z['i'],z['position'],z['target'],z['factor'],z['gain'])
 # same nominal budget per content token/complete two-pair wave, irrespective of scored events.
 cf=collections.defaultdict(float)
 for q in base['cases']:
  for j,t in enumerate(q['alternative']):cf[t]+=phase_factor(base['cases'],t,j,a.mode)
 assert all(abs(v-1)<1e-10 for v in cf.values())
 final=snap[-1]
 for q in final['queries']:
  old=(base['teacher'] if q['teacher'] else base['free'])[q['i']*3+q['history_index']]
  assert q['decisions']==old['decisions'] and q['complete']==old['complete'] and [r['logit_sha'] for r in q['rows']]==[r['logit_sha'] for r in old['rows']]
 assert final['W_sha']==base['projector']
 return dict(seed=a.seed,mode=a.mode,source=PIN,source_digest=runtime_source_sha256(),initial=capture['initial'],rng=capture['rng'],post=state(c),cases=base['cases'],nominal_budget=dict(cf),trace=trace,scored=base['sll'],snapshots=snap,base_physical_ticks=base['physical_ticks'],extra_probe_ticks=sum(q['ticks'] for s in snap for q in s['queries']),physical_ticks=base['physical_ticks']+sum(q['ticks'] for s in snap for q in s['queries']),rollback_verified=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(302,304),required=True);p.add_argument('--mode',choices=('onset','reverse'),required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);a.assets=a.assets.resolve();a.raw=a.raw.resolve();a.out=a.out.resolve();a.dir=a.raw
 r=run(a);f=a.out/f'{a.seed}_{a.mode}.json';f.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,r['physical_ticks'],r['scored'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
