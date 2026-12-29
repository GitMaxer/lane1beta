import argparse,json,subprocess,time
from pathlib import Path
import numpy as np
import torch
import probe
from gate import gate
from summarize import cos,dist
from ziwago.organism.trainer_handoff import runtime_source_sha256
CAL=('weather observation code 雨','weather observation code 晴','archive reference marker ①','archive reference marker ②','the silver lever is open','the silver lever is not open','the artist greets the sailor','the sailor greets the artist')
HOLD=('laboratory record label água','laboratory record label agua','inspection reference key +4','inspection reference key -4','the glass valve is closed','the glass valve is not closed','the cyclist guides the runner','the runner guides the cyclist')
GAINS=(0.,.025,.05,.1,.2,.35,.5)
def attach_gain(g):
 def fn(native,sensory,ach,*,enabled=True):
  # gate maps input to theta fraction .25+.5*ach; express smaller slope
  # as a centered contraction of the controller's ACh coordinate.
  a=.5+2*g*(ach-.5)
  return gate(native,sensory,a,enabled=enabled)
 return fn
def evaluate(rows):
 idx={(r['seed'],r['source'],r['state'],r['gain']):r for r in rows}
 keys={(r['seed'],r['source']) for r in rows};seeds={k[0] for k in keys};sources=sorted({k[1] for k in keys});gains=sorted({r['gain'] for r in rows})
 ret={};base={}
 for g in gains:
  rs={}
  for key in ('q','ec','dg','ca3','context'):
   def v(r):return r['sequence']['q'] if key=='q' else r['physical'][0][key]
   correct={};margins=[]
   for seed,src in keys:
    ref=[v(idx[seed,j,'mid',g]) for j in sources]
    for state in ('low','high'):
     r=idx[seed,src,state,g];sims=[cos(v(r),x) for x in ref]
     m=sims[src]-max(sims[:src]+sims[src+1:]);margins.append(m);correct[(seed,src,state)]=m>1e-8
   if g==0:base[key]=correct
   rs[key]=dict(correct=sum(correct.values()),total=len(correct),loss_vs_fixed=sum(base[key][k] and not correct[k] for k in correct),gain_vs_fixed=sum(not base[key][k] and correct[k] for k in correct),min_margin=min(margins))
  drift=[dist(idx[s,i,'low',g]['sequence']['q'],idx[s,i,'high',g]['sequence']['q']) for s,i in keys]
  rs['drift']=dict(min=min(drift),max=max(drift),mean=float(np.mean(drift)))
  rs['bank_identity']=all(idx[s,i,st,g]['select']==idx[s,i,st,0.]['select'] and idx[s,i,st,g]['bank']==idx[s,i,st,0.]['bank'] for s,i in keys for st in ('low','mid','high'))
  ret[g]=rs
 return ret
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 def part(sources,seeds,gains):
  probe.SOURCES=sources;rows=[];t0=time.monotonic()
  for seed in seeds:
   for i in range(len(sources)):
    for g in gains:
     probe.gate=attach_gain(g)
     for state in ('low','mid','high'):
      r=probe.case(a,seed,i,state,'gated');r['gain']=g;rows.append(r)
    print(seed,i,len(rows),round(time.monotonic()-t0,2),flush=True)
  return rows,evaluate(rows)
 rows,cal=part(CAL,(87,88),GAINS)
 good=[g for g,v in cal.items() if g>0 and v['drift']['min']>1e-6 and v['bank_identity'] and all(v[key]['loss_vs_fixed']==0 for key in ('q','ec','dg','ca3','context'))]
 chosen=max(good,default=0.);print('calibration chosen',chosen,cal,flush=True)
 # Freeze selection to disk before holdout.
 with a.calibration.open('x') as f:json.dump(dict(gains=GAINS,chosen=chosen,calibration=cal),f,indent=2,allow_nan=False);f.write('\n')
 hold,held=part(HOLD,(89,90),tuple(sorted({0.,chosen,.5})))
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,cal_sources=CAL,hold_sources=HOLD,chosen=chosen,calibration=cal,heldout=held,cal_rows=rows,hold_rows=hold,physical_ticks=2*(len(rows)+len(hold))),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),len(hold),2*(len(rows)+len(hold)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);run(p.parse_args())
