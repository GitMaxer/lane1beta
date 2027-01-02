"""Checked cortex consumer of the graded hippocampal DA receipt."""
import argparse,json,subprocess
from pathlib import Path
import torch
import probe,stable_probe,actuation_probe
from stable import fit,scores
from ca1 import threshold
from ziwago.organism.trainer_handoff import runtime_source_sha256
def case(c,snapshot,q,i,state,noise,seed,arm,wh,m,t):
 # Wrap native runtime restoration only to attach a temporary consumer hook
 # to the restored real cortical object. Record only the final physical tick.
 original_load=c.load_runtime_state;seen=[];restore=[]
 def load(*a,**kw):
  result=original_load(*a,**kw);moe=c.moe_cortex;original=moe.step
  def step(*args,**kwargs):
   ctx=kwargs['organism_context'];seen.append(dict(da_phasic=float(ctx['da_phasic']),ne=float(ctx['ne']),ach=float(ctx['ach']),da=float(ctx['da']),learn=bool(kwargs['learn'])))
   return original(*args,**kwargs)
  moe.step=step;restore.append(moe);return result
 c.load_runtime_state=load
 try:r=actuation_probe.case(c,snapshot,q,i,state,noise,seed,arm,wh,m,t)
 finally:
  del c.load_runtime_state
  for x in restore:del x.step
 assert len(seen)==3 and seen[-1]['da_phasic']==r['bundle']['after']['da_phasic'] and seen[-1]['ne']==r['bundle']['after']['ne'] and not seen[-1]['learn']
 r['actual_cortical_da']=seen[-1];return r
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 probe.SOURCES=actuation_probe.SOURCES;probe.UNKNOWN=actuation_probe.UNKNOWN;torch.set_num_threads(1);torch.set_num_interop_threads(1)
 seed=133;c=probe.core(a,seed);q=probe.cues(c);r,_,wh=probe.train(c,q);snap=c.export_runtime_state()
 f=[stable_probe.case(c,snap,q,i,state,0.,seed,0,wh) for i in range(len(probe.SOURCES)) for state in probe.STATES]
 m=fit(f);cal=[stable_probe.case(c,snap,q,i,state,.10,seed,1,wh) for i in range(len(probe.SOURCES)) for state in probe.STATES];t=threshold([scores(m,x)['ca3'] for x in cal])
 rows=[case(c,snap,q,i,state,noise,seed,arm,wh,m,t) for i in (0,1,8,9) for state in ('low','high') for noise in ((0.,.20) if i<8 else (0.,)) for arm in ('stock','graded')]
 out=dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,seed=seed,training=r,fit=f,calibration=cal,threshold=t,rows=rows,physical_ticks=32+sum(x['ticks'] for x in f+cal)+sum(x['physical_ticks'] for x in rows),local_ca3_writes=32)
 with a.out.open('x') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),out['physical_ticks'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
