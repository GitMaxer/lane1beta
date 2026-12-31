"""P07 shared source proposal: training-only unsupervised context contrasts."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;p5dir=HERE.parent/'purple_context_v5'
# Avoid geometry.py name collision with P03 imported by P05.
spec=importlib.util.spec_from_file_location('purple_context_contrast',HERE/'geometry.py');contrast_mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(contrast_mod)
spec=importlib.util.spec_from_file_location('purple_p05_native',p5dir/'run.py');p5=importlib.util.module_from_spec(spec);spec.loader.exec_module(p5)
p2=p5.p2;shared=p5.shared;BASE=p5.SharedRoute
SEEDS=(4091,4093);MODES=('raw','center','sham')
FIX={4091:(('Laura','David','Anna','John'),('north harbor','south harbor')),4093:(('Emma','Paul','Sarah','Peter'),('upper garden','lower garden'))}
def observations(seed):
 names,ctx=FIX[seed];out=[]
 for j,c in enumerate(ctx):
  step=1 if j==0 else -1
  for i,g in enumerate(names):
   rec=names[(i+step)%4]
   for w in (0,1):
    raw,sp=shared._assemble(((None,'At '),('context',c),(None,', '),('giver',g),(None,' handed a docket to '),('receiver',rec),(None,'.'))if w==0 else (('receiver',rec),(None,' received a docket from '),('giver',g),(None,' at '),('context',c),(None,'.')))
    assert all(raw[s.start:s.end].decode()==s.literal for s in sp.values())
    out.append(dict(id=f'fact-{j}-{i}-{w}',group=w,raw=raw,spans=sp))
 return out
def teachers(qs,facts):
 out={}
 for q in qs:
  if q.source_status!='witnessed'or q.operation!='partner':continue
  rows=[f for f in facts if f['spans']['context'].literal==q.context.literal and f['spans'][q.cue.role].literal==q.cue.literal]
  recs={f['spans']['receiver'if q.cue.role=='giver'else'giver'].literal for f in rows}
  if len(recs)!=1 or len({f['group']for f in rows})<2 or len({f['raw']for f in rows})<2:out[q.source_id]=dict(status='unknown');continue
  x=next(iter(recs));assert x.encode()not in q.raw
  out[q.source_id]=dict(status='known',response=x)
 return out
def cases(seed):
 names,contexts=FIX[seed];qs=[]
 for i,n in enumerate(names):
  for j,c in enumerate(contexts):
   qs.extend((shared._query(f'train-{j}-{i}-giver-0',c,n,'giver','partner','train',0),shared._query(f'held-{j}-{i}-giver',c,n,'giver','partner','held_wrapper',2)))
 qs.extend((shared._query('neg-unknown-person',contexts[0],'Unknown','giver','partner','negative',2,'unknown_identity'),
  shared._query('neg-unknown-context','west missing archive',names[0],'giver','partner','negative',2,'unknown_context'),
  shared._query('neg-ambiguous-context','north or south harbor',names[0],'giver','partner','negative',2,'ambiguous_context'),
  shared._query('neg-conflicting-relation','reserve archive',names[0],'giver','partner','negative',2,'witnessed'),
  shared._query('neg-negated',contexts[0],names[0],'giver','negated','negative',3,'negated'),
  shared._query('neg-missing-relation','reserve archive',names[1],'giver','partner','negative',2,'witnessed')))
 d={q.source_id:q for q in qs};return qs[:16],d
class ContrastRoute(BASE):
 def __init__(self,*a,**kw):super().__init__(*a,**kw)
 def active(self):
  import contextlib
  @contextlib.contextmanager
  def scope():
   with super(ContrastRoute,self).active():
    original=p2.mix_native
    def mix(x,res,mode):
     s=self.s;assert all(s['query_registry'].current(z)for z in s['catalog'])
     v=contrast_mod.contrast(res,s['receipt'].role,s['center'],s['contrast_mode'])
     return original(x,v,mode)
    with p2.hook(p2,'mix_native',mix):yield self
  return scope()
def run(seed,assets,mode,smoke=False):
 qs,d=cases(seed);orig=p5.source;seen=[]
 def source(c,q,*a,**kw):
  s=orig(c,q,*a,**kw);seen.append(s)
  if len(seen)==16:
   cat=[x for x in seen if x['event'].source_id in {f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1)}]
   groups={}
   for t in cat:
    k=t['partner'].identity;v=contrast_mod.unit(t['residual'][contrast_mod.block(t['receipt'].role)])
    if k in groups:assert torch.allclose(v,groups[k],rtol=0.,atol=2e-7)
    else:groups[k]=v
   assert len(groups)==2
   mu=torch.stack(list(groups.values())).mean(0)
   for t in seen:t['center']=mu;t['catalog']=[x['partner']for x in cat];t['contrast_mode']=mode
  return s
 with p2.hook(p5,'cases',lambda:(qs,d)),p2.hook(shared,'observed_facts',lambda:observations(seed)),p2.hook(shared,'teacher_inventory',teachers),p2.hook(p5,'source',source),p2.hook(p5,'SharedRoute',ContrastRoute):
  z=p5.run(seed,assets,'compensated','full',smoke);z['contrast_mode']=mode
 return z
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
