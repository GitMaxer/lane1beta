"""Prospective bounded spectral context conditioning in actual native learning."""
import argparse,contextlib,importlib.util,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('purple_p07',HERE.parent/'purple_context_v7'/'run.py');p7=importlib.util.module_from_spec(spec);spec.loader.exec_module(p7)
p5=p7.p5;p2=p5.p2;p4=p5.p4;r=p5.r;shared=p5.shared;prop=p5.prop;contrast=p7.contrast_mod
spec=importlib.util.spec_from_file_location('purple_context_conditioning',HERE/'conditioning.py');cond=importlib.util.module_from_spec(spec);spec.loader.exec_module(cond)
SEEDS=(4131,4133);MODES=('raw','center','half','ridge')
FIX={4131:(('Mary','Alex','Nancy','Kevin'),('north library','south library','west library')),4133:(('Patricia','Steven','Sandra','Charles'),('upper hall','lower hall','central hall'))}
class ConditionedRoute(p5.SharedRoute):
 @contextlib.contextmanager
 def active(self):
  with super().active():
   orig=p2.mix_native
   def mix(x,res,mode):
    s=self.s;assert all(s['query_registry'].current(z)for z in s['catalog'])
    return orig(x,cond.transform(res,s['receipt'].role,s['center'],s['conditioner'],s['contrast_mode']),mode)
   with p2.hook(p2,'mix_native',mix):yield self
def observations(seed):
 names,ctx=FIX[seed];out=[]
 for j,c in enumerate(ctx):
  for i,g in enumerate(names):
   rec=names[(i+j+1)%4]
   for w in (0,1):
    raw,sp=shared._assemble(((None,'At '),('context',c),(None,', '),('giver',g),(None,' handed a docket to '),('receiver',rec),(None,'.'))if w==0 else (('receiver',rec),(None,' received a docket from '),('giver',g),(None,' at '),('context',c),(None,'.')))
    assert all(raw[s.start:s.end].decode()==s.literal for s in sp.values())
    out.append(dict(id=f'fact-{j}-{i}-{w}',group=w,raw=raw,spans=sp))
 return out
def cases(seed):
 names,contexts=FIX[seed];qs=[]
 for i,n in enumerate(names[:2]):
  for j,c in enumerate(contexts):
   qs.extend((shared._query(f'train-{j}-{i}-giver-0',c,n,'giver','partner','train',0),shared._query(f'held-{j}-{i}-giver',c,n,'giver','partner','held_wrapper',2)))
 return qs,{q.source_id:q for q in qs}
def metrics(c,scope,rows,xs,seed,name):
 results=[];read={}
 with p2.ExternalEvaluationBackupCache()as ca:
  for s in xs:
   z,x=r.run_call(c,scope,rows,s,'joint',seed,False,cache=ca);results.append(z);read[s['event'].source_id]=x
 cos=[]
 for i in (0,1):
  for j,k in ((0,1),(0,2),(1,2)):
   a,b=[read.get(f'held-{h}-{i}-giver')for h in (j,k)]
   if a is not None and b is not None:cos.append(float(F.cosine_similarity(a,b,dim=0)))
 print(seed,name,'exact',sum(x['exact']for x in results),'eventful',sum(x['eventful']for x in results),flush=True)
 return dict(rows=results,context_cosines=cos)
def run(seed,assets,mode,smoke=False):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p12-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   c.life.cfg.language_full_window=True;c.life.cfg.validate_controls();assert c.life.cfg.ticks_per_token==4
   qs,declared=cases(seed);reg=p2.Registry();factreg=prop.FactSlotRegistry(p2.Registry());src=[p5.source(c,q,reg,factreg,declared)for q in qs]
   at=[s for s in src if s['event'].split=='train'];ah=[s for s in src if s['event'].split=='held_wrapper'];assert len(at)==len(ah)==6
   group={}
   for s in at:
    k=s['partner'].identity;v=contrast.unit(s['residual'][contrast.block(s['receipt'].role)])
    if k in group:assert torch.allclose(v,group[k],rtol=0.,atol=2e-7)
    else:group[k]=v
   assert len(group)==3;U=torch.stack(list(group.values()),dim=1);mu=U.mean(1);T=cond.conditioner(U)
   for s in src:s['center']=mu;s['conditioner']=T;s['catalog']=[x['partner']for x in at];s['contrast_mode']=mode
   # Only input geometry; form no target-conditioned vector or fact permit.
   base=[s for s in at if s['event'].source_id.split('-')[2]=='0'];u=[contrast.unit(s['residual'][contrast.block('giver')])for s in base];v=[contrast.unit(cond.transform(s['residual'],'giver',mu,T,mode)[contrast.block('giver')])for s in base]
   geometry=dict(operator_min=float(torch.linalg.eigvalsh(T.double()).min()),operator_max=float(torch.linalg.eigvalsh(T.double()).max()),before_cosines=[float(u[i]@u[j])for i,j in ((0,1),(0,2),(1,2))],after_cosines=[float(v[i]@v[j])for i,j in ((0,1),(0,2),(1,2))])
   teachers=p7.teachers(qs,observations(seed))
   def truth(core,seed,s):
    t=teachers[s['event'].source_id];assert t['status']=='known'
    ids=list(core.encode_text(t['response']));assert len(ids)==1 and ids[0]not in s['ids'] and t['response'].encode()not in s['event'].raw
    return t['response'],ids[0]
   for s in src:truth(c,seed,s)
   ro=c.dendritic_plateau_readout;scope=p2.PilotScope(ro,reg,capacity=8);bank=p2.capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   try:
    for s in at:
     if s['event'].source_id not in ('train-0-0-giver-0','train-0-1-giver-0'):continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in p2.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==2
    for s in src:
     row=next(x for x in rows if x.receipt.key==s['receipt'].key)
     assert np.array_equal(row.query,s['q'].numpy())
    credit=p4.Credit(c.spiking_language_loop,'compensated')
    with p2.hook(p2,'truth',truth),p2.hook(r,'PhaseRoute',ConditionedRoute):
     if smoke:
      z=p4.train(c,scope,rows,at[0],seed,credit,1);return dict(smoke=True,train=z,panel=metrics(c,scope,rows,ah[:1],seed,'smoke'),geometry=geometry)
     panels={'initial':metrics(c,scope,rows,ah,seed,'initial')};lessons=[]
     for rnd in range(1,5):
      for s in p2.schedule(at,rnd):
       lessons.append(p4.train(c,scope,rows,s,seed,credit,rnd))
       if len(lessons)in (1,2,6):name='L'+str(len(lessons));panels[name]=metrics(c,scope,rows,ah,seed,name)
      if rnd in (2,4):name='A'+str(rnd);panels[name]=metrics(c,scope,rows,ah,seed,name)
      print(seed,mode,'round',rnd,'bank',len(credit.bank),flush=True)
    return dict(seed=seed,mode=mode,geometry=geometry,panels=panels,lessons=lessons,credit=credit.records,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close();factreg.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
