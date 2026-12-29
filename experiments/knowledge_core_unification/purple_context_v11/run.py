"""Native source-only direct versus reciprocal relation transfer."""
import argparse,contextlib,importlib.util,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('purple_p07',HERE.parent/'purple_context_v7'/'run.py');p7=importlib.util.module_from_spec(spec);spec.loader.exec_module(p7)
p5=p7.p5;p2=p5.p2;p4=p5.p4;r=p5.r;shared=p5.shared;prop=p5.prop;contrast=p7.contrast_mod
SEEDS=(4121,4123);MODES=('forward','paired')
FIX={4121:(('Jane','Chris','Linda','Simon'),('north depot','south depot')),4123:(('Susan','Andrew','Martha','William'),('upper office','lower office'))}
def observations(seed):
 names,ctx=FIX[seed];out=[]
 for j,c in enumerate(ctx):
  for i,g in enumerate(names):
   rec=names[(i+(1 if j==0 else -1))%4]
   for w in (0,1):
    raw,sp=shared._assemble(((None,'At '),('context',c),(None,', '),('giver',g),(None,' handed a docket to '),('receiver',rec),(None,'.'))if w==0 else (('receiver',rec),(None,' received a docket from '),('giver',g),(None,' at '),('context',c),(None,'.')))
    assert all(raw[s.start:s.end].decode()==s.literal for s in sp.values())
    out.append(dict(id=f'fact-{j}-{i}-{w}',group=w,raw=raw,spans=sp))
 return out
def cases(seed):
 names,contexts=FIX[seed];qs=[]
 for i in (0,2):
  for j,c in enumerate(contexts):
   qs.extend((shared._query(f'train-{j}-{i}-giver-0',c,names[i],'giver','partner','train',0),shared._query(f'held-{j}-{i}-giver',c,names[i],'giver','partner','held_wrapper',2)))
 for i in (1,3):
  for j,c in enumerate(contexts):
   if j==0:qs.append(shared._query(f'train-{j}-{i}-receiver-0',c,names[i],'receiver','partner','train',0))
   qs.append(shared._query(f'held-{j}-{i}-receiver',c,names[i],'receiver','partner','held_wrapper'if j==0 else'held_inverse_combo',2))
 return qs,{q.source_id:q for q in qs}
def metrics(c,scope,rows,xs,seed,name):
 results=[];read={}
 with p2.ExternalEvaluationBackupCache()as ca:
  for s in xs:
   z,x=r.run_call(c,scope,rows,s,'joint',seed,False,cache=ca);results.append(z);read[s['event'].source_id]=x
 cos=[]
 for i,role in ((0,'giver'),(2,'giver'),(1,'receiver'),(3,'receiver')):
  a,b=[read.get(f'held-{j}-{i}-{role}')for j in (0,1)]
  if a is not None and b is not None:cos.append(float(F.cosine_similarity(a,b,dim=0)))
 print(seed,name,'forward',sum(x['exact']for x in results if x['key'].endswith('giver')),'reverse0',sum(x['exact']for x in results if x['key'].startswith('held-0')and x['key'].endswith('receiver')),'reverse1',sum(x['exact']for x in results if x['key'].startswith('held-1')and x['key'].endswith('receiver')),'eventful',sum(x['eventful']for x in results),flush=True)
 return dict(rows=results,context_cosines=cos)
def run(seed,assets,mode,smoke=False):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p11-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   c.life.cfg.language_full_window=True;c.life.cfg.validate_controls();assert c.life.cfg.ticks_per_token==4
   qs,declared=cases(seed);reg=p2.Registry();factreg=prop.FactSlotRegistry(p2.Registry());src=[p5.source(c,q,reg,factreg,declared)for q in qs]
   ft=[s for s in src if s['event'].split=='train'and s['receipt'].role=='giver'];it=[s for s in src if s['event'].split=='train'and s['receipt'].role=='receiver'];ah=[s for s in src if s['event'].split.startswith('held')];assert len(ft)==4 and len(it)==2 and len(ah)==8
   at=ft+(it if mode=='paired'else [s for s in ft if s['event'].source_id.startswith('train-0')]);assert len(at)==6
   group={}
   for s in ft:
    k=s['partner'].identity;v=contrast.unit(s['residual'][contrast.block(s['receipt'].role)])
    if k in group:assert torch.allclose(v,group[k],rtol=0.,atol=2e-7)
    else:group[k]=v
   assert len(group)==2;mu=torch.stack(list(group.values())).mean(0)
   for s in src:
    v=contrast.unit(s['residual'][contrast.block(s['receipt'].role)])
    assert torch.allclose(v,group[s['partner'].identity],rtol=0.,atol=2e-7)
    s['center']=mu;s['catalog']=[x['partner']for x in ft];s['contrast_mode']='center'
   teachers=p7.teachers(qs,observations(seed))
   def truth(core,seed,s):
    t=teachers[s['event'].source_id];assert t['status']=='known'
    ids=list(core.encode_text(t['response']));assert len(ids)==1 and ids[0]not in s['ids'] and t['response'].encode()not in s['event'].raw
    return t['response'],ids[0]
   for s in src:truth(c,seed,s)
   ro=c.dendritic_plateau_readout;scope=p2.PilotScope(ro,reg,capacity=8);bank=p2.capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   try:
    keys=set()
    for s in ft+it:
     if s['receipt'].key in keys:continue
     keys.add(s['receipt'].key)
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in p2.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==4
    for s in src:
     row=next(x for x in rows if x.receipt.key==s['receipt'].key)
     assert np.array_equal(row.query,s['q'].numpy())
    credit=p4.Credit(c.spiking_language_loop,'compensated')
    with p2.hook(p2,'truth',truth),p2.hook(r,'PhaseRoute',p7.ContrastRoute):
     if smoke:
      z=p4.train(c,scope,rows,at[0],seed,credit,1);return dict(smoke=True,train=z,panel=metrics(c,scope,rows,ah[:1],seed,'smoke'))
     panels={'initial':metrics(c,scope,rows,ah,seed,'initial')};lessons=[]
     for rnd in range(1,7):
      for s in p2.schedule(at,rnd):lessons.append(p4.train(c,scope,rows,s,seed,credit,rnd))
      if rnd in (2,4,6):name='R'+str(rnd);panels[name]=metrics(c,scope,rows,ah,seed,name)
      print(seed,mode,'round',rnd,'bank',len(credit.bank),flush=True)
    return dict(seed=seed,mode=mode,panels=panels,lessons=lessons,credit=credit.records,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close();factreg.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
