"""P03 actual native acquisition via frozen P02 route + physical phase transport."""
import argparse,contextlib,hashlib,importlib.util,inspect,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from geometry import transform,THETA,LEGACY,MODES
p2path=Path(__file__).resolve().parents[1]/'purple_context_v2'/'run.py'
spec=importlib.util.spec_from_file_location('purple_p02_native',p2path);p2=importlib.util.module_from_spec(spec);spec.loader.exec_module(p2)
BASE=p2.Route
SOURCE={4031:(('Marta','giver',('Aron','Nadia','Ivo')),('Rafael','receiver',('Elise','Cora','Derek'))),4033:(('Milo','giver',('Tessa','Vera','Niko')),('Hanna','receiver',('Gavin','Orla','Klaus')))}
TEACHER={4031:(('pink','gray','gold'),('cream','navy','coral')),4033:(('bronze','olive','tan'),('cyan','plum','rust'))}
p2.SOURCE.update(SOURCE);p2.TEACHER.update(TEACHER)

class PhaseRoute(BASE):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw);self.observations=[];self.actual_position=None
 @contextlib.contextmanager
 def active(self):
  def transport(x,res,mode):
   if self.actual_position is None:raise RuntimeError('missing actual position')
   return transform(x,res,self.actual_position,mode)
  with p2.hook(p2,'mix_native',transport),p2.hook(p2,'ANGLE',LEGACY if self.mode=='legacy'else THETA):
   with super().active():
    original=self.c._language_token_components;l=self.c.spiking_language_loop
    def observe(*a,**kw):
     pos=int(a[2]);assert pos==len(a[1]) and self.actual_position is None
     self.actual_position=pos
     try:
      ret=original(*a,**kw)
      d=ret[0];logits=d.get('mesh_decoder',d.get('spiking'));x=l.decoder_input(l.last_features).detach().clone()
      self.observations.append(dict(position=pos,prefix=list(a[1]),read=x,logits=logits.detach().clone(),eventful=bool(l.last_spike_nonzero)))
      return ret
     finally:self.actual_position=None
    with p2.hook(self.c,'_language_token_components',observe):yield self
 def receipt(self,start,end):
  ret=super().receipt(start,end);assert len(self.observations)==len(ret['reads'])
  return ret

def metrics(route,expected,eos):
 # Observed logits and labels enter after native scoring ONLY. Geometry has
 # no target access; all vectors/score arrays remain local to the call.
 rows=[]
 for q in route.observations:
  x=q['logits'];pos=q['position'];want=expected if pos==0 else eos
  other=x.clone();other[eos]=-torch.inf;other[expected]=-torch.inf
  best=float(other.max());content=float(x[expected]);stop=float(x[eos]);rank=int((x>x[want]).sum())+1
  rows.append(dict(position=pos,eventful=q['eventful'],correct_prefix=(not q['prefix'] if pos==0 else q['prefix']==[expected]),target_rank=rank,content_minus_eos=content-stop,content_minus_other=content-best,eos_minus_other=stop-best,eos_minus_content=stop-content))
 ph=None
 if len(route.observations)==2 and all(z['eventful']for z in route.observations):
  ph=float(F.cosine_similarity(route.observations[0]['read'],route.observations[1]['read'],dim=0))
 return rows,ph

def run_call(c,scope,rows,s,mode,seed,train,wave=0,cache=None):
 box=[]
 def factory(*args):
  q=PhaseRoute(*args);box.append(q);return q
 with p2.hook(p2,'Route',factory):
  if train:z=p2.train_one(c,scope,rows,s,mode,seed,wave)
  else:z=p2.eval_one(c,scope,rows,s,mode,seed,cache)
 assert len(box)==1
 q=box[0];m,ph=metrics(q,p2.truth(c,seed,s)[1],c.eos_token_id);z.update(metrics=m,phase_cos=ph)
 x=q.observations[0]['read'].clone() if q.observations and q.observations[0]['eventful']else None
 return z,x

def panel(c,scope,rows,xs,mode,seed,name):
 results=[];xs_read={}
 with p2.ExternalEvaluationBackupCache()as ca:
  for s in xs:
   z,x=run_call(c,scope,rows,s,mode,seed,False,cache=ca);results.append(z);xs_read[s['event'].source_id]=x
 contrasts=[]
 for k in (0,1):
  a,b=[xs_read.get(f'{k}:{j}:held')for j in (0,1)]
  if a is not None and b is not None:contrasts.append(float(F.cosine_similarity(a,b,dim=0)))
 print(seed,mode,name,'exact',sum(x['exact']for x in results),'first',sum(x['first']for x in results),'eventful',sum(x['eventful']for x in results),'early_eos',sum(bool(x['decisions'])and x['decisions'][0]==c.eos_token_id for x in results),flush=True)
 return dict(rows=results,partner_cosines=contrasts)

def run(seed,assets,mode,smoke=False):
 assert p2.runtime_source_sha256()==p2.RUNTIME and p2.hf(inspect.getsourcefile(p2.Flat))==p2.FLAT_SHA
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p03-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));assert list(c.spiking_language_loop.token_ids)==list(range(50257))
   c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   reg=p2.Registry();src=[p2.source(c,e,reg)for e in p2.events(seed)];ro=c.dendritic_plateau_readout;scope=p2.PilotScope(ro,reg,capacity=8);bank=p2.capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   for s in src:p2.truth(c,seed,s)
   try:
    for s in src:
     if s['event'].source_id not in ('0:0:train','1:0:train'):continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in p2.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==2
    aa=[s for s in src if s['event'].source_id.split(':')[1]in ('0','1')];bb=[s for s in src if s['event'].source_id.split(':')[1]=='2']
    at=[s for s in aa if s['event'].split=='train'];ah=[s for s in aa if s['event'].split=='held']
    bt=[s for s in bb if s['event'].split=='train'];bh=[s for s in bb if s['event'].split=='held']
    if smoke:
     z,_=run_call(c,scope,rows,at[0],mode,seed,True,wave=1);print('SMOKE',z['updates'],z['ticks'],z['phase_cos'],flush=True)
     e=panel(c,scope,rows,ah[:1],mode,seed,'smoke');return dict(smoke=True,train=z,panel=e)
    panels={'initial':panel(c,scope,rows,ah,mode,seed,'initial')};lessons=[]
    for rnd in range(1,5):
     for s in p2.schedule(at,rnd):
      z,_=run_call(c,scope,rows,s,mode,seed,True,wave=rnd);lessons.append(z)
      if len(lessons)in (1,2,4):name='L'+str(len(lessons));panels[name]=panel(c,scope,rows,ah,mode,seed,name)
     print(seed,mode,'round',rnd,'updates',sum(x['updates']for x in lessons),flush=True)
    panels['A4']=panel(c,scope,rows,ah,mode,seed,'A4')
    if mode in ('legacy','joint'):
     original=c.pure_neural_generate_response;seen=[]
     def released(*a,**kw):
      assert kw.get('release_adaptation') is False
      kw['release_adaptation']=True
      g=original(*a,**kw);seen.append(bool(g['cortical_fast_adaptation_release']['applied']));return g
     with p2.hook(c,'pure_neural_generate_response',released):
      panels['A4_release']=panel(c,scope,rows,ah,mode,seed,'A4_release')
     panels['A4_release']['native_release_applied']=sum(seen);assert len(seen)==4
    gate=not any(x['exact']for x in panels['initial']['rows'])and all(x['eventful']for x in panels['initial']['rows'])and all(x['exact']for x in panels['A4']['rows'])
    b_lessons=[]
    if gate:
     panels['B0']=panel(c,scope,rows,bh,mode,seed,'B0')
     for rnd in range(1,3):
      for s in p2.schedule(bt,rnd):z,_=run_call(c,scope,rows,s,mode,seed,True,wave=4+rnd);b_lessons.append(z)
     panels['A_after_B']=panel(c,scope,rows,ah,mode,seed,'A_after_B');panels['B2']=panel(c,scope,rows,bh,mode,seed,'B2')
    u=p2.source(c,p2.event('unknown','held',1,'Unknown','Una','giver'),reg)
    with p2.ReadLease(ro,scope,rows)as lease:
     dec=lease.cleanup(ro,u['event'].prompt,u['receipt'],u['q'],ro._compute_cortical_sdr2048(u['content'],normalize=False));assert not dec.authority
    s=ah[0];reg.revoke(s['partner'].occurrence_id);assert not reg.current(s['partner'])and reg.current(s['receipt'])
    neg=dict(unknown_refused=not dec.authority,revoked_partner_refused=not reg.current(s['partner']))
    return dict(seed=seed,mode=mode,gate=gate,panels=panels,lessons=lessons,B_lessons=b_lessons,negative=neg,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SOURCE,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 r=run(a.seed,a.assets,a.mode,a.smoke);a.out.write_text(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
