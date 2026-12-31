"""Native actual intrinsic state counterfactuals on matched transient owner."""
import argparse,importlib.util,json,random,tempfile,shutil,time,sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
p4dir=HERE.parent/'purple_context_v4';sys.path.insert(0,str(p4dir))
spec=importlib.util.spec_from_file_location('purple_p04',p4dir/'run.py')
p4=importlib.util.module_from_spec(spec);spec.loader.exec_module(p4)
p2=p4.p2;r=p4.r
SOURCE={4101:(('Helen','giver',('Mark','Alice','Eric')),('Diana','receiver',('Simon','Maria','Oscar'))),4103:(('Kate','giver',('George','Julia','James')),('Victor','receiver',('Thomas','Lara','Neil')))}
TEACHER={4101:(('black','peach','copper'),('green','white','violet')),4103:(('orange','silver','brown'),('blue','cream','red'))}
p2.SOURCE.update(SOURCE);p2.TEACHER.update(TEACHER)
SEEDS=tuple(SOURCE);MODES=('hard',)
def paths(c):
 d={'chem':[(c.chemistry.s,k)for k in ('da','ne','ach','ht','cort','ecb','no','h2s','zn','mg','da_phasic')],
    'metabolic':[(c.chemistry.s,k)for k in ('ox','ado','lactate')]+[(c.chemistry,k)for k in ('zone_atp','zone_ado','zone_load')],
    'intrinsic':[(col.pyr,k)for col in c.moe_cortex.columns for k in ('theta','theta_base','ip_gain','met_gain','r_ip','m_gate','m_baseline','energy','ado_i')],
    'membrane':[(col.pyr,k)for col in c.moe_cortex.columns for k in ('v_s','v_d','v_a','refr','ca')],
    'mesh':[(c.moe_cortex.synaptic_mesh,'population_state')]}
 return d
def capture(p):
 z=[]
 for obj,k in p:
  v=getattr(obj,k)
  if isinstance(v,torch.Tensor):assert torch.isfinite(v).all();z.append(v.detach().clone())
  else:assert v is None or isinstance(v,(bool,int,float));assert v is None or np.isfinite(v);z.append(v)
 return z
def assign(p,z):
 assert len(p)==len(z)
 for (obj,k),v in zip(p,z):
  w=getattr(obj,k)
  if isinstance(v,torch.Tensor):
   assert isinstance(w,torch.Tensor)and w.shape==v.shape and w.dtype==v.dtype;w.copy_(v)
  else:assert type(w)is type(v);setattr(obj,k,v)
def same(a,b):
 return torch.equal(a,b)if isinstance(a,torch.Tensor)else a==b
def run(seed,assets,prior):
 mode="hard";assert seed==4103 and prior["gate"]and prior["B_gate"]
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p16-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   c.life.cfg.language_full_window=True;c.life.cfg.validate_controls();assert c.life.cfg.ticks_per_token==4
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
    A=p4.Credit(c.spiking_language_loop,'compensated');panels={'initial':r.panel(c,scope,rows,ah,'joint',seed,'initial')};lessons=[]
    def exact(x,y):return json.loads(json.dumps(x,allow_nan=False))==y
    assert exact(panels['initial'],prior['panels']['initial'])
    for rnd in range(1,9):
     for s in p2.schedule(at,rnd):
      z=p4.train(c,scope,rows,s,seed,A,rnd);assert exact(z,prior['lessons'][len(lessons)]);lessons.append(z)
     if rnd in (2,4,8):
      name='A'+str(rnd);panels[name]=r.panel(c,scope,rows,ah,'joint',seed,name);assert exact(panels[name],prior['panels'][name])
    assert all(x['exact']for x in panels['A8']['rows'])
    l=c.spiking_language_loop;ps=paths(c);av={k:capture(v)for k,v in ps.items()};a_owner=p2.owner(c)
    panels['B0']=r.panel(c,scope,rows,bh,'joint',seed,'B0');assert exact(panels['B0'],prior['panels']['B0'])
    credit=p4.Credit(l,'compensated');credit.bank=dict(A.bank)
    b_lessons=[]
    for rnd in range(1,3):
     for s in p2.schedule(bt,rnd):
      z=p4.train(c,scope,rows,s,seed,credit,8+rnd);assert exact(z,prior['B_lessons'][len(b_lessons)]);b_lessons.append(z)
    panels['A_after_B2']=r.panel(c,scope,rows,ah,'joint',seed,'A_after_B2');panels['B2']=r.panel(c,scope,rows,bh,'joint',seed,'B2')
    assert all(exact(panels[k],prior['panels'][k])for k in ('A_after_B2','B2'))
    wb=l.w_projector.detach().clone();b_owner=p2.owner(c);b_rng=p2.rng();bv={k:capture(v)for k,v in ps.items()}
    assert a_owner!=b_owner
    assert all(all(x is y and k==q for (x,k),(y,q)in zip(v,paths(c)[n]))for n,v in ps.items())
    changed={k:sum(not same(x,y)for x,y in zip(av[k],bv[k]))for k in ps};print('changed field counts',changed,flush=True)
    checks={}
    clocks=(c.chemistry.tick,c.moe_cortex.global_clock_tick,c.chemistry.phase)
    for name in tuple(ps)+('all',):
     groups=tuple(ps)if name=='all'else(name,)
     assert p2.owner(c)==b_owner and p2.rng()==b_rng
     try:
      for g in groups:assign(ps[g],av[g])
      assert (c.chemistry.tick,c.moe_cortex.global_clock_tick,c.chemistry.phase)==clocks and torch.equal(l.w_projector,wb)
      panels[name+'_A']=r.panel(c,scope,rows,ah,'joint',seed,name+'_A')
      panels[name+'_B']=r.panel(c,scope,rows,bh,'joint',seed,name+'_B')
     finally:
      for g in groups:assign(ps[g],bv[g])
      assert p2.owner(c)==b_owner and p2.rng()==b_rng and torch.equal(l.w_projector,wb)
     checks[name]=True
    return dict(seed=seed,mode=mode,verified_prior=True,restored_B=checks,changed_counts=changed,panels=panels,lessons=lessons,B_lessons=b_lessons,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(4103,),required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,json.loads(a.prior.read_text()));a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,p2.hf(a.out),flush=True)
