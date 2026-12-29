"""Prospective independent replication of protected continual acquisition."""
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
SEEDS=tuple(SOURCE);MODES=('hard','dose')
def run(seed,assets,mode):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p08-')as tmp:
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
    A=p4.Credit(c.spiking_language_loop,'compensated');panels={'initial':r.panel(c,scope,rows,ah,'joint',seed,mode+':initial')};lessons=[]
    for rnd in range(1,9):
     for s in p2.schedule(at,rnd):lessons.append(p4.train(c,scope,rows,s,seed,A,rnd))
     if rnd in (2,4,8):panels['A'+str(rnd)]=r.panel(c,scope,rows,ah,'joint',seed,mode+':A'+str(rnd))
    gate=not any(x['exact']for x in panels['initial']['rows'])and all(x['eventful']for x in panels['initial']['rows'])and all(x['exact']for x in panels['A8']['rows'])
    b_lessons=[];b_gate=False
    if gate:
     panels['B0']=r.panel(c,scope,rows,bh,'joint',seed,mode+':B0')
     b_gate=all(x['eventful']and not x['exact']for x in panels['B0']['rows'])
     if b_gate:
      credit=p4.Credit(c.spiking_language_loop,'compensated' if mode=='hard' else 'dose');credit.bank=dict(A.bank)
      for rnd in range(1,9):
       for s in p2.schedule(bt,rnd):b_lessons.append(p4.train(c,scope,rows,s,seed,credit,8+rnd))
       if rnd in (2,4,8):
        panels['A_after_B'+str(rnd)]=r.panel(c,scope,rows,ah,'joint',seed,mode+':A_after_B'+str(rnd));panels['B'+str(rnd)]=r.panel(c,scope,rows,bh,'joint',seed,mode+':B'+str(rnd))
    return dict(seed=seed,mode=mode,gate=gate,B_gate=b_gate,panels=panels,lessons=lessons,B_lessons=b_lessons,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
