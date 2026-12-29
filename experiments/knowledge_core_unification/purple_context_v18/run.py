"""Native recovery attribution and committed-turn diagnostic."""
import argparse,importlib.util,json,random,tempfile,shutil,time,sys
from pathlib import Path
from probe import observe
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
def native(c,scope,rows,s,seed,mode):
 target=p2.truth(c,seed,s)[1];start=int(c.chemistry.tick)
 route=r.PhaseRoute(c,scope,rows,s,'joint')
 before=p2.owner(c);w=p2.sha(c.spiking_language_loop.w_projector);u=int(c.spiking_language_loop.total_updates)
 with route.active(),observe(c,mode,p2.hook,p2.sha) as (groups,physical):
  g=c.pure_neural_generate_response(s['event'].prompt,max_tokens=2,use_ngrams=False,enable_multi_hop=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0 if mode=='stock' else 1,release_adaptation=False)
 end=int(c.chemistry.tick);z=route.receipt(start,end)
 assert not z['learn'] and len(physical)==sum(v['ticks']for group in groups for v in group)
 # Scout/preparation ticks are real whole-call work but not token windows.
 token_ticks={int(frame[0]) for q in z['reads'] for frame in q['frames']}
 outside=[frame for frame in route.frames if int(frame[0]) not in token_ticks]
 assert len(token_ticks)==len(physical) and len(physical)+len(outside)==z['ticks']
 assert len(groups)==len(z['reads'])
 assert p2.sha(c.spiking_language_loop.w_projector)==w and int(c.spiking_language_loop.total_updates)==u
 dec=g['selected_decoder_decision_token_ids'];em=g['selected_surface_token_ids'];ledger=[v for v in g['token_evidence_trace']if v['decision'].get('committed')]
 assert len(ledger)==len(dec) and all(t['learned_vocabulary_count']==50257 for t in ledger)
 eos=g['generation_finish_reason']=='learned_eos';events=bool(ledger) and all(t['mesh_event_available']for t in ledger)
 extra=sum(len(q)-1 for q in groups);extra_ticks=sum(v['ticks']for q in groups for v in q[1:])
 assert g['mesh_recovery']['extra_windows_used']==extra and g['mesh_recovery']['extra_ticks_used']==extra_ticks
 exact=em==[target] and dec==[target,c.eos_token_id] and eos and events
 return dict(key=s['event'].source_id,mode=mode,exact=exact,first=bool(dec)and dec[0]==target,eventful=events,eos=eos,decisions=dec,reads=z['reads'],groups=groups,outside=outside,ticks=z['ticks'],extra=extra,extra_ticks=extra_ticks,before=before,after=p2.owner(c))

def assay(c,scope,rows,ah,bh,seed,stage):
 owner=p2.owner(c);rng=p2.rng();ticks=int(c.chemistry.tick)
 assert len(ah)==4 and len(bh)==2
 singles={};chains={}
 with p2.ExternalEvaluationBackupCache()as ca:
  for mode in ('stock','first_only','cap1'):
   singles[mode]=[]
   for s in ah+bh:
    with c.evaluation_context(strict_content=True,external_backup_cache=ca):
     singles[mode].append(native(c,scope,rows,s,seed,mode))
    print(stage,'single',mode,s['event'].source_id,singles[mode][-1]['exact'],singles[mode][-1]['ticks'],flush=True)
    assert p2.owner(c)==owner and p2.rng()==rng and int(c.chemistry.tick)==ticks
  for i,s in enumerate((ah[0],ah[2])):
   chains[str(i)]={}
   for arm in ('stock','first_only','cap1','all_cap1'):
    modes=('cap1',)*3 if arm=='all_cap1'else('stock',arm,'stock')
    with c.evaluation_context(strict_content=True,external_backup_cache=ca):
     entry=p2.owner(c)
     steps=[native(c,scope,rows,x,seed,m)for x,m in zip((s,bh[i],s),modes)]
     assert steps[0]['before']==entry, 'inner evaluation entry differs'
     assert all(a['after']==b['before']for a,b in zip(steps,steps[1:])), 'interturn owner discontinuity'
     assert int(c.chemistry.tick)-ticks==sum(z['ticks']for z in steps)
    assert p2.owner(c)==owner and p2.rng()==rng and int(c.chemistry.tick)==ticks
    chains[str(i)][arm]=steps
    print(stage,'chain',i,arm,[z['exact']for z in steps],[z['ticks']for z in steps],flush=True)
 print(stage,'singles',[(m,sum(x['exact']for x in q[:4]),sum(x['ticks']for x in q))for m,q in singles.items()],flush=True)
 print(stage,'chains',[(i,m,[x['exact']for x in q],sum(x['ticks']for x in q))for i,arms in chains.items()for m,q in arms.items()],flush=True)
 return dict(singles=singles,chains=chains,restored=True)
def run(seed,assets,prior):
 mode="hard";assert seed==4103 and prior["gate"]and prior["B_gate"]
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p18-')as tmp:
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
    l=c.spiking_language_loop;wa=l.w_projector.detach().clone();physical_A=c.life.export_tick_snapshot(c);a_owner=p2.owner(c)
    results={"A8":assay(c,scope,rows,ah,bh,seed,"A8")}
    assert p2.owner(c)==a_owner
    panels['B0']=r.panel(c,scope,rows,bh,'joint',seed,'B0');assert exact(panels['B0'],prior['panels']['B0'])
    credit=p4.Credit(l,'compensated');credit.bank=dict(A.bank)
    b_lessons=[]
    for rnd in range(1,3):
     for s in p2.schedule(bt,rnd):
      z=p4.train(c,scope,rows,s,seed,credit,8+rnd);assert exact(z,prior['B_lessons'][len(b_lessons)]);b_lessons.append(z)
    panels['A_after_B2']=r.panel(c,scope,rows,ah,'joint',seed,'A_after_B2');panels['B2']=r.panel(c,scope,rows,bh,'joint',seed,'B2')
    assert all(exact(panels[k],prior['panels'][k])for k in ('A_after_B2','B2'))
    b_owner=p2.owner(c)
    results["B2"]=assay(c,scope,rows,ah,bh,seed,"B2")
    assert p2.owner(c)==b_owner
    return dict(seed=seed,verified_prior=True,panels=panels,lessons=lessons,B_lessons=b_lessons,assays=results,wall=time.monotonic()-start)
   finally:scope.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(4103,),required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,json.loads(a.prior.read_text()));a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,p2.hf(a.out),flush=True)
