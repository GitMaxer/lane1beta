"""Native source registration state localization on actual acquired A."""
import argparse,contextlib,importlib.util,json,random,tempfile,shutil,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('purple_p07_runtime',HERE.parent/'purple_context_v7'/'run.py');p7=importlib.util.module_from_spec(spec);spec.loader.exec_module(p7)
p5=p7.p5;p2=p5.p2;p4=p5.p4;r=p5.r;shared=p5.shared;prop=p5.prop;contrast=p7.contrast_mod
MODES=('profile',);NEW={4091:'east harbor',4093:'central garden'}
def normed(x):return json.loads(json.dumps(x,allow_nan=False))
def profile(c):
 versions={};snap=c.export_runtime_state(reuse_tensors=True,versions=versions)
 # Serialize branch digests while state is current; no alias retained.
 branch={k:p2.sha(v)for k,v in snap.items()if k!='core'}
 core={k:p2.sha(v)for k,v in snap['core'].items()}
 assert all(t._version==n for t,n in versions.values())
 return dict(branch=branch,core=core,cache_n=len(c._vec64_cache),ticks=int(c.chemistry.tick),cortex_ticks=int(c.moe_cortex.global_clock_tick),updates=int(c.spiking_language_loop.total_updates))
def diff(a,b):
 assert set(a['branch'])==set(b['branch'])
 return dict(changed_branches=sorted(k for k in a['branch']if a['branch'][k]!=b['branch'][k]),changed_core_fields=sorted(k for k in set(a['core'])|set(b['core'])if a['core'].get(k)!=b['core'].get(k)),cache_added=b['cache_n']-a['cache_n'],chemistry_ticks=b['ticks']-a['ticks'],cortex_ticks=b['cortex_ticks']-a['cortex_ticks'],sll_updates=b['updates']-a['updates'])
def new_cases(seed):
 names,_=p7.FIX[seed];ctx=NEW[seed];qs=[]
 for i,n in enumerate(names[:2]):
  qs.extend((shared._query(f'train-2-{i}-giver-0',ctx,n,'giver','partner','train',0),shared._query(f'held-2-{i}-giver',ctx,n,'giver','partner','held_wrapper',2)))
 facts=[]
 for i,g in enumerate(names):
  rec=names[(i+2)%4]
  for w in (0,1):
   raw,sp=shared._assemble(((None,'At '),('context',ctx),(None,', '),('giver',g),(None,' handed a docket to '),('receiver',rec),(None,'.'))if w==0 else (('receiver',rec),(None,' received a docket from '),('giver',g),(None,' at '),('context',ctx),(None,'.')))
   facts.append(dict(id=f'new-fact-{i}-{w}',group=w,raw=raw,spans=sp))
 return qs,facts
def run(seed,assets,mode,prior):
 assert p2.runtime_source_sha256()==p2.RUNTIME and prior['gate'] and prior['contrast_mode']=='center'
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic()
 with tempfile.TemporaryDirectory(prefix='purple-p14-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   c.life.cfg.language_full_window=True;c.life.cfg.validate_controls();assert c.life.cfg.ticks_per_token==4
   qs,declared=p7.cases(seed);reg=p2.Registry();factreg=prop.FactSlotRegistry(p2.Registry());src=[p5.source(c,q,reg,factreg,declared)for q in qs]
   cat=[x for x in src if x['event'].source_id in {f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1)}];groups={}
   for t in cat:
    k=t['partner'].identity;v=contrast.unit(t['residual'][contrast.block(t['receipt'].role)])
    if k in groups:assert torch.allclose(v,groups[k],rtol=0.,atol=2e-7)
    else:groups[k]=v
   assert len(groups)==2;mu=torch.stack(list(groups.values())).mean(0);axis=contrast.unit(list(groups.values())[0]-list(groups.values())[1])
   for t in src:t['center']=mu;t['catalog']=[x['partner']for x in cat];t['contrast_mode']='center'
   teachers=p7.teachers(qs,p7.observations(seed))
   def truth(core,seed,s):
    t=teachers[s['event'].source_id];assert t['status']=='known'
    ids=list(core.encode_text(t['response']));assert len(ids)==1 and ids[0]not in s['ids'] and t['response'].encode()not in s['event'].raw
    return t['response'],ids[0]
   for s in src:truth(c,seed,s)
   ro=c.dendritic_plateau_readout;scope=p2.PilotScope(ro,reg,capacity=8);bank=p2.capture_bank(ro);assert len(bank.w_ca3_attractors)==0;rows=()
   try:
    for s in src:
     if s['event'].source_id not in {f'train-0-{i}-giver-0'for i in range(4)}:continue
     stage=scope.stage(ro,bank,rows,s['receipt'],s['q'].numpy().copy(),s['content'],[],1.)
     assert stage is not None and stage.status=='APPEND'and scope.validate_stage(ro,bank,rows,stage)
     bank,rows=stage.bank,stage.rows
    for k in p2.FIELDS:setattr(ro,k,getattr(bank,k).clone())
    assert len(rows)==4
    at=[s for s in src if s['event'].source_id in {f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1)}];ah=[s for s in src if s['event'].source_id in {f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1)}]
    credit=p4.Credit(c.spiking_language_loop,'compensated')
    with p2.hook(p2,'truth',truth),p2.hook(r,'PhaseRoute',p7.ContrastRoute):
     panels={'initial':p5.metrics_panel(c,scope,rows,ah,seed,'initial')};lessons=[]
     assert normed(panels['initial'])==prior['panels']['initial']
     for rnd in range(1,5):
      for s in p2.schedule(at,rnd):
       z=p4.train(c,scope,rows,s,seed,credit,rnd);assert normed(z)==prior['lessons'][len(lessons)];lessons.append(z)
       if len(lessons)in (1,2,4):name='L'+str(len(lessons));panels[name]=p5.metrics_panel(c,scope,rows,ah,seed,name);assert normed(panels[name])==prior['panels'][name]
      if rnd in (2,4):name='A'+str(rnd);panels[name]=p5.metrics_panel(c,scope,rows,ah,seed,name);assert normed(panels[name])==prior['panels'][name]
     assert all(x['exact']for x in panels['A4']['rows'])
     print(seed,mode,'EXACT A REPLAY',flush=True)
     nqs,nfacts=new_cases(seed);assert not set(q.source_id for q in nqs)&set(declared)
     baseline=profile(c);changes={}
     for step in ('declaration','encode','sensory','proposal'):
      if step=='declaration':declared.update({q.source_id:q for q in nqs})
      elif step=='encode':ids=[list(c.encode_text(q.prompt))for q in nqs]
      elif step=='sensory':
       for t in sorted(set(t for row in ids for t in row)):c.get_vec64(t)
      else:
       ns=[p5.source(c,q,reg,factreg,declared)for q in nqs]
       assert len(ns)==4
      now=profile(c);changes[step]=diff(baseline,now);baseline=now
      print(step,changes[step],flush=True)
      assert changes[step]['chemistry_ticks']==changes[step]['cortex_ticks']==changes[step]['sll_updates']==0
      panels['A_'+step]=p5.metrics_panel(c,scope,rows,ah,seed,'A_'+step)
      assert profile(c)==now
    return dict(seed=seed,mode=mode,verified_A_replay=True,changes=changes,panels=panels,lessons=lessons,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close();factreg.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=(4091,),required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,json.loads(a.prior.read_text()));a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
