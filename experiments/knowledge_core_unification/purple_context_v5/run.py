"""Purple P05: independent source-only common relational proposal + native local credit."""
import argparse,contextlib,hashlib,importlib.util,json,random,tempfile,shutil,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
p4path=HERE.parent/'purple_context_v4'/'run.py'
spec=importlib.util.spec_from_file_location('purple_p04_native',p4path);p4=importlib.util.module_from_spec(spec);spec.loader.exec_module(p4)
r=p4.r;p2=p4.p2
sys.path.insert(0,str(HERE/'deps'))
import panel as shared
import proposal as prop
assert hashlib.sha256(Path(shared.__file__).read_bytes()).hexdigest()=='8641267dd15b7b846b5bd8e813f33a40bfcc3d39c49272d5281f36d8578c0988'
assert hashlib.sha256(Path(prop.__file__).read_bytes()).hexdigest()=='93b2a5d20a6b7cdb1ab20f32d176bec59403c6286def39618bb8555b52017848'
SEEDS=(4071,4073);MODES=('stock','projection','compensated')
BASE=r.PhaseRoute
class SharedRoute(BASE):
 @contextlib.contextmanager
 def active(self):
  c=self.c;s=self.s;decl=s['event'];q0=s['q'];res0=s['residual'];observed={};live={};old_compute=c.compute_stimulus_vec64;old_prepare=c._prepare_language_query
  sc=prop.SourceScope(c,decl,s['receipt'],s['partner'],s['query_registry'],s['fact_registry'],s['ids'],p2._GPT2_BYTE_DECODER,s['declared'])
  def observe(ids,*a,**kw):
   v=old_compute(ids,*a,**kw)
   if tuple(ids)==tuple(s['ids']):observed['actual_q']=v;observed['ids']=tuple(ids)
   return v
  def prepare(prompt,q_raw,*a,**kw):
   assert prompt.strip()==decl.prompt and observed.get('actual_q')is q_raw and tuple(s['ids'])==observed['ids']
   clause=sc.capture_clause(c,observed['ids'],q_raw);assert clause is not None
   p=sc.propose(c,clause,q_raw,qualification='source_only')
   assert p is not None and not p.authority and not p.execution_permitted and sc.validate_current(c,p)
   assert torch.equal(p.anchor64,q0)
   s['q']=p.anchor64;s['residual']=p.context_residual64
   z=old_prepare(prompt,q_raw,*a,**kw)
   sc.bind_selected(c,p,z[0]);live['p']=p;return z
  try:
   with p2.hook(c,'compute_stimulus_vec64',observe),p2.hook(c,'_prepare_language_query',prepare):
    with super().active():
     native=c._language_token_components
     def checked(*a,**kw):
      assert live.get('p')is not None and sc.resolve_selected(c,a[0])is live['p']
      return native(*a,**kw)
     with p2.hook(c,'_language_token_components',checked):yield self
  finally:
   s['q']=q0;s['residual']=res0;sc.close()

def source(c,q,registry,factreg,declared):
 ids=list(c.encode_text(q.prompt));cue=shared.cue_receipt(q,p2.LiteralOccurrence);a=q.context
 context=p2.LiteralOccurrence(shared.SCOPE,q.source_id,q.revision,q.source_id+':context:'+str(a.start),q.raw,a.start,a.end,a.role,'place',a.literal)
 registry.add(cue);registry.add(context)
 sc=prop.SourceScope(c,q,cue,context,registry,factreg,ids,p2._GPT2_BYTE_DECODER,declared)
 try:
  actual=c.compute_stimulus_vec64(ids);cl=sc.capture_clause(c,ids,actual);p=sc.propose(c,cl,actual,qualification='source_only')
  assert p is not None and p.slot_status=='NOT_REQUESTED' and p.slot_permit is None and not p.authority
  return dict(event=q,ids=ids,receipt=cue,partner=context,q=p.anchor64.detach().clone(),residual=p.context_residual64.detach().clone(),content=list(c.clause_content_ids(ids)),query_registry=registry,fact_registry=factreg,declared=declared)
 finally:sc.close()

def cases():
 queries=shared.source_panel();d={q.source_id:q for q in queries};selected=[]
 for i in range(4):
  for j in (0,1):
   selected.extend((d[f'train-{j}-{i}-giver-0'],d[f'held-{j}-{i}-giver']))
 assert len(selected)==16
 return selected,d
def metrics_panel(c,scope,rows,xs,seed,name):
 results=[];read={}
 with p2.ExternalEvaluationBackupCache()as ca:
  for s in xs:
   z,x=r.run_call(c,scope,rows,s,'joint',seed,False,cache=ca);results.append(z);read[s['event'].source_id]=x
 contrasts=[]
 for i in range(4):
  a,b=[read.get(f'held-{j}-{i}-giver')for j in (0,1)]
  if a is not None and b is not None:contrasts.append(float(F.cosine_similarity(a,b,dim=0)))
 print(seed,name,'exact',sum(x['exact']for x in results),'first',sum(x['first']for x in results),'eventful',sum(x['eventful']for x in results),'early_eos',sum(bool(x['decisions'])and x['decisions'][0]==c.eos_token_id for x in results),flush=True)
 return dict(rows=results,context_cosines=contrasts)
def run(seed,assets,mode,window,smoke=False):
 assert p2.runtime_source_sha256()==p2.RUNTIME
 for k,v in p2.PUBLIC.items():assert p2.hf(assets/'data/gpt2'/k)==v
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 start=time.monotonic();window_stats={'train':[],'free':[]}
 with tempfile.TemporaryDirectory(prefix='purple-p05-')as tmp:
  root=Path(tmp);dst=root/'data/gpt2';dst.mkdir(parents=True)
  for n in p2.PUBLIC:shutil.copyfile(assets/'data/gpt2'/n,dst/n)
  c=p2.Flat(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=True)
  try:
   c.spiking_language_loop.ensure_tokens(list(range(50257)));c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False;c.apical_feedback_enabled=False
   cfg=c.life.cfg;assert not cfg.language_full_window;cfg.language_full_window=window!='adaptive';cfg.validate_controls()
   rec=int(window=='recover')
   window_stats.update(full=cfg.language_full_window,recovery_cap=rec,ticks_per_token=cfg.ticks_per_token)
   ot=c.train_wave_with_neuromodulator_reward;og=c.pure_neural_generate_response
   def train_native(*a,**kw):
    assert kw.get('mesh_recovery_extra_windows',0)==0;kw['mesh_recovery_extra_windows']=rec
    z=ot(*a,**kw);window_stats['train'].append(dict(extra=int(z.get('spiking_recovery_extra_windows',0)),recovered=int(z.get('spiking_recovered_tokens',0)),updates=int(z['spiking_token_updates'])));return z
   def eval_native(*a,**kw):
    assert kw.get('mesh_recovery_extra_windows',0)==0;kw['mesh_recovery_extra_windows']=rec
    z=og(*a,**kw);d=z['mesh_recovery'];window_stats['free'].append(dict(extra=int(d['extra_windows_used']),extra_ticks=int(d['extra_ticks_used'])));return z
   c.train_wave_with_neuromodulator_reward=train_native;c.pure_neural_generate_response=eval_native
   qs,declared=cases()
   # Cue geometry sees no facts or teacher ledger. Empty fact registry satisfies
   # the SourceScope contract but source_only never queries its fact qualifier.
   reg=p2.Registry();factreg=prop.FactSlotRegistry(p2.Registry());src=[source(c,q,reg,factreg,declared)for q in qs]
   # Separate independent teacher ledger (not an argument to SourceScope).
   teachers=shared.teacher_inventory(qs,shared.observed_facts())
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
    for s in src:
     row=next(x for x in rows if x.receipt.key==s['receipt'].key)
     assert np.array_equal(row.query,s['q'].numpy()),s['event'].source_id
    at=[s for s in src if s['event'].source_id in {f'train-{j}-{i}-giver-0'for i in (0,1)for j in (0,1)}]
    ah=[s for s in src if s['event'].source_id in {f'held-{j}-{i}-giver'for i in (0,1)for j in (0,1)}]
    bt=[s for s in src if s['event'].source_id in {'train-0-2-giver-0','train-1-3-giver-0'}]
    bh=[s for s in src if s['event'].source_id in {'held-0-2-giver','held-1-3-giver'}]
    credit=p4.Credit(c.spiking_language_loop,mode)
    with p2.hook(p2,'truth',truth),p2.hook(r,'PhaseRoute',SharedRoute):
     if smoke:
      z=p4.train(c,scope,rows,at[0],seed,credit,1);print('SMOKE',z['updates'],z['ticks'],flush=True)
      return dict(smoke=True,train=z,panel=metrics_panel(c,scope,rows,ah[:1],seed,'smoke'))
     panels={'initial':metrics_panel(c,scope,rows,ah,seed,mode+':initial')};lessons=[]
     for rnd in range(1,5):
      for s in p2.schedule(at,rnd):
       z=p4.train(c,scope,rows,s,seed,credit,rnd);lessons.append(z)
       if len(lessons)in (1,2,4):name='L'+str(len(lessons));panels[name]=metrics_panel(c,scope,rows,ah,seed,mode+':'+name)
      print(seed,mode,window,'round',rnd,'updates',sum(x['updates']for x in lessons),'bank',len(credit.bank),flush=True)
      if rnd==2:panels['A2']=metrics_panel(c,scope,rows,ah,seed,mode+':A2')
     panels['A4']=metrics_panel(c,scope,rows,ah,seed,mode+':A4')
     gate=not any(x['exact']for x in panels['initial']['rows'])and all(x['eventful']for x in panels['initial']['rows'])and all(x['exact']for x in panels['A4']['rows'])
     b_lessons=[]
     if gate:
      panels['B0']=metrics_panel(c,scope,rows,bh,seed,mode+':B0')
      for rnd in range(1,3):
       for s in p2.schedule(bt,rnd):b_lessons.append(p4.train(c,scope,rows,s,seed,credit,4+rnd))
      panels['A_after_B']=metrics_panel(c,scope,rows,ah,seed,mode+':A_after_B');panels['B2']=metrics_panel(c,scope,rows,bh,seed,mode+':B2')
    neg=[]
    for q in [q for q in declared.values()if q.split=='negative']:
     s=q.cue;a=q.context
     cue=p2.LiteralOccurrence(shared.SCOPE,q.source_id,q.revision,q.source_id+':cue:'+str(s.start),q.raw,s.start,s.end,s.role,'person',s.literal)
     ctx=p2.LiteralOccurrence(shared.SCOPE,q.source_id,q.revision,q.source_id+':context:'+str(a.start),q.raw,a.start,a.end,a.role,'place',a.literal);reg.add(cue);reg.add(ctx)
     ids=list(c.encode_text(q.prompt));ss=prop.SourceScope(c,q,cue,ctx,reg,factreg,ids,p2._GPT2_BYTE_DECODER,declared)
     try:
      x=c.compute_stimulus_vec64(ids);p=ss.propose(c,ss.capture_clause(c,ids,x),x,qualification='source_only')
      if q.source_status!='witnessed'or q.operation!='partner':assert p is None;neg.append('source_refused')
      else:assert p is not None and not p.authority and p.slot_permit is None;neg.append('candidate_only_not_fact')
     finally:ss.close()
    return dict(seed=seed,mode=mode,window=window,window_stats=window_stats,gate=gate,panels=panels,lessons=lessons,B_lessons=b_lessons,negative=neg,credit=credit.records,source_only_bank=True,wall=time.monotonic()-start)
   finally:scope.close();factreg.close()
  finally:c.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--window',choices=('adaptive','full','recover'),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 assert not a.out.exists()
 d=run(a.seed,a.assets,a.mode,a.window,a.smoke);a.out.write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n');print('FINISHED',a.seed,a.mode,p2.hf(a.out),flush=True)
