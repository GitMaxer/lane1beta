"""Fresh independent CPU cohort for position-specific mesh vector encoder plasticity."""
import argparse, collections, inspect, json, linecache, math, textwrap, types, traceback, time, hashlib
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.trainer_handoff import runtime_source_sha256
from probe import clock, sha, PIN
from layout import raw
import frequency_credit as fc
import role_credit as rc
import lane_run as lr
import position_run as pr
from drift_run import state
from role_scope import RoleScope
from source_lane import Lane
from actual import probe
from run import NAMES, HIST

CORPUS={
 301:("copper","winter blue lantern",("Amina","Mateo","Linh","Pavel","Nia"),("the bridge opens","the river is calm")),
 302:("garden path","quiet garden path",("Hana","Omar","Rosa","Jun","Ivo"),("the train arrives","the station is lit")),
 303:("copper","winter blue lantern",("Leila","Tomas","Mei","Elias","Sana"),("the forest is still","the lantern glows")),
 304:("garden path","quiet garden path",("Nadia","Kenji","Miro","Ana","Bilal"),("the museum closes","the courtyard is empty")),
}
MODES=("stock","content_only","eos_only","freeze","count_matched","norm_matched")
def edit(f, replacements, label, extra=None):
 s=textwrap.dedent(inspect.getsource(f))
 for old,new in replacements:
  assert s.count(old)==1,(label,old,s.count(old))
  s=s.replace(old,new)
 ns=dict(f.__globals__,**(extra or {}))
 fn="<independent-"+label+">"
 linecache.cache[fn]=(len(s),None,s.splitlines(True),fn)
 exec(compile(s,fn,'exec'),ns)
 return ns[f.__name__]

def fresh_cases_and_prompts(c,seed):
 words=CORPUS[seed][:2];v=c._id_to_token_raw;cases=[]
 for word in words:
  ids=list(c.encode_text(word));assert ids and c.eos_token_id not in ids
  b=raw(v,ids);assert b==(' '+word).encode(),(word,b,ids)
  cases.append(dict(word=word,canonical=ids,alternative=ids,bytes_hex=b.hex()))
 lengths=[len(x['alternative']) for x in cases]
 actual_shared=cases[0]['alternative'][-1]==cases[1]['alternative'][-1]
 print("fresh corpus",seed,words,lengths,"same_suffix",actual_shared,flush=True)
 return cases,['emit ordered literal '+word for word in words]

def fresh_base(a,seed,scaled=True,return_core=True):
 f=edit(fc.run,[
  ("prior=json.loads((a.dir/f'qualified_{seed}_raw_shared_suffix.json').read_text())['result'];cases=prior['cases'];prompts=['emit direction '+s['word'] if seed==180 else 'emit ordered literal '+s['word'] for s in cases]",""),
  ("o,c=setup(a,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id","o,c=setup(a,seed);cases,prompts=fresh_cases_and_prompts(c,seed);h=c.life.hippo.episodic;l=c.spiking_language_loop;v=c._id_to_token_raw;es=c.eos_token_id")
 ],"fresh-lexical",dict(fresh_cases_and_prompts=fresh_cases_and_prompts))
 assert scaled
 return f(a,seed,scaled,return_core)

def fresh_setup(a,seed):
 # Faithful new acquisition, with no inherited raw checkpoint requirement.
 NAMES[seed]=CORPUS[seed][2];HIST[seed]=CORPUS[seed][3]
 f=edit(rc.setup,[
  ("arc=json.loads((a.role_prior/f'role_{seed}.json').read_text())['result'];assert same(base,arc['base'])","arc=None;anchor,B=capture(o,c,base,seed)"),
  (";assert same(data[-1],arc['owners'][i])",""),
  (" and clock(c)==arc['training_ticks']",""),
  ("return o,c,base,arc,hf,owners,data,positions,clock(c)-start","return o,c,base,arc,hf,owners,data,positions,clock(c)-start,anchor,B"),
  ("out=a.dir;a.dir=a.prior","out=a.dir"),
 ],"fresh-role-bank",dict(base_run=fresh_base,capture=pr.capture))
 return f(a,seed)

def with_cap():
 lr.query_one=edit(lr.query_one,[("max_tokens=3,expected=expected","max_tokens=8,expected=expected")],"uniform-decode-cap")

class Gate:
 def __init__(self,mode,stock=None,content=None):
  self.mode=mode;self.rec=[];self.actual=[];self.pending=None;self.norm_goal=None;self.count_goal=None;self.total=None;self.slots=None
  if mode in ('count_matched','norm_matched'):
   self.total=len(stock['training']['encoder_applied']);self.count_goal=sum(z['actual_delta_norm']>0 for z in content['training']['encoder_applied']);self.norm_goal=sum(z['actual_delta_norm'] for z in content['training']['encoder_applied'])
   self.slots=set(math.floor((j+.5)*self.total/self.count_goal) for j in range(self.count_goal)) if self.count_goal else set()
   assert len(self.slots)==self.count_goal and all(0<=i<self.total for i in self.slots)
 def project(self,U,onset,target,eos,alpha,tick):
  assert U.ndim==2 and torch.is_floating_point(U) and torch.isfinite(U).all() and math.isfinite(alpha)
  i=len(self.rec);norm=float(U.double().norm());proposed=abs(alpha)*norm;factor=0.
  if self.mode=='stock' or self.mode=='eos_only' and target==eos or self.mode=='content_only' and target!=eos:factor=1.
  elif self.mode=='count_matched':factor=float(i in self.slots)
  elif self.mode=='norm_matched':
   left=max(0.,self.norm_goal-sum(x['actual_delta_norm'] for x in self.actual));nleft=max(1,self.total-i)
   factor=min(1.,left/nleft/proposed) if proposed>0 else 0.
  y=U if factor==1. else U*factor if factor>0 else torch.zeros_like(U)
  self.rec.append(dict(i=i,tick=tick,mode=self.mode,onset=bool(onset),target=int(target),eos=int(eos),raw_norm=norm,direction_norm=float(y.double().norm()),writer_multiplier=alpha,scale=factor,admitted=factor>0))
  return y
 def measure(self,before,after,tick):
  r=self.rec[-1];assert r['tick']==tick and r['i']==len(self.actual)
  norm=float((after-before).norm());b=sha(before);a=sha(after)
  if not r['admitted']:assert norm==0 and a==b
  self.actual.append(dict(i=r['i'],tick=tick,actual_delta_norm=norm,before_sha=b,after_sha=a))
 def budget(self):
  return dict(reference_stock_events=self.total,reference_content_actual_count=self.count_goal,reference_content_actual_path_norm=self.norm_goal,phase_blind_slots=sorted(self.slots) if self.slots is not None else None,actual_count=sum(z['actual_delta_norm']>0 for z in self.actual),actual_path_norm=sum(z['actual_delta_norm'] for z in self.actual))

def train_arm(o,c,hf,owners,data,base,gate,waves=4):
 l=c.spiking_language_loop;h=c.life.hippo.episodic;idx=RoleScope(c,h,hf,owners);lane=Lane(c,'factor');old_components=lane.install();old_token=l._learn_token
 def project(U,onset,target,alpha):
  return gate.project(U,bool(onset),int(target),int(c.eos_token_id),float(alpha),clock(c))
 def measure(before,after):
  return gate.measure(before,after,clock(c))
 f=old_token.__func__;s=textwrap.dedent(inspect.getsource(f));needle='mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)';assert s.count(needle)==1
 indent=next(v for v in s.splitlines() if needle in v).split(needle)[0]
 s=s.replace(needle,needle+'\n'+indent+'if not freeze_representation:mesh_vector_encoder_update=independent_project(mesh_vector_encoder_update,cortical_out.language_onset,target_token,self.learning_rate*0.1*mod)')
 needle='mesh_vector_encoder_applied_delta_norm = float(';assert s.count(needle)==1;indent=next(v for v in s.splitlines() if needle in v).split(needle)[0]
 s=s.replace(needle,'independent_measure(mesh_vector_encoder_before,self.mesh_vector_encoder)\n'+indent+needle)
 ns=dict(f.__globals__,independent_project=project,independent_measure=measure);ns['_update_projector']=lambda *args,**kw:sl._update_projector(*args,**kw);exec(compile(s,'<independent-single-native-writer>','exec'),ns);l._learn_token=types.MethodType(ns[f.__name__],l)
 native=[]
 f=edit(rc.training,[
  ("assert len(prior)==6","assert len(prior)==sum(len(x['alternative'])+1 for x in base['cases'])"),
  ("pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd","independent_lane.observe(independent_idx,r['source'],hist,clock(c)+1);assert independent_lane.frame is not None;pair=TokenizedDialogPair('role-credit-'+str(j),c.encode_text(r['source']),r['targets'][:-1]);l.learn=learn;sl._update_projector=upd"),
  ("n=len(updates);r=old(co,target,*args,**kw)","n=len(updates);r=old(co,target,*args,**kw);independent_native.append(dict(wave=state['wave'],i=state['i'],pos=state['pos'],target=y,tick=clock(c),loss_status=r.get('loss_status'),temporal_delta=r.get('temporal_encoder_applied_delta_norm'),mesh_encoder_delta=r.get('mesh_vector_encoder_applied_delta_norm'),mesh_delta=r.get('mesh_update_norm'),projector_delta=r.get('readout_applied_delta_norm'),router_rows=r.get('router_rows_updated')))")
 ],"protected-native-credit",dict(independent_lane=lane,independent_idx=idx,independent_native=native))
 try:r=f(o,c,hf,data,base,'protected',waves)
 finally:c._language_token_components=old_components;l._learn_token=old_token
 assert len(gate.rec)==len(gate.actual)==len(r['updates'])==sum(z['sll'] for z in r['lessons'])
 scored=[x for x in native if x['loss_status']=='scored'];assert len(scored)==len(gate.actual)
 assert all(x['tick']==y['tick'] and abs(x['actual_delta_norm']-y['mesh_encoder_delta'])<1e-7 for x,y in zip(gate.actual,scored))
 assert all(x['target']==y['target'] and x['onset']==(y['pos']==0) for x,y in zip(gate.rec,scored))
 r.update(encoder_directions=gate.rec,encoder_applied=gate.actual,native_learning=native,lane_observations=lane.observations,lane_physical=lane.records,budget=gate.budget())
 return r

def run(a):
 seed=a.seed;mode=a.mode;with_cap();gate=Gate(mode,*[json.loads((a.dir/f'fresh_{seed}_{m}.json').read_text())['result'] for m in ('stock','content_only')] if mode in ('count_matched','norm_matched') else [])
 o,c,base,_,hf,owners,data,positions,writer_ticks,anchor,B=fresh_setup(a,seed)
 qualified=all(x['complete'] for x in base['free'])
 # Record qualification before any new role SLL intervention; never filter by result.
 pre=state(c);pre_file=a.dir/f'pre_{seed}_{mode}.json'
 pre_file.write_text(json.dumps(dict(seed=seed,mode=mode,qualified=qualified,old_free=[dict(source=q['source'],history=q['history'],decisions=q['decisions'],complete=q['complete']) for q in base['free']],pre=pre),ensure_ascii=False,allow_nan=False)+'\n')
 print('qualified',seed,mode,qualified,[q['complete'] for q in base['free']],flush=True)
 l=c.spiking_language_loop;old_encoder=l.mesh_vector_encoder.detach().clone()
 before=lr.panel(o,c,hf,owners,data,positions,base,seed,['off','factor'],'before')
 assert state(c)==pre,"before panel failed rollback of native state fingerprints"
 begin=clock(c);t=train_arm(o,c,hf,owners,data,base,gate);tr_ticks=clock(c)-begin;post=state(c);assert post['owners_sha']==pre['owners_sha'] and post['vocab_sha']==pre['vocab_sha']
 drift=(l.mesh_vector_encoder-old_encoder).double();aold=torch.tensor(anchor['anchor_population'],dtype=torch.float64)
 anchor_drift=dict(actual_matrix_delta=float(drift.norm()),old_population_map_relative=float((aold@drift).norm())/max(1e-12,float((aold@old_encoder.double()).norm())))
 after=lr.panel(o,c,hf,owners,data,positions,base,seed,['off','factor'],'after')
 controls=[]
 for x in base['cases']:
  for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
   controls.append(probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=8))
 assert state(c)==post,"after probes failed rollback of native state fingerprints"
 return dict(seed=seed,mode=mode,qualified=qualified,base=base,owners=data,before=before,after=after,controls=controls,training=t,anchor=anchor,anchor_drift=anchor_drift,pre_state=pre,post_state=post,training_ticks=clock(c),physical_ticks=base['physical_ticks']+writer_ticks+tr_ticks+sum(q['ticks'] for q in before+after+controls+anchor['rows']),sll=int(l.total_updates),verified_owners=len(owners),public_calls=base['public_calls']+len(before)+len(after)+len(controls),teacher_calls=base['teacher_calls']+len(anchor['rows']),writer_ticks=writer_ticks,role_training_ticks=tr_ticks)

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,choices=tuple(CORPUS),required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.monotonic();a.assets=a.assets.resolve();a.dir=a.dir.resolve()
 try:r=run(a)
 except Exception:
  (a.dir/f'failed_{a.seed}_{a.mode}.txt').write_text(traceback.format_exc());raise
 doc=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),torch_version=torch.__version__,elapsed_seconds=time.monotonic()-start,result=r)
 f=a.dir/f'fresh_{a.seed}_{a.mode}.json';f.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('FINISHED',a.seed,a.mode,r['qualified'],r['physical_ticks'],r['training']['budget'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
