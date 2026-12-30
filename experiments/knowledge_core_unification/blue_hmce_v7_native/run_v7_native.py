"""V7 actual native role-address + source post-cleanup candidate.
No external answer selection or generation; actual Flat full-vocab observations.
"""
import argparse,contextlib,functools,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import native_adapter as pre
from source_panel import Source
from relation_gate import Gate
import compact_v7 as v7
import crossed_v7 as cross
SEED=3479;EOS=50256;ANGLE=.25
ARMS=(('stock','stock',None),('keyed','keyed',None),('global','stock','adaptive'),('combined','keyed','adaptive'),('combined_sham','keyed','sham'),('route_sham','route_sham',None))
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def rawkey(s):return v7.gate_key(s.raw)
class CoverageGate(Gate):
 """Derange singleton train classes; held known keys have the same coverage.
 For held known-key paraphrases, read the literal key now assigned to a
 different trained source. Novel/unknown held classes retain stock fallback.
 Intentional wrong-route control, never a teacher label or external answer.
 """
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  train=[s for s in self.sources.values()if s.split=='train'];keys=[self.key_fn(s)for s in train];require(len(keys)==len(set(keys))==48,'predeclared singleton V7 query key groups');self.train_keyset=set(keys)
  if self.mode=='route_sham':
   rng=np.random.default_rng(76349);order=rng.permutation(len(train));rot=np.roll(order,1);self.sham={train[int(i)].source_id:keys[int(j)]for i,j in zip(order,rot)};require(all(self.sham[s.source_id]!=self.key_fn(s)for s in train),'complete source key derangement')
 def key(self,s):
  if self.mode!='route_sham':return self.key_fn(s)
  if s.split=='train':return self.sham[s.source_id]
  k=self.key_fn(s);return k if k in self.train_keyset else None
def inventory(core):
 ss=v7.compact_inventory('kind');train=[s for s in ss if s.split in ('fit','cal')];held=[s for s in ss if s.split=='heldout'];wrapped=[Source(s.source_id,s.revision,s.raw,'train'if s in train else'heldout','B',s.template)for s in ss];meta={s.source_id:s for s in ss};d= v7.DirectionV7(enabled=True,seed=SEED);cert=d.enroll(train);require(cert['qualified'],'independent V7 source fit/cal gate')
 rows=[]
 for s in wrapped:
  m=meta[s.source_id];t=cross.teacher(s.raw,unknown_ref=m.category=='unknown_ref_geometry');ids=tuple(core.encode_text(s.prompt));out=tuple(core.encode_text(t.response))if t.response is not None else()
  require(ids and EOS not in ids and (t.response is None or len(out)==1 and core.decode_tokens(list(out)).strip()==t.response),'exact single native target BPE')
  if t.source_span is not None:require(s.raw[t.source_span[0]:t.source_span[1]].decode()==t.response,'actual literal target span')
  rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=t.response,response_ids=out,teacher=t.__dict__,split=s.split,phase='B',category=m.category,source_split=m.split,template=s.template,raw_sha=s.digest,source_key=repr(rawkey(s))))
 tr=[r for r in rows if r['split']=='train'];hr=[r for r in rows if r['split']=='heldout'];require(len(tr)==48 and len(hr)==32 and len({r['prompt_ids']for r in rows})==80,'fixed exact inventory')
 # 16 seen: entire 2x2 orientation/query group in one mixed-state episode per pair family.
 rep=[r for i,r in enumerate(tr)if i%12>=8];require(len(rep)==16,'fixed seen representative groups')
 preheld=[r for r in hr if r['category']=='known_relation_paraphrase'];require(len(preheld)==8,'known pair free baseline')
 return wrapped,rows,tr,rep+preheld,rep+hr,d,cert
@contextlib.contextmanager
def scope(core,sources,gate,direction,transport,emit,training):
 import torch
 lookup={s.prompt:s for s in sources};active=None;old_prepare=core._prepare_language_query;old_poles=core.compute_clause_attractor_poles
 @functools.wraps(old_prepare)
 def prepare(prompt,q_raw,*args,**kw):
  nonlocal active
  require(active is None and prompt in lookup,'exact source prepare')
  s=lookup[prompt];require(prompt.encode()==s.raw and(not training or s.split=='train'),'literal source authority')
  from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
  ids=list(core.encode_text(prompt));pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids];require(b''.join(pieces)==b' '+s.raw,'exact source/BPE join')
  f=cross.parse(s.raw);require(f is not None,'V7 bounded actual grammar');dr=direction.direction(s.raw);require(dr.raw_sha==s.digest,'source-only direction receipt')
  start=dict(stage='hmce_begin',source=s.source_id,split=s.split,train=training,raw_sha=s.digest,prompt_ids=ids,grammar_parsed=True,relation_key=repr(rawkey(s)),direction_status=dr.status,direction_receipt=dr.digest,direction=None if dr.direction is None else pre.array_receipt(dr.direction),anchor_sha=list(dr.anchor_sha));gate.source_event(start);emit(start);active=dict(source=s,d=dr.direction,post=None,calls=0)
  try:
   z=old_prepare(prompt,q_raw,*args,**kw);require(active['calls']==1,'one actual native pole call');record=active['post'];
   if record is not None:require(len(z[1])==1 and torch.equal(z[0],z[1][0])and pre.array_receipt(z[0].detach().cpu().numpy())['sha256']==record['actual']['sha256'],'exact actual transported cue')
   return z
  finally:
   e=dict(stage='hmce_selected',source=s.source_id,post_transport=active['post'],indices=list(core.last_selected_ca3_pole_indices));gate.source_event(e);emit(e);active=None
 @functools.wraps(old_poles)
 def poles(prompt,*args,**kw):
  require(active is not None and prompt==active['source'].prompt,'exact selected pole provenance');p=old_poles(prompt,*args,**kw);active['calls']+=1
  if len(p)!=1 or active['d']is None or transport is None:return p
  q=p[0];require(q.dtype==torch.float32 and q.device.type=='cpu'and q.shape==(64,),'actual native q boundary');old_angle=pre.ANGLE;pre.ANGLE=ANGLE
  try:y,ctl=pre.transport(q.detach().cpu().numpy(),active['d'],transport)
  finally:pre.ANGLE=old_angle
  new=torch.from_numpy(y).to(q);active['post']=dict(base=pre.array_receipt(q.detach().cpu().numpy()),actual=pre.array_receipt(new.detach().cpu().numpy()),control=ctl,native_selected_indices=list(core.last_selected_ca3_pole_indices));return [new]
 require(getattr(core,'ca3_contrast_memory',None)is None,'no competing CA3 cue transport')
 with rn.ar.hook(core,'_prepare_language_query',prepare),rn.ar.hook(core,'compute_clause_attractor_poles',poles):yield

def panel(core,rs,ids,nr,observe,GenerationCase,score_raw,tag,gate,sources,direction,transport,emit,guard):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);side=gate.row_digest()
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rs:
   guard();before=int(core.chemistry.tick);want=list(x['response_ids'])+[EOS]if x['response']is not None else[];ref=GenerationCase(x['key'],x['key'],x['prompt'],(x['response']or'diagnostic-only',));ge=[]
   def g(r):ge.append(r);emit(r)
   with core.evaluation_context(external_backup_cache=cache):
    with gate.scope(),scope(core,sources,gate,direction,transport,g,False),rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before and gate.row_digest()==side,'exact free native and sidecar rollback')
   exact=(raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==x['response'])if want else None
   row=dict(stage='panel',tag=tag,key=x['key'],category=x['category'],split=x['split'],expected=want if want else None,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=pin,W_after=w,sidecar_after=side);emit(row);out[x['key']]=row
 return out
def summarise(out):
 d={}
 for z in out.values():d.setdefault(z['category'],[]).append(z)
 return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),first_correct=sum(z['expected']is not None and z['ranks'][0]['eventful']and z['ranks'][0]['winner']==z['expected'][0]for z in v),eventful=sum(z['ranks'][0]['eventful']for z in v),ticks=sum(z['actual']['physical_ticks']for z in v))for k,v in d.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen V7/source native seams')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<5400 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  sources,rows,train,pre_rows,post_rows,direction,cert=inventory(core);snap=core.export_runtime_state();owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr);require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==0,'same pristine owner restore')
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,owner=owner,W=W,cases=rows,arms=ARMS,pins=pins,direction_gate=cert,pre_inventory=[r['key']for r in pre_rows],post_inventory=[r['key']for r in post_rows]))
   for name,gmode,transport in ARMS:
    guard();restore();log=lambda r:emit(dict(r,arm=name));gate=CoverageGate(core,sources,gmode,log,capacity=128,key_fn=rawkey,parse_fn=cross.parse)
    log(dict(stage='arm_start',owner=owner,clock=0));before=panel(core,pre_rows,ids,nr,observe,GenerationCase,score_raw,'pre',gate,sources,direction,transport,log,guard)
    for wave in (1,2):
     schedule=[train[(i*13+7*wave)%48]for i in range(48)];require(len({r['key']for r in schedule})==48,'fixed balanced wave')
     observer=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with gate.scope([r['key']for r in schedule]),scope(core,sources,gate,direction,transport,log,True),rn.a2917.observe_training(core,Flat,'stock',schedule,wave,log,nr,guard):
      t=rn.ar.train(core,Pair,schedule,wave,observer,log,guard)
     require(t['physical_ticks']==480,'exact actual physical dose')
    after=panel(core,post_rows,ids,nr,observe,GenerationCase,score_raw,'post',gate,sources,direction,transport,log,guard)
    log(dict(stage='arm_terminal',status='COMPLETE',pre=summarise(before),post=summarise(after),rows=len(gate.rows),sidecar=gate.row_digest(),owner=nr.digest(core),clock=int(core.chemistry.tick)))
    restore();log(dict(stage='arm_restored',owner=owner,clock=0))
   emit(dict(stage='terminal',status='COMPLETE',owner=owner,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
