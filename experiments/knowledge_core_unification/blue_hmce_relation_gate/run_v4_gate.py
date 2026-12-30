"""Actual native V4 B phase relation-gated acquisition; no output steering."""
import argparse,contextlib,functools,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
from source_panel import Source
import crossed_panel as v4
from relation_gate import Gate
SEED=3433;ARMS=('stock','keyed','route_sham');EOS=50256
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw_key(s):return v4.relation_key(s.raw)
def wrap(s,split):return Source(s.source_id,s.revision,s.raw,split,s.phase,s.template)
def inventory(core):
 train=[x for x in v4.inventory('B')if x.split in ('fit','cal')]
 known=v4.relation_eval('B');unknown=[x for x in v4.inventory('B')if x.split=='heldout'][:4]+[x for x in v4.inventory('B')if x.split=='heldout'][-4:]
 representative=[]
 for g in range(4):representative.extend([x for x in train if x.group==g][::6][:4])
 sources=[wrap(x,'train')for x in train]+[wrap(x,'heldout')for x in known['known_relation_new_source']+known['novel_relation_combination']+tuple(unknown)]
 meta={x.source_id:dict(category='train',group=x.group,source_split=x.split)for x in train}
 for k,xx in known.items():
  for x in xx:meta[x.source_id]=dict(category=k,group=x.group,source_split=x.split)
 for x in unknown:meta[x.source_id]=dict(category='unknown_ref_geometry',group=x.group,source_split=x.split)
 rows=[]
 for s in sources:
  ids=tuple(core.encode_text(s.prompt));category=meta[s.source_id]['category']
  response=None if category=='unknown_ref_geometry'else v4.required_response(s.raw)
  out=tuple(core.encode_text(response))if response is not None else()
  req(ids and EOS not in ids and (response is None or len(out)==1 and core.decode_tokens(list(out)).strip()==response),'single teacher BPE')
  if response is not None:req(response.encode()not in s.raw,'B badge absent from raw evidence')
  rows.append(dict(key=s.source_id,prompt=s.prompt,prompt_ids=ids,response=response,response_ids=out,split=s.split,phase='B',template=s.template,raw_sha=s.digest,**meta[s.source_id]))
 req(len(train)==96 and len(representative)==16 and len({s.raw for s in sources})==len(sources),'exact source inventories')
 rep={x.source_id for x in representative};return sources,rows,[r for r in rows if r['split']=='train'],[r for r in rows if r['key']in rep or r['split']!='train']
@contextlib.contextmanager
def source_scope(core,sources,gate,emit,training):
 lookup={s.prompt:s for s in sources};old=core._prepare_language_query
 @functools.wraps(old)
 def prepare(prompt,q_raw,*args,**kw):
  s=lookup.get(prompt);req(s is not None and prompt.encode()==s.raw and (not training or s.split=='train'),'actual exact V4 source')
  from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
  ids=list(core.encode_text(prompt));pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids];req(b''.join(pieces)==b' '+s.raw,'exact actual V4 BPE')
  f=v4.parse(s.raw);req(f is not None,'source grammar')
  ev=dict(stage='hmce_begin',source=s.source_id,split=s.split,train=training,raw_sha=s.digest,prompt_ids=ids,grammar_parsed=True,relation_key=repr(raw_key(s)))
  gate.source_event(ev);emit(ev)
  try:
   z=old(prompt,q_raw,*args,**kw);return z
  finally:
   e=dict(stage='hmce_selected',source=s.source_id);gate.source_event(e);emit(e)
 with rn.ar.hook(core,'_prepare_language_query',prepare):yield
def panel(core,rs,ids,nr,observe,GenerationCase,score_raw,tag,gate,sources,emit,guard):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);side=gate.row_digest()
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rs:
   guard();before=int(core.chemistry.tick);want=list(x['response_ids'])+[EOS]if x['response']is not None else[]
   ref=GenerationCase(x['key'],x['key'],x['prompt'],(x['response']or'diagnostic-only',))
   with core.evaluation_context(external_backup_cache=cache):
    # Gate telemetry independently logged; exact stock observer records all native reads.
    with gate.scope(),source_scope(core,sources,gate,emit,False),rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True)
    raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before and gate.row_digest()==side,'exact free native+sidecar rollback')
   exact=(raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==x['response'])if want else None
   row=dict(stage='panel',tag=tag,key=x['key'],split=x['split'],category=x['category'],expected=want if want else None,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,owner_after=pin,W_after=w,sidecar_after=side)
   emit(row);out[x['key']]=row
 return out
def summary(out):
 d={}
 for z in out.values():d.setdefault(z['category'],[]).append(z)
 return {k:dict(n=len(v),exact=sum(z['exact']is True for z in v),first_correct=sum(z['expected'] is not None and z['ranks'][0]['eventful']and z['ranks'][0]['winner']==z['expected'][0]for z in v),eventful=sum(z['ranks'][0]['eventful']for z in v),ticks=sum(z['actual']['physical_ticks']for z in v))for k,v in d.items()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('V4_SOURCE_PINS.json').read_text());req(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen crossed/gate source pins')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():req(time.monotonic()-start<5400 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  sources,rows,train,evalrs=inventory(core);snap=core.export_runtime_state();owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr);req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==0,'same pristine owner restore')
  with a.out.open('x')as file:
   def emit(r):
    file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,owner=owner,W=W,cases=rows,arms=ARMS,pins=pins,eval_inventory=[r['key']for r in evalrs]))
   for arm in ARMS:
    guard();restore();log=lambda r:emit(dict(r,arm=arm));gate=Gate(core,sources,arm,log,capacity=128,key_fn=raw_key,parse_fn=v4.parse)
    log(dict(stage='arm_start',owner=owner,clock=0));before=panel(core,evalrs,ids,nr,observe,GenerationCase,score_raw,'pre',gate,sources,log,guard)
    for wave in (1,2,3):
     groups=[[r for r in train if r['group']==g][(wave-1)*8:wave*8]for g in range(4)]
     schedule=[g[i]for i in range(8)for g in groups];req(len(schedule)==32 and all(r['split']=='train'for r in schedule),'balanced fixed crossed source order')
     scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with gate.scope([r['key']for r in schedule]),source_scope(core,sources,gate,log,True),rn.a2917.observe_training(core,Flat,'stock',schedule,wave,log,nr,guard):
      t=rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
     req(t['physical_ticks']==320,'actual native wave clock')
    post=panel(core,evalrs,ids,nr,observe,GenerationCase,score_raw,'post',gate,sources,log,guard)
    log(dict(stage='arm_terminal',status='COMPLETE',pre=summary(before),post=summary(post),rows=len(gate.rows),sidecar=gate.row_digest(),owner=nr.digest(core),clock=int(core.chemistry.tick)))
    restore();log(dict(stage='arm_restored',owner=nr.digest(core),clock=0))
   emit(dict(stage='terminal',status='COMPLETE',owner=nr.digest(core),wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
