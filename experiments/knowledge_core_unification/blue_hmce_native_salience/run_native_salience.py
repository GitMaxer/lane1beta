"""Actual BPE/token-vector pre-temporal qualification and acute source-weight controls."""
from __future__ import annotations
import argparse,base64,contextlib,functools,hashlib,inspect,json,random,resource,textwrap,time
from pathlib import Path
import numpy as np
import run_native as rn
from native_weight_adapter import NativeWeightPlan,compile_native_weighted,stock_weights
from salience_v9 import TokenInput,Config,parse,cosine_distance
from salience_marker_v9 import MarkerSalienceV9
from typed_filter import FilterScope,source_witness,choose
SEED=3559;EOS=50256

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(a):
 x=np.ascontiguousarray(a);b=x.tobytes();return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())

def bpe(core,raw):
 from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
 ids=tuple(core.encode_text(raw.decode()));pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids);f=parse(raw);require(f is not None,'literal typed source grammar');spans=[(p.start,p.end)for e in f.participants for p in (e.identity,e.measurement)];return source_witness(raw,ids,pieces,spans)
def selections(core,src):
 p_strip=" .,!?;:'()[]{}"+chr(34)
 primary=core.clause_content_ids(list(src.ids));fallback=[t for t in src.ids if len(core.decode_token(t).strip(p_strip))>=4 and core.decode_token(t).strip(p_strip).lower()not in core.CONTENT_STOP]or list(src.ids)
 out={}
 for point,sel in [('primary',primary),('fallback',fallback)]:
  actual,record=choose(src,sel,'preserve');out[point]=(actual,record)
 return out

def capture(core,nr,ss,row,point,owner,provider,cache):
 actual,record=ss['select'][point];src=ss['src'];q0=[];old=core._transmit_temporal_vector
 @functools.wraps(old)
 def observed(q):q0.append(q.detach().cpu().contiguous().numpy().copy());return old(q)
 with core.evaluation_context(external_backup_cache=cache):
  vec=np.stack([core.get_vec64(t).detach().cpu().contiguous().numpy()for t in actual]);weights=np.asarray(stock_weights(core,actual),dtype=np.float64)
  with rn.ar.hook(core,'_transmit_temporal_vector',observed):out=core.compute_stimulus_vec64(actual)
  actual_output=pack(out.detach().cpu().contiguous().numpy())
 require(len(q0)==1 and nr.digest(core)==owner,'one actual native temporal transmit and exact no-tick rollback')
 wi=TokenInput.from_arrays(row['source_id']+'-'+point,0,src.raw,row['split'],'native_adapter',provider,owner,src.ids,src.pieces,record['actual_sites'],vec.astype(np.float32),weights,q0[0].astype(np.float32));return wi,dict(stage='token_capture',source=row['source_id'],point=point,split=row['split'],provider_sha=provider,owner_sha=owner,token_input_sha=wi.digest,filter=record,full_ids=list(src.ids),full_pieces=[q.hex()for q in src.pieces],vectors=pack(wi.vectors),stock_weights=pack(wi.weights),base_pretemporal=pack(wi.base_analog),actual_temporal_output=actual_output)

@contextlib.contextmanager
def weighted_scope(core,Flat,point_plans,mode,emit,source_sha,method_sha,filter_scope):
 """Only exact G8 delivered list gets the sealed source proposal."""
 old=core.compute_stimulus_vec64;real=Flat.compute_stimulus_vec64
 @functools.wraps(old)
 def weighted(ids):
  matches=[(p,wi,pr)for p,(wi,pr)in point_plans.items()if list(ids)==[wi.token_ids[i]for i in wi.retained]]
  if mode=='preserve_stock'or not matches or not filter_scope.active or not filter_scope.in_poles:return old(ids)
  point,wi,prop=matches[0]
  if prop.status!='bounded_source_salience':
   emit(dict(stage='native_weight_refusal',source_sha=source_sha,point=point,reason=prop.status));return old(ids)
  if len(matches)>1:
   weights0=prop.weights if mode=='fixed_marker'else prop.weight_sham
   if any(not np.array_equal(weights0,p.weights if mode=='fixed_marker'else p.weight_sham)for _,_,p in matches[1:]):emit(dict(stage='native_weight_refusal',source_sha=source_sha,point=point,reason='same_ids_ambiguous_point_policy'));return old(ids)
  actual_vec=np.stack([core.get_vec64(t).detach().cpu().contiguous().numpy()for t in ids]);require(actual_vec.astype('<f4').tobytes()==wi.vector_bytes,'actual provider/source vector changed')
  chosen=prop.weights if mode=='fixed_marker'else prop.weight_sham;expected=prop.analog if mode=='fixed_marker'else prop.weight_sham_analog;plan=NativeWeightPlan(list(ids),wi.weights,chosen,prop.digest);fn,receipt=compile_native_weighted(real,plan,method_sha);tx=core._transmit_temporal_vector;capture=[]
  @functools.wraps(tx)
  def temporal(x):capture.append(x.detach().cpu().contiguous().numpy().copy());return tx(x)
  with rn.ar.hook(core,'_transmit_temporal_vector',temporal):z=fn(core,ids)
  require(plan.consumed()and len(capture)==1 and np.max(np.abs(capture[0]-expected))<=2e-6,'actual native marker salience arithmetic and exactly one temporal transmit')
  emit(dict(stage='native_weight_applied',source_sha=source_sha,point=point,ids=list(ids),occurrence_calls=plan.calls,actual_pretemporal=pack(capture[0]),actual_transmitted=pack(z.detach().cpu().contiguous().numpy()),proposal=receipt,status=prop.status));return z
 with rn.ar.hook(core,'compute_stimulus_vec64',weighted):yield

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--protocol',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen source/native seams');require(sha(a.protocol.read_bytes())==pins['blue_hmce_research/G8C_SALIENCE_SOURCE_PROTOCOL_V2.json'],'exact prospective source cohort')
 design=json.loads(a.protocol.read_text());rows=design['rows'];require(len(rows)==72 and {r['split']for r in rows}=={'fit','cal','heldout'},'72 fully crossed independent source rows')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<2700 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  vocab=list(range(50257));core.spiking_language_loop.ensure_tokens(vocab);nr.check_vocab(core,vocab);source={}
  for r in rows:
   guard();src=bpe(core,r['raw'].encode());require(src.digest==r['raw_sha'],'actual source raw bytes');require(list(src.ids)==r['bpe']['ids'],'exact actual BPE vs pre-registered source protocol');sel=selections(core,src);source[r['source_id']]=dict(src=src,select=sel)
   for tid in src.ids:core.get_vec64(tid);core.decode_token(tid)
  owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);method_sha=sha(textwrap.dedent(inspect.getsource(Flat.compute_stimulus_vec64)).encode());provider=sha(json.dumps(dict(owner=owner,runtime=rn.ar.RUNTIME,method=method_sha),sort_keys=True).encode())
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,owner=owner,W=W,tick=tick,protocol_sha=sha(a.protocol.read_bytes()),method_sha=method_sha,provider_sha=provider,cases=rows,pins=pins,teacher_targets=0))
   models={p:MarkerSalienceV9(Config(enabled=True,seed=SEED))for p in ('primary','fallback')};inputs={}
   with nr.ExternalEvaluationBackupCache()as cache:
    for r in rows:
     guard();inputs[r['source_id']]={}
     for point in models:
      wi,receipt=capture(core,nr,source[r['source_id']],r,point,owner,provider,cache);emit(receipt);inputs[r['source_id']][point]=wi
      if r['split'] in ('fit','cal'):models[point].observe(wi)
   for point,m in models.items():emit(dict(stage='actual_vector_calibration',point=point,summary=m.fit()))
   plans={}
   for r in rows:
    p0={p:(wi,models[p].propose(wi,'fixed'))for p,wi in inputs[r['source_id']].items()};plans[r['source_id']]=p0
    for point,(wi,pr)in p0.items():emit(dict(stage='fixed_source_proposal',source=r['source_id'],point=point,status=pr.status,proposal_sha=pr.digest,actual_weights=pack(pr.weights),weight_sham=pack(pr.weight_sham),analog=pack(pr.analog),weight_sham_analog=pack(pr.weight_sham_analog),candidate_angle=pr.candidate_angle,weight_sham_angle=pr.weight_sham_angle))
   require(nr.digest(core)==owner and core.chemistry.tick==tick,'no physical ticks during actual vector calibration')
   # Fixed controls only, even if a model qualifies at pre-temporal geometry;
   # native adaptive release requires separate actual CAL threshold evidence.
   held=[r for r in rows if r['split']=='heldout'];require(len(held)==36,'complete separate held source cohort')
   for arm in ('preserve_stock','fixed_marker','weight_sham'):
    with nr.ExternalEvaluationBackupCache()as cache:
     for r in held:
      guard();key=r['source_id'];ge=[];before=int(core.chemistry.tick);ref=GenerationCase(key,str(r['group']),r['raw'],('diagnostic-only',))
      with core.evaluation_context(external_backup_cache=cache):
       fs=FilterScope(core,r['raw'].encode(),parse,'preserve',ge.append)
       with weighted_scope(core,Flat,plans[key],arm,ge.append,r['raw_sha'],method_sha,fs),fs.scope(),rn.cap.observe_source(core,'stock')as events,observe(core,[],vocab,1)as(ranks,receipts):
        gen=core.pure_neural_generate_response(r['raw'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
       end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(check)
      require(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,'exact native held owner rollback');emit(dict(stage='panel',arm=arm,key=key,axis=r['axis'],group=r['group'],actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=owner,W_after=W))
    emit(dict(stage='arm_terminal',arm=arm,owner=owner,W=W,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',owner=owner,W=W,train_ticks=0,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
