"""Actual keyed native owner, read-only causal selected-row address evidence."""
import argparse,contextlib,functools,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import torch,math
import run_native as rn
from source_panel import Source
from relation_gate import Gate
import crossed_panel as cross
import run_v4_gate as g2
from address_provenance import AddressProvenance
SEED=3543;EOS=50256;ARMS=('native','telemetry','apical','wrong_route_apical')
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def key(s):
 f=cross.parse(s.raw);k=cross.relation_key(s.raw);require(f is not None and k is not None,'literal ref-only source');return (k,f.query_marker.text(s.raw),'badge')
class WitnessDiagnostics(AddressProvenance):
 """Extra read-only abstention receipt. Does not change frozen v1 decisions."""
 def prepare_result(self,result):
  q,poles,*_=result;old=self.selected
  out=super().prepare_result(result)
  self.emit(dict(stage='provenance_prepare_diagnostic',source_sha=self.source_sha,selected_row=None if old is None else old[1],pole_count=len(poles),actual_q_sha=sha(q.detach().cpu().contiguous().numpy().tobytes()),prepared_exact_witness=self.prepared is not None,selected_object_is_q=bool(old is not None and old[0] is q)))
  return out
 def apical(self,original,q):
  row=self.valid();score=None;threshold=None
  if not self.enabled:reason='apical_optout'
  elif not self.active_token:reason='actual_token_query_not_exact_prepared'
  elif row is None:reason='selected_address_stale_or_missing'
  elif not bool(getattr(self.core,'apical_feedback_enabled',False)):reason='native_apical_disabled'
  elif q.dtype!=self.ro.w_ca3_attractors.dtype or q.device!=self.ro.w_ca3_attractors.device or q.shape!=self.prepared.shape or not bool(torch.isfinite(q).all()):reason='actual_syntax_query_invalid'
  else:
   norm=torch.nn.functional.normalize(q.detach().float(),dim=0);score=float((self.ro.w_ca3_attractors[row:row+1]@norm)[0]);threshold=float(self.ro.apical_min_resonance);reason='eligible_native_threshold'if math.isfinite(score)and math.isfinite(threshold)and score>=threshold+1e-6 else'native_threshold_refused'
  self.emit(dict(stage='apical_policy_diagnostic',source_sha=self.source_sha,active_token=bool(self.active_token),row=row,score=score,threshold=threshold,reason=reason,syntax_query_sha=sha(q.detach().cpu().contiguous().numpy().tobytes())))
  return super().apical(original,q)
class PairGate(Gate):
 def __init__(self,*args,wrong_keys,**kw):super().__init__(*args,**kw);self.wrong_keys=wrong_keys;self.read_sham=False
 def key(self,s):
  k=self.key_fn(s);return self.wrong_keys[k]if self.read_sham else k

def inventory(core):
 ss=[];pairs={};wrong={};rows=[]
 for pi,(left,right) in enumerate(((0,1),(2,3))):
  for query in (0,1):
   pair=f'{pi}-{query}';ks=[]
   for group in (left,right):
    bits=(0,0,0,query,0,0,0);base=cross.source(group,bits,'B');held=cross.source(group,(0,1,0,query,0,0,0),'B')
    k0=None
    for split,s in [('train',base),('heldout',held)]:
     z=Source(s.source_id,0,s.raw,split,'B',s.template);k=key(z);out=cross.required_response(s.raw);require(out.encode()not in s.raw,'arbitrary hidden badge absent');ids=tuple(core.encode_text(z.prompt));t=tuple(core.encode_text(out));require(len(t)==1 and core.decode_tokens(list(t)).strip()==out,'exact single hidden native BPE')
     if split=='train':k0=k;ks.append(k)
     else:require(k==k0,'new literal template same relation and query address')
     ss.append(z);rows.append(dict(key=z.source_id,prompt=z.prompt,prompt_ids=ids,response=out,response_ids=t,split=split,phase='B',template=z.template,raw_sha=z.digest,pair=pair,group=group,source_key=repr(k)))
   require(len(ks)==2 and ks[0]!=ks[1],'distinct literal ref keys');wrong[ks[0]]=ks[1];wrong[ks[1]]=ks[0]
   r=[x for x in rows if x['pair']==pair and x['split']=='train'];require(len(r)==2 and r[0]['response_ids']!=r[1]['response_ids'],'actual hidden different labels evaluation not route input')
 train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout'];require(len(train)==len(held)==8 and len({r['prompt_ids']for r in rows})==16,'fixed declared paired inventory');return ss,rows,train,wrong
@contextlib.contextmanager
def passive(core,emit):
 ro=core.dendritic_plateau_readout;cx=core._language_apical_context;rs=ro.resolve_episode_pole
 @functools.wraps(cx)
 def observed(q):
  x=cx(q);emit(dict(stage='apical_returned',query_sha=sha(q.detach().cpu().contiguous().numpy().tobytes()),row=None if x is None else x.get('pole_idx'),resonance=None if x is None else x.get('resonance'),trace_status=None if x is None else x.get('trace_status')));return x
 @functools.wraps(rs)
 def resolved(q):
  i,r=rs(q);emit(dict(stage='apical_resolver',query_sha=sha(q.detach().cpu().contiguous().numpy().tobytes()),row=i,resonance=r));return i,r
 with rn.ar.hook(core,'_language_apical_context',observed),rn.ar.hook(ro,'resolve_episode_pole',resolved):yield

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,arm,gate,ss,emit,guard):
 out={};pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=gate.row_digest();gate.read_sham=arm=='wrong_route_apical'
 try:
  with nr.ExternalEvaluationBackupCache()as cache:
   for r in rows:
    guard();want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],r['pair'],r['prompt'],(r['response'],));ev=[];ap=[]
    def g(z):ev.append(z);emit(z)
    with core.evaluation_context(external_backup_cache=cache):
     with contextlib.ExitStack()as stack:
      stack.enter_context(gate.scope());stack.enter_context(g2.source_scope(core,ss,gate,g,False));
      if arm in ('telemetry','apical','wrong_route_apical'):stack.enter_context(WitnessDiagnostics(core,r['raw_sha'],ap.append,enable_apical=arm!='telemetry').scope())
      stack.enter_context(passive(core,ap.append));events=stack.enter_context(rn.cap.observe_source(core,'stock'));ranks,receipts=stack.enter_context(observe(core,want,ids,1));gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
     end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
    require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and gate.row_digest()==side,'exact acquired owner/read-only gate restore');exact=raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==r['response'];row=dict(stage='panel',tag=tag,arm=arm,key=r['key'],pair=r['pair'],split=r['split'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,source=ev,apical=ap,owner_after=pin,W_after=w,sidecar_after=side);emit(row);out[r['key']]=row
 finally:gate.read_sham=False
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('G7B_SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen exact source/native seams')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<2400 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);ss,rows,train,wrong=inventory(core);prior=nr.digest(core);priorW=nr.data_sha256(core.spiking_language_loop.w_projector)
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   g=PairGate(core,ss,'keyed',emit,key_fn=key,parse_fn=cross.parse,wrong_keys=wrong);emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,cases=rows,pins=pins,arms=ARMS,owner=prior,W=priorW,wrong_keys=[(repr(k),repr(v))for k,v in wrong.items()]))
   base=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'pre','native',g,ss,emit,guard)
   for wave in (1,2,3):
    schedule=[train[(i*3+wave)%8]for j in range(4)for i in range(8)];scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
    with g.scope([r['key']for r in schedule]),g2.source_scope(core,ss,g,emit,True),rn.a2917.observe_training(core,Flat,'stock',schedule,wave,emit,nr,guard):t=rn.ar.train(core,Pair,schedule,wave,scope,emit,nr,guard)
    require(t['physical_ticks']==320,'actual keyed native dose')
   pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);side=g.row_digest();emit(dict(stage='trained',owner=pin,W=w,tick=tick,sidecar=side,rows=len(g.rows),actual_trace_status=[core.dendritic_plateau_readout.episode_trace_status(i)for i in range(len(g.rows))]))
   for arm in ARMS:
    out=panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'post',arm,g,ss,emit,guard);require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick and g.row_digest()==side,'exact common acquired state');emit(dict(stage='arm_terminal',arm=arm,exact=sum(z['exact']for z in out.values()),first_eventful=sum(z['ranks'][0]['eventful']for z in out.values()),owner=pin,W=w,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=tick,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
