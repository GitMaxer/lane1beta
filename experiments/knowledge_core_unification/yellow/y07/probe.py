"""Actual cue-only mechanical preflight, shared prereg seed2959; no fact trace integration."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import panel as rp
import role_native_pilot as orig
import controller as ctl
from pilot_scope import capture_bank
SEED=2959
TRAIN=('train-0-0-giver-0','train-1-0-giver-0','train-0-1-giver-0','train-1-1-giver-0')
HELD=('held-0-0-giver','held-1-0-giver','held-0-1-giver','held-1-1-giver')
MODES=('off','context','sham')
def req(x,m):
 if not x:raise RuntimeError(m)
def run(a,emit):
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None;start=time.monotonic()
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436,'bounded disposable owner')
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=rp.source_panel();facts=rp.observed_facts();truth=rp.teacher_inventory(events,facts);mapping={}
  for e in events:
   response=truth[e.source_id].get('response');p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(response))if response else()
   req(response is None or (len(out)==1 and out[0]not in p and response.encode()not in e.raw),'answer absent from actual input BPE')
   mapping[e.source_id]=dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=response,response_ids=out,split=e.split,word=response,source_role=e.cue.role,template=e.wrapper)
  emit(dict(stage='start',seed=SEED,source=orig.ar.RUNTIME,owner=nr.digest(core),cases=list(mapping.values()),declarations=[e.declare()for e in events],train=TRAIN,held=HELD,modes=MODES,execution_permitted=False))
  writer=ctl.Writer(core,events,facts);controllers={m:ctl.Controller(core,writer,m,emit)for m in MODES}
  def evaluate(keys,mode,tag):return orig.panel(core,Flat,[mapping[k]for k in keys],ids,nr,observe,GenerationCase,score_raw,tag,mode,controllers[mode],emit,guard,max_tokens=1)
  for m in MODES:evaluate(TRAIN,m,'cold')
  orig.train_wave(core,Flat,[mapping[k]for k in TRAIN],Pair,1,'context',writer,controllers['context'],emit,nr,guard)
  req(core.chemistry.tick==40 and len(writer.rows)==2,'fixed actual native training clock and two stable keys')
  emit(dict(stage='anchor',owner=nr.digest(core),bank=capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),clock=40,rows=[dict(row=i,key=r.receipt.key,trace_status=writer.ro.episode_trace_status(i))for i,r in enumerate(writer.rows)]))
  negatives=tuple(e.source_id for e in events if e.split=='negative')
  for m in MODES:evaluate(TRAIN+HELD,m,'learned');evaluate(negatives,m,'negative')
  emit(dict(stage='terminal',status='COMPLETE',owner=nr.digest(core),physical_train_ticks=40,rows=len(writer.rows),fact_trace_active=False,execution_permitted=False,release_permitted=False,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.repo=a.repo.resolve();a.assets=a.assets.resolve()
 with a.out.open('x')as f:
  def emit(r):
   line=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';req(f.tell()+len(line)<=100*1024**2,'raw evidence cap');f.write(line);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
