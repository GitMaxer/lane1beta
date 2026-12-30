"""One stock hidden direct owner; actual task-clause decoder contrast read-only."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
from run_badge_transfer_v2 import direct_rows
from task_clause import Scope
SEED=3563;EOS=50256;ARMS=('stock','content','sham')
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,arm,emit,guard):
 pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);out={}
 with nr.ExternalEvaluationBackupCache()as cache:
  for r in rows:
   guard();want=list(r['response_ids'])+[EOS];ref=GenerationCase(r['key'],r['ref'],r['prompt'],(r['response'],));ge=[]
   with core.evaluation_context(external_backup_cache=cache):
    with Scope(core,r['prompt'].encode(),arm,ge.append).scope(),rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(r['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=tick,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-tick,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'exact acquired owner restore')
   exact=raw['decision_ids']==want and raw['learned_eos']and raw['eventless_decisions']==0 and raw['observed_output'].strip()==r['response'];row=dict(stage='panel',tag=tag,arm=arm,key=r['key'],ref=r['ref'],comma=','in r['prompt'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=pin,W_after=w);emit(row);out[r['key']]=row
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();parent=Path(__file__).resolve().parent.parent;pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha((parent/k).read_bytes())==v for k,v in pins.items()),'frozen exact source/native seams')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);rows=direct_rows(core);train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']=='heldout'];require(len(train)==len(held)==16,'fixed direct named hidden source inventory');prior=nr.digest(core);priorW=nr.data_sha256(core.spiking_language_loop.w_projector)
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,cases=rows,pins=pins,owner=prior,W=priorW,arms=ARMS))
   base=panel(core,held,ids,nr,observe,GenerationCase,score_raw,'pre','stock',emit,guard)
   for wave in (1,2,3):
    schedule=[train[(i*5+wave*3+7*j)%16]for j in range(2)for i in range(16)];scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
    with rn.a2917.observe_training(core,Flat,'stock',schedule,wave,emit,nr,guard):t=rn.ar.train(core,Pair,schedule,wave,scope,emit,guard)
    require(t['physical_ticks']==320,'actual native dose')
   pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);emit(dict(stage='trained',owner=pin,W=w,tick=tick))
   for arm in ARMS:
    out=panel(core,held,ids,nr,observe,GenerationCase,score_raw,'post',arm,emit,guard);require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'same once-acquired owner');emit(dict(stage='arm_terminal',arm=arm,exact=sum(z['exact']for z in out.values()),comma_exact=sum(z['exact']for z in out.values()if z['comma']),first_eventful=sum(z['ranks'][0]['eventful']for z in out.values()),qualified_contrasts=sum(any(k['stage']=='decoder_task_clause' for k in z['geometry'])for z in out.values()),owner=pin,W=w,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',owner=pin,W=w,train_ticks=tick,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
