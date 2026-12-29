"""Native cue-only relational geometry with same stable CA3 role row."""
import argparse,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import relation_preflight as prior
import role_native_pilot as orig
import panel as rp
import relation_writer as rw
import relation_query as rq
from acquired_position_runner import available
from pilot_scope import capture_bank
from apical import Query,ANGLE,RecoveryQuery,ContinuationQuery
SEED=3137
ARMS=('shared_fact','apical_context','apical_sham','continuation_only')
def req(v,m):
 if not v:raise RuntimeError(m)
def run(a,emit):
 req(all(prior.sha(Path(m.__file__).read_bytes())==h for m,h in(prior.PINS|orig.PINS|rq.PINS|rw.PINS).items()),'exact shared helper source')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=4194304,'resource start')
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  events=rp.source_panel();facts=rp.observed_facts();rows=prior.freeze(core,events,facts);mapping={r['key']:r for r in rows};pin=nr.digest(core)
  train=[r for r in rows if r['split']=='train'];held=[r for r in rows if r['split']in ('held_wrapper','held_inverse_combo')];negative=[r for r in rows if r['split']=='negative']
  req(len(train)==24 and len(held)==16 and len(negative)==6,'exact task panel')
  emit(dict(stage='start',seed=SEED,arm=a.arm,owner=pin,source=orig.ar.RUNTIME,shared_source='85c3a62fb86fd8e985120e0de0a80045d339a35f',cases=rows,source_declaration=[e.declare()for e in events],mesh_angle=.125,apical_angle=ANGLE if a.arm.startswith('apical_')else 0.,trace_withheld=False))
  writer=rw.RelationWriter(core,events,facts)
  query=RecoveryQuery(core,writer,'fact',emit)if a.arm=='shared_fact'else ContinuationQuery(core,writer,'fact',emit)if a.arm=='continuation_only'else Query(core,writer,a.arm,emit)
  def panel(ls,tag,mode=a.arm,ctrl=query,max_tokens=2):
   return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,mode,ctrl,emit,guard,max_tokens=max_tokens)
  initial=panel(held,'stock-initial','stock',None)
  anchor,body=orig.anchor(core,rows,[e.declare()for e in events],initial,nr,SEED)
  emit(dict(stage='initial_anchor',sha256=anchor,body=body))
  req(nr.digest(core)==pin and not writer.rows and writer.fact_bank.counts()['events']==0,'pristine rollback')
  for wave in range(1,4):
   schedule=list(train);random.Random(7137+wave).shuffle(schedule);req(len({x['key']for x in schedule})==24,'fixed identical schedule')
   emit(dict(stage='wave_begin',wave=wave))
   orig.train_wave(core,Flat,schedule,Pair,wave,a.arm,writer,query,emit,nr,guard)
   req(core.chemistry.tick==240*wave,'native training clock')
  post=nr.digest(core);counts=writer.fact_bank.counts();bank=capture_bank(writer.ro).digest();side=writer._digest_rows()
  req(len(writer.rows)==8 and counts['events']==72,'actual same-role identity bank & fact slot evidence')
  result=panel(train+held,'final');bad=panel(negative,'negative',max_tokens=1)
  def auth(r):return [z for z in r['scoped']if z['stage']=='relation_selected'and z['authority']]
  for k,r in result.items():
   req(len(auth(r))==1,'actual current stable selected row')
   req(all(not z['onset_target_injected']for z in r['scoped']if z['stage']=='relation_apical'),'actual no onset target injection')
  req(all(not any(z['stage']=='relation_apical'and z['trace_status']=='unique'for z in r['scoped'])for r in bad.values()),'no negative fact read')
  for k,r in bad.items():
   if k not in ('neg-conflicting-relation','neg-missing-relation'):req(not auth(r) and not any(z['stage']=='relation_token_transport'and z['applied']for z in r['scoped']),'invalid query authority')
  req(nr.digest(core)==post and writer.fact_bank.counts()==counts and capture_bank(writer.ro).digest()==bank and writer._digest_rows()==side,'whole owner/fact bank same owner rollback')
  # Actual trace-enabled read-only comparison on same owner learned with trace withheld.
  factq=Query(core,writer,'apical_context',emit)if a.arm=='shared_fact'else RecoveryQuery(core,writer,'fact',emit)
  cross=panel(held,'apical-mode-crossover','fact',factq)
  req(nr.digest(core)==post and writer.fact_bank.counts()==counts and capture_bank(writer.ro).digest()==bank and writer._digest_rows()==side,'trace read crossover restore')
  emit(dict(stage='terminal',status='COMPLETE',arm=a.arm,seed=SEED,clock=int(core.chemistry.tick),source_rows=len(writer.rows),fact_counts=counts,global_trace=[writer.ro.episode_trace_status(i)for i in range(len(writer.rows))],exact_train=sum(result[r['key']]['exact']for r in train),exact_held=sum(result[r['key']]['exact']for r in held),apical_crossover_held=sum(x['exact']for x in cross.values()),final_owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))
 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n';written+=len(l);req(written<=750*1024**2,'evidence bound');f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
