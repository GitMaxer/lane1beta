#!/usr/bin/env python3
"""Prospective small actual donor↔reusable kernel parity; exposed seed only.
This is not a new efficacy test. Source/teacher panel and chart parameters
unmodified; no V21 property native actuation, no logits or output override.
"""
from __future__ import annotations
import argparse,contextlib,hashlib,json,pickle,random,resource,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from native_hmce_core_v23 import PinnedNative,Kernel,Policy,need,sha,canon,DONOR
from run_source_chart_v20 import scoped as chart_scope
import panel_hidden_4057 as ph
from source_chart_v20 import Chart
SEED=4057
MODES=('source_cue','factorized_adaptive')
PH_SHA='0068d00606facae1b71cb5dd027ac8e06bc3acede040d76c67f8e844c8550856'
EOS=50256

def rng_digest(torch):return sha(pickle.dumps((random.getstate(),np.random.get_state()),protocol=5)+torch.get_rng_state().numpy().tobytes())
def cap_nr(rt,core,gate,chart=None):
 return dict(owner=rt.nr.digest(core),W=rt.nr.data_sha256(core.spiking_language_loop.w_projector),clock=int(core.chemistry.tick),row_sha=gate.row_digest(),chart=None if chart is None else chart.digest(),rng=rng_digest(rt.torch))
def plan():
 need(sha(Path(ph.__file__).read_bytes())==PH_SHA and ph.SEED==SEED,'exact exposed prior source corpus, not independent efficacy');S,A,truth=ph.inventory()
 train=[r for r in A if r['split']=='train'];checks=[]
 for st in ph.STAGES:
  # Fixed first opposing role pair of each existing stratum (both roles).
  rs=[r for r in A if r['stratum']==st and r['group']==0 and r['orientation']==0];need(len(rs)==2,'fixed role pair from each stratum');checks.extend(rs)
 checks.extend(r for r in A if r['split']=='negative');need(len(train)==8 and len(checks)==10,'fixed 8 teacher /10 checks')
 return S,A,[r['key']for r in train],[r['key']for r in checks]

@contextlib.contextmanager
def old_scopes(rt,core,S,mode,emit):
 g=rt.g11;gate=g.Gate(core,S,'keyed',emit,capacity=32,key_fn=rt.source.source_key,parse_fn=rt.source.literal)
 with contextlib.ExitStack()as stack:
  charts={}
  if mode=='factorized_adaptive':
   charts=stack.enter_context(chart_scope(SimpleNamespace(g11=g,ARMS=g.ARMS),rt.source,None))
   # Initial roster preconstructed exactly like V23, before pristine state.
   from source_chart_v20 import source_chart_keys
   charts[mode]=Chart(source_chart_keys(S,rt.source.source_key),mode)
  @contextlib.contextmanager
  def read(_):
   with rt.nr.ExternalEvaluationBackupCache()as cache,core.evaluation_context(external_backup_cache=cache),gate.scope(),g.source_scope(core,gate,S,mode,emit,False):yield core
  @contextlib.contextmanager
  def train(ids):
   with gate.scope(ids),g.source_scope(core,gate,S,mode,emit,True):yield core
  yield SimpleNamespace(read=read,train=train,gate=gate,charts=charts)

@contextlib.contextmanager
def kernel_scopes(rt,core,S,mode,emit):
 # The callback streams original nested donor receipts, not wrapper metadata.
 with Kernel(rt,core,S,Policy(enabled=True,source_mode=mode,experimental=mode in ('factorized_adaptive',)),emit=lambda r:emit(r['receipt']) if r['receipt']['stage'].startswith('v23_')is False else None)as k:
  yield SimpleNamespace(read=k.read,train=k.train,gate=k.gate,charts=k._charts)

def actual_panel(rt,core,scope,x,ids,tag,mode,guard):
 guard();before=cap_nr(rt,core,scope.gate,scope.charts.get(mode));want=list(x['response_ids'])+[EOS]if x['response']is not None else[]
 ref=rt.GenerationCase(x['key'],x['key'],x['prompt'],(x['response'] or 'diagnostic-only',))
 with scope.read(x['key']):
  with rt.g11.rn.cap.observe_source(core,'stock')as events,rt.observe(core,want,ids,1)as(ranks,receipts):
   gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
  end=int(core.chemistry.tick);check=rt.nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before['clock'],end_tick=end,max_tokens=2,recovery=1,release=True)
  raw=rt.score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before['clock'],max_tokens=2,expected_vocab_count=50257);raw.update(check)
 after=cap_nr(rt,core,scope.gate,scope.charts.get(mode));need(before==after,'exact current native read-only owner/W/clock/row/chart/RNG')
 exact=raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==x['response'] if x['response']is not None else None
 return dict(stage='parity_panel',tag=tag,source=x['key'],expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,owner_after=after)

def run(a,emit):
 S,A,teachers,checks=plan();rt=PinnedNative(a.repo,a.assets);g=rt.g11;torch=rt.torch;torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();need(g.rn.ar.available()>=3145728,'bounded small parity owner start')
 def guard():need(time.monotonic()-start<2100 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g.rn.ar.available()>=1572864,'bounded disposable small parity scope')
 core=rt.Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);rt.nr.check_vocab(core,ids)
  rows=g.rn.ar.freeze(core,A);by={r['key']:r for r in rows};train=[by[k]for k in teachers];query=[by[k]for k in checks]
  need(all(not(set(r['prompt_ids'])&set(ph.BADGE_IDS))for r in rows),'hidden badge not in actual prompt');need(all(len(r['response_ids'])==1 and r['response_ids'][0]==ph.BADGE_IDS[ph.BADGES.index(r['response'])]for r in rows if r['response']is not None),'exact actual hidden teacher singleton')
  witnesses=[]
  for s in S:
   tok,wit=rt.source.source_bpe(core,s);witnesses.append(dict(source=s.source_id,prompt_ids=list(tok),source_witness=wit))
  snapshot=core.export_runtime_state();snapsha=rt.nr.data_sha256(snapshot);owner=rt.nr.digest(core);W=rt.nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);rng0=rng_digest(torch);ts=torch.get_rng_state().clone();ps=random.getstate();ns=np.random.get_state()
  need(tick==0 and len(core.dendritic_plateau_readout.w_ca3_attractors)==0,'same pristine owner')
  def restore():
   core.load_runtime_state(snapshot,remove_missing_attributes=True);torch.set_rng_state(ts);random.setstate(ps);np.random.set_state(ns)
   need(rt.nr.digest(core)==owner and rt.nr.data_sha256(snapshot)==snapsha and rt.nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick and rng_digest(torch)==rng0,'exact original same owner and RNG')
  emit(dict(stage='start',protocol='V23_small_actual_parity_exposed4057',seed=SEED,runtime=rt.runtime_sha,owner=owner,W=W,rng=rng0,schedule=teachers,checks=checks,modes=MODES,cases=rows,source_witnesses=witnesses,truth_teacher_only=True))
  for mode in MODES:
   reference=None
   for impl,scope_factory in (('old',old_scopes),('kernel_v23',kernel_scopes)):
    guard();restore();observed=[];all_components=[]
    def log(r):
     observed.append(r);emit(dict(stage='nested',mode=mode,implementation=impl,receipt=r))
    with scope_factory(rt,core,S,mode,log)as scope:
     for x in query:
      z=actual_panel(rt,core,scope,x,ids,'pre',mode,guard);all_components.append(z);emit(dict(z,mode=mode,implementation=impl))
     psco=g.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with scope.train(teachers),g.rn.a2917.observe_training(core,rt.Flat,'stock',train,1,log,rt.nr,guard):t=g.rn.ar.train(core,rt.Pair,train,1,psco,log,guard)
     need(t['physical_ticks']==80 and len(psco.rows)==16,'fixed 8 native teacher lessons /80 physical ticks')
     for x in query:
      z=actual_panel(rt,core,scope,x,ids,'post',mode,guard);all_components.append(z);emit(dict(z,mode=mode,implementation=impl))
     terminal=cap_nr(rt,core,scope.gate,scope.charts.get(mode));bank=core.dendritic_plateau_readout
     final=dict(terminal=terminal,rows=[sorted(map(repr,r))for r in scope.gate.rows],poles=[g.rn.cap.tensor(q)for q in bank.w_ca3_attractors],trace_statuses=[bank.episode_trace_status(i)for i in range(len(scope.gate.rows))],training=t)
     emit(dict(stage='arm_terminal',mode=mode,implementation=impl,**final))
    comparison=dict(components=all_components,nested=observed,final=final)
    if impl=='old':reference=comparison
    else:
     # Strict actual tensor/physical/teacher/route/score/all owner parity,
     # not just matching learned answer strings.
     need(reference is not None and comparison==reference,'actual packaged kernel vs exact old donor parity failed (retain raw, no retry)')
     emit(dict(stage='same_mode_parity',mode=mode,panels=len(all_components),nested=len(observed),exact=True,owner=terminal['owner'],W=terminal['W'],chart=terminal['chart']))
    restore();emit(dict(stage='restored',mode=mode,implementation=impl,owner=owner,W=W,rng=rng0,clock=tick))
  emit(dict(stage='terminal',status='COMPLETE_ACTUAL_PARITY',modes=MODES,parity=True,free_panels=80,train_lessons=32,train_ticks=320,same_pristine=rt.nr.digest(core)==owner,independent_efficacy=False,release_permitted=False))
 finally:core.close();rt.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 if a.verify_only:
  rt=PinnedNative(a.repo,a.assets);S,A,train,checks=plan();from native_hmce_core_v23 import SourceInventory;SourceInventory(S,rt,Policy(enabled=True,source_mode='factorized_adaptive',experimental=True));rt.close();print(json.dumps(dict(owner_allocated=False,seed=SEED,train=train,checks=checks,modes=MODES,teacher_plan_only=True),sort_keys=True));return
 need(a.out is not None,'fresh explicit raw path')
 n=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal n
   l=canon(r)+b'\n';n+=len(l);need(n<=512*1024**2,'bounded raw receipts');f.write(l.decode());f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,reason=str(e),release_permitted=False));raise
if __name__=='__main__':main()
