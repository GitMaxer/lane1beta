"""Prospective actual A→B retention on one native owner, no forced EOS/target.

Two independent synthetic source-attested HKB fixtures define distinct lexical
lessons; no external source cue transport is used in this experiment, to
isolate actual physical phase projection. Only if A acquisition qualifies do
we continue to B; otherwise preserve no-go and do not claim retention.
"""
import argparse,json,random,time
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.integrated import IntegrationConfig
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,design,GenerationCase,run_native_generation_probe,TokenizedDialogPair
from .projection import scoped

SEEDS=(11261,11273)
OLD={'amber':'amber','ivory':'ivory','indigo':'indigo','circle':'circle','triangle':'triangle','square':'square'}
NEW={'amber':'silver','ivory':'yellow','indigo':'purple','circle':'diamond','triangle':'star','square':'oval','Module':'Parcel','module':'parcel','badge':'seal','copper':'granite','marble':'wool','velvet':'wheat'}

def req(ok,msg):
 if not ok:raise RuntimeError(msg)

def cohort(seed,second=False):
 rows,_,info=design(seed)
 if second:
  rows=[dict(r,key='B-'+r['key'],prompt=r['prompt'],answer=NEW[r['answer']])for r in rows]
  for r in rows:
   for a,b in NEW.items():r['prompt']=r['prompt'].replace(a,b)
 else:rows=[dict(r,key='A-'+r['key'])for r in rows]
 return rows,info

def run(seed,assets,out,mode):
 req(seed in SEEDS and mode in ('stock','phase_split','shared_half','source_sham'),'predeclared fresh seed/mode')
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'BPE pin')
 A,pa=cohort(seed);B,pb=cohort(seed+10000,True);core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=IntegrationConfig(language_full_window=True),cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);receipt=[];result=dict(seed=seed,mode=mode,source_A=pa,source_B=pb,source_cue=False,stage={},native_only=True,release_permitted=False);start=time.monotonic()
 def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
 try:
  core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap);result['pristine']=pin
  for r in (*A,*B):
   t=core.encode_text(r['answer']);q=core.encode_text(r['prompt']);req(len(t)==1 and t[0]not in q,'hidden one-token teacher')
  req(len({tuple(core.encode_text(r['prompt']))for r in (*A,*B)})==36,'distinct actual BPE sources')
  req(not {core.encode_text(r['answer'])[0]for r in A}&{core.encode_text(r['answer'])[0]for r in B},'disjoint lexical answer inventory')
  def evaluate(rows):return run_native_generation_probe(core,[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],))for r in rows],max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
  def teach(rows,offset):
   training=[r for r in rows if r['split']=='train'];dose=[]
   for wave in range(3):
    rng=np.random.default_rng(seed+offset+wave+500);schedule=[training[i]for i in rng.permutation(len(training))]+[training[i]for i in rng.permutation(len(training))];pairs=[TokenizedDialogPair('blue18-observed-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
    t=int(core.chemistry.tick);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+offset+1,training_modules=('spiking','hippocampus','dendritic','onset'));dose.append(dict(ticks=int(core.chemistry.tick)-t,W_path=float(r['spiking_readout_applied_delta_norm_sum'])))
   return dose
  with scoped(mode,seed+291,receipt):
   result['stage']['pristine_A']=evaluate(A);result['stage']['pristine_B']=evaluate(B);save();result['stage']['A_dose']=teach(A,0);a=evaluate(A);result['stage']['post_A']=a;result['stage']['pre_B']=evaluate(B)
   correct={r['case_id']for r in a['rows']if r['completed_correct']};train={r['key']for r in A if r['split']=='train'};admitted=len(correct)>=12 and train<=correct;result['A_gate']=dict(qualified=admitted,n=len(correct),all_train=train<=correct,threshold=12);save()
   if admitted:
    result['stage']['B_dose']=teach(B,3);ra=evaluate(A);rb=evaluate(B);result['stage']['post_AB_A']=ra;result['stage']['post_AB_B']=rb;after={r['case_id']for r in ra['rows']if r['completed_correct']};bcorrect={r['case_id']for r in rb['rows']if r['completed_correct']};result['retention']=dict(old_correct=len(correct),same_old_correct=len(correct&after),new_B_correct=len(bcorrect),eligible=len(correct&after)==len(correct)and len(bcorrect)>=12)
   else:result['retention']=dict(status='not tested: A acquisition gate refused')
  result.update(status='complete',elapsed=time.monotonic()-start,projection_observations=receipt);save()
 except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e),projection_observations=receipt);save();raise
 finally:core.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--mode',choices=('stock','phase_split','shared_half','source_sham'),required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.mode)
