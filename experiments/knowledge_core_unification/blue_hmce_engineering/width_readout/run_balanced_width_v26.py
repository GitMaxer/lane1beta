#!/usr/bin/env python3
"""Prospective actual fixed shape 4×512 associative-readout initializer control.
Same exposed4057 source/teacher, 2x2 nativeE/T vs balancedE/baseT × source/common.
Only E/T initialized differently; W initialized by native provider beforehand.
No external logits, output, learning freeze or claim of independent efficacy.
"""
from __future__ import annotations
import argparse,hashlib,json,math,pickle,random,resource,sys,time
from pathlib import Path
import numpy as np
import torch
from balanced_width import balanced_initializer
from readout_width_audit import sha as tensor_sha
PIN={'run_hidden.py':'9445e4c9150614febbfee48221f73c3fc77010423c5e4f05d61f420bf4b6a81e','run_g11.py':'29eed5c1659c0572453ef296c9c5a8461aaeef40d037b2e1b0729029f7247bde','source_hidden.py':'a766cb28869478bf6dc849d36bc8f3301e3955830614351fc8eeab4dd6f5f070','panel_hidden.py':'0068d00606facae1b71cb5dd027ac8e06bc3acede040d76c67f8e844c8550856','preflight-4057.json':'5b06f356913d62911b3ca04e6397e9537a52380a9aaa569a9416a7cd6d918487'}
ARMS=('native_source_cue','native_common_cue_sham','balanced_source_cue','balanced_common_cue_sham');SEED=4057

def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def rng():return sha(pickle.dumps((random.getstate(),np.random.get_state()),protocol=5)+torch.get_rng_state().numpy().tobytes())
def imports(d):
 d=d.resolve();need(all(sha((d/n).read_bytes())==v for n,v in PIN.items()),'exact exposed scale donor source and preflight');sys.path.insert(0,str(d));import run_hidden as rh
 need(Path(rh.__file__).resolve().parent==d and Path(rh.g11.__file__).resolve().parent==d,'exact imported scale donor');rh.verify_donor();need(rh.SCALE_SHAPE==(4,512)and rh.SCALE_START_FLOOR_KIB==5800000 and rh.SCALE_RSS_CAP_KIB==2600000 and rh.ph.SEED==SEED,'exact frozen shape and no lowered donor guard');return rh

def init_state(core,nr):
 loop=core.spiking_language_loop;return dict(owner=nr.digest(core),W=nr.data_sha256(loop.w_projector),W_raw=tensor_sha(loop.w_projector),clock=int(core.chemistry.tick),rng=rng(),E=tensor_sha(loop.mesh_vector_encoder),T=tensor_sha(loop.temporal_encoder),B=tensor_sha(loop.mesh_vector_encoder.reshape(-1,128,256).sum(0)))

def install_balanced(core,nr,prior):
 loop=core.spiking_language_loop;need(init_state(core,nr)==prior,'exact pristine before balanced initialization');E,T,contract=balanced_initializer();oldE=loop.mesh_vector_encoder.clone();oldT=loop.temporal_encoder.clone()
 need(contract['native512_E_SHA']==prior['E']and contract['native512_T_SHA']==prior['T']and E.shape==oldE.shape and T.shape==oldT.shape and E.dtype==oldE.dtype and T.dtype==oldT.dtype and E.device==oldE.device and T.device==oldT.device,'actual base native E/T initializer exact')
 def assign(e,t):
  with torch.no_grad():loop.mesh_vector_encoder.copy_(e);loop.temporal_encoder.copy_(t)
 assign(E,T);new=init_state(core,nr);need(new['E']==contract['balanced_E_SHA']and new['T']==contract['base_T_SHA']and new['owner']!=prior['owner']and all(new[k]==prior[k]for k in ('W','W_raw','clock','rng')),'only prospective native E/T coordinates changed')
 # Exact temporary undo and reapply proves no other owner field perturbation.
 assign(oldE,oldT);need(init_state(core,nr)==prior,'exact raw owner with E/T restored, no hidden state mutation');assign(E,T);need(init_state(core,nr)==new,'exact candidate owner after reapplying E/T')
 return new,dict(contract,exact_undo_verified=True,exact_reapply_verified=True,W_clock_RNG_preserved=True)

def physical_first(r):
 ev=r['events'];out=[x for x in ev if x['stage']in ('raw_query','selected_query','ca3_cleanup')or(x['stage']=='physical'and (x['prep']or x['position']==0))];return sha(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False).encode())

def run(a,emit):
 rh=imports(a.donor);g=rh.g11;sh=rh.sh;ph=rh.ph;S,A0,_=ph.inventory();torch0,Flat,Pair,GenerationCase,score_raw,nr,observe=g.rn.ar.source(a.repo.resolve(),a.assets.resolve());need(torch0 is torch,'exact native runtime');sh.install(g)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic();need(g.rn.ar.available()>=5800000,'unchanged stronger scale start guard')
 def guard():need(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2600000 and g.rn.ar.available()>=1572864,'unchanged stronger scale owner cap')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,512),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids);lo=core.spiking_language_loop;layout=dict(columns=core.moe_cortex.n_columns,width=core.moe_cortex.neurons_per_column,total_neurons=core.moe_cortex.total_neurons,native_input=core.moe_cortex.n_in,mesh_population=lo.mesh_population_size,mesh_vector_encoder=list(lo.mesh_vector_encoder.shape),SLL_features=lo.d_features,W_shape=list(lo.w_projector.shape),start_floor_kib=5800000,additional_RSS_cap_kib=2600000);need(layout==dict(columns=4,width=512,total_neurons=2048,native_input=64,mesh_population=512,mesh_vector_encoder=[512,256],SLL_features=516,W_shape=[516,50257],start_floor_kib=5800000,additional_RSS_cap_kib=2600000),'actual native scale interface');guard()
  A=g.rn.ar.freeze(core,A0);rows=[r for r in A if r['response']is not None];neg=[r for r in A if r['response']is None];need(len(rows)==32 and len(neg)==2 and all(not(set(r['prompt_ids'])&set(ph.BADGE_IDS))for r in A),'exact known/negative and hidden raw BPE split');need(all(len(r['response_ids'])==1 and r['response_ids'][0]==ph.BADGE_IDS[ph.BADGES.index(r['response'])]for r in rows),'exact hidden teacher labels')
  witnesses=[]
  for s in S:tok,wit=sh.source_bpe(core,s);witnesses.append(dict(source=s.source_id,prompt_ids=tok,source_witness=wit))
  base=init_state(core,nr);need(base['W']=='4564294d3fb74e1aa9e73a02fc5b770c1677dfd92883a5e0ee620c3c7363c9d9'and base['clock']==0 and len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and getattr(core,'ca3_contrast_memory',None)is None,'exact actual scale pristine W and empty native source bank');snap=core.export_runtime_state();s0=nr.data_sha256(snap);ts=torch.get_rng_state().clone();ps=random.getstate();ns=np.random.get_state()
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(ts);random.setstate(ps);np.random.set_state(ns);need(init_state(core,nr)==base and nr.data_sha256(snap)==s0,'exact original raw pristine and RNG restore')
  emit(dict(stage='start',protocol='V26_exposed4057_balanced_native_width',seed=SEED,runtime=g.rn.ar.RUNTIME,pins={m.__name__:v for m,v in g.PINS.items()},donor_pins=PIN,donor_preflight_sha=PIN['preflight-4057.json'],scale_layout=layout,arms=ARMS,cases=A,source_witnesses=witnesses,pristine=base,actual_shape=[4,512],source_authority='supplied_literal_only_no_teacher_badge',independent_replication=False))
  arms={};inits={};physical={}
  for arm in ARMS:
   guard();restore();kind,mode=arm.split('_',1);current,contract=(install_balanced(core,nr,base)if kind=='balanced'else(base,None));need(kind not in inits or current==inits[kind],'same pristine current owner across matching source/sham arms');inits[kind]=current
   log=lambda r:emit(dict(r,arm=arm,initializer=kind));log(dict(stage='initializer',actual=current,contract=contract));gate=g.Gate(core,S,'keyed',log,capacity=32,key_fn=sh.source_key,parse_fn=sh.literal)
   pre=g.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'pre',mode,gate,S,log,guard);physical[arm]={k:physical_first(r)for k,r in pre.items()};doses=[]
   try:
    for wave in (1,2,3):
     schedule=ph.schedule(A,wave);scope=g.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with gate.scope([r['key']for r in schedule]),g.source_scope(core,gate,S,mode,log,True),g.rn.a2917.observe_training(core,Flat,'stock',schedule,wave,log,nr,guard):t=g.rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
     need(t['physical_ticks']==240,'fixed actual native teacher clock');doses.append(dict(physical_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_W_applied_norm_sum=sum(float(r['w_applied'])for r in scope.rows),actual_mesh_vector_encoder_applied_norm_sum=sum(float(r['actual_applied_norm'])for r in scope.rows),actual_temporal_applied_norm_sum=sum(float(r['temporal_applied'])for r in scope.rows),actual_mesh_applied_norm_sum=sum(float(r['mesh_applied'])for r in scope.rows)))
    post=g.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'post',mode,gate,S,log,guard);unknown=rh.unknown_panel(core,neg,ids,nr,observe,GenerationCase,score_raw,mode,gate,S,log,guard);sm=rh.summarize(rows,pre,post);total=sum(d['actual_W_applied_norm_sum']for d in doses);arms[arm]=dict(summary=sm,total_W_path=total,initial=current,final=init_state(core,nr));ro=core.dendritic_plateau_readout
    log(dict(stage='arm_terminal',status='COMPLETE',summary=sm,doses=doses,total_W_path=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],row_poles=[g.rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],final=arms[arm]['final'],unknown=[dict(key=k,actual=r['actual']['decision_ids'],learned_eos=r['actual']['learned_eos'])for k,r in unknown.items()]))
   finally:restore();log(dict(stage='arm_restored',actual=base))
  held=('pair_only','grammar_only','both');dose={k:arms[k]['total_W_path']for k in ARMS};matched={i:max(dose[i+'_source_cue'],dose[i+'_common_cue_sham'])>0 and abs(dose[i+'_source_cue']-dose[i+'_common_cue_sham'])<=.05*max(dose[i+'_source_cue'],dose[i+'_common_cue_sham'])for i in ('native','balanced')}
  first={m:sum(physical['native_'+m][k]==physical['balanced_'+m][k]for k in physical['native_'+m])for m in ('source_cue','common_cue_sham')};same_phys=all(n==32 for n in first.values());c=arms['balanced_source_cue']['summary'];s=arms['balanced_common_cue_sham']['summary'];n=arms['native_source_cue']['summary'];gained=lambda q:sum(q[k]['eventful_incorrect_to_exact']for k in held);pair=lambda q:sum(q[k]['both_acquired']for k in held);qual=bool(matched['balanced']and all(c[k]['both_acquired']>=1 and c[k]['eventful_incorrect_to_exact']>=s[k]['eventful_incorrect_to_exact']for k in held)and gained(c)>gained(s)and pair(c)>pair(s))
  emit(dict(stage='terminal',status='COMPLETE',arms=arms,actual_W_path_matched_each=matched,actual_pre_first_physical_same_source=first,isolated_first_physical_readout_only=same_phys,balanced_strict_source_specificity=qual,balanced_vs_native_source_held_new=gained(c)-gained(n),balanced_vs_native_source_pairs=pair(c)-pair(n),same_pristine=init_state(core,nr)==base,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,independent_replication=False,release_permitted=False))
 finally:core.close()

def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args();h=imports(a.donor)
 if a.verify_only:
  h.g11.rn.ar.source(a.repo.resolve(),a.assets.resolve());S,rows,_=h.ph.inventory();E,T,c=balanced_initializer();print(json.dumps(dict(owner_allocated=False,source_count=len(S),arms=ARMS,contract=c),sort_keys=True));return
 need(a.out is not None and h.g11.rn.ar.available()>=5800000,'explicit fresh path and unchanged scale pre-owner guard');n=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal n
   l=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n';n+=len(l.encode());need(n<=768*1024**2,'unchanged bounded raw capture');f.write(l);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,reason=str(e),release_permitted=False));raise
if __name__=='__main__':main()
