"""Conditional actual acquired A badge → B hidden property continual fork."""
from __future__ import annotations
import argparse,copy,gc,hashlib,json,random,resource,shutil,time
from pathlib import Path
import numpy as np
import run_g11 as g11
import run_v22 as v22
import panel_v22 as av
import source_hidden as bs
import run_property as g15
import panel_property as bv
import source_property as ps
import mixed_source as ms
from history_m0 import HistoricalM0,PREFIX_SHA,INIT_OWNER,INIT_W,A_W,A_CLOCK,A_SIDE
from eligibility import require_seal
PINS={v22:'2bf9682ffa750804507f5e5a2fdefd01d8bc574696f6fd7ce356b10ef1b0a5a7',av:'9f33d39516ebe439d7742c5c88aaf4a15e41d79bb6acdb38c2699c0d61f44ae5',bs:'a766cb28869478bf6dc849d36bc8f3301e3955830614351fc8eeab4dd6f5f070'}
G15_MANIFEST='e00d0853bf8e9f05c5daeb0c957401af1436355ecc4e8ccf041216cdb3d7546f'
BRANCHES=('mixed_typed','mixed_common','mixed_deranged')
def req(v,m):
 if not v:raise RuntimeError(m)
def verify_pins():
 v22.verify_donor();g15.verify_donor()
 req(all(hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()==v for m,v in PINS.items()),'frozen V22 helpers')
 req(hashlib.sha256(Path(v22.__file__).with_name('audit_v22.py').read_bytes()).hexdigest()=='6d3fa863317c770a641f912739bfa4ed0f743a897933a448e6c8a92742b78138','frozen independent V22 auditor')
 gp=Path(g15.__file__).with_name('SHA256SUMS')
 req(hashlib.sha256(gp.read_bytes()).hexdigest()==G15_MANIFEST,'exact frozen G15 package')
 for l in gp.read_text().splitlines():
  dg,p=l.split(maxsplit=1);req(hashlib.sha256((gp.parent/p).read_bytes()).hexdigest()==dg,'exact G15 dependency '+p)
def source_inventory():
 SA,A0=av.inventory('M0');SB,B0=bv.inventory()
 req(len(SA)==34 and len(SB)==32 and len({s.source_id for s in (*SA,*SB)})==66 and len({s.raw for s in (*SA,*SB)})==66,'unique mixed source inventory')
 req(not(set(av.LABEL_IDS)&(set(bv.VALUE_IDS)|set(bv.SYMBOL_IDS))),'fixed disjoint output label namespaces')
 return SA,A0,SB,B0
def encode_witnesses(core,S,rows):
 out={}
 for s,r in zip(S,rows):
  ids,w=ms.source_bpe(core,s);req(ids==tuple(r['prompt_ids']),'actual source BPE')
  out[s.source_id]=dict(source=s.source_id,prompt_ids=ids,source_witness=w)
 return out
def field_digest(nr,ro):
 names=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage','w_episode_trace','w_episode_trace_len')
 return {n:nr.data_sha256(getattr(ro,n))for n in names}
def bank_snapshot(nr,core,gate):
 ro=core.dendritic_plateau_readout;req(gate.ro is ro and gate.thread is None and gate.active is None and len(gate.rows)==len(ro.w_ca3_attractors),'exact unscoped live gate/bank')
 rows=[sorted(map(repr,r))for r in gate.rows]
 rec={'gate_rows':rows,'sidecar':gate.row_digest(),'native_bank_digest':g11.relation_gate.digest(ro),'bank_fields':field_digest(nr,ro),'trace_status':[ro.episode_trace_status(i)for i in range(len(rows))]}
 # The physical row-aligned native tensors directly associated with source.
 rec['row_tensors']=[dict(attractor=g11.rn.cap.tensor(ro.w_ca3_attractors[i]),sdr=g11.rn.cap.tensor(ro.w_ca3_sdr[i]),salience=g11.rn.cap.tensor(ro.w_ca3_salience[i]))for i in range(len(rows))]
 return rec
def dose_rows(scope,t):
 wp={p:sum(float(r['w_applied'])for r in scope.rows if r['position']==i)for i,p in enumerate(('ONSET','STOP'))}
 d=dict(total=sum(wp.values()),**wp,scored=t['scored'],ticks=t['physical_ticks'],mesh_vector=sum(float(r['actual_applied_norm'])for r in scope.rows),temporal=sum(float(r['temporal_applied'])for r in scope.rows),mesh=sum(float(r['mesh_applied'])for r in scope.rows))
 req(abs(d['total']-sum(float(r['w_applied'])for r in scope.rows))<1e-8,'complete native W dose partition')
 return d
def run(a,emit,seal):
 verify_pins();history=HistoricalM0(a.v22_raw)
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=g11.rn.ar.source(a.repo.resolve(),a.assets.resolve())
 ms.install(g11);panel=g15.fresh_panel()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(av.SEED);np.random.seed(av.SEED);torch.manual_seed(av.SEED)
 start=time.monotonic();req(g11.rn.ar.available()>=5033165 and shutil.disk_usage(a.out.parent).free>=2*1024**3,'original G11 native post-import owner floor')
 def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and g11.rn.ar.available()>=1572864 and shutil.disk_usage(a.out.parent).free>=1024**3,'original bounded owner guard')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=av.SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  # Exact original V22 prewarm sequence; B source grammar joins only as
  # raw Source objects until A historically qualified. Never warm B tokens
  # before A: runtime state includes bpe_cache. Explicit post-A cache-only
  # bridge below is preregistered, then full A read parity again.
  SA,A0,SB,B0=source_inventory();_,original1=av.inventory('M1')
  A=g11.rn.ar.freeze(core,A0);pre1=g11.rn.ar.freeze(core,original1);S=tuple((*SA,*SB))
  req(all(not(set(r['prompt_ids'])&set(av.LABEL_IDS))and (r['response']is None or list(r['response_ids'])==[av.LABEL_IDS[av.LABELS.index(r['response'])]])for r in A),'actual badge hidden BPE')
  canon=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
  req(canon(A)==canon(history.start['cases_by_mapping']['M0'])and canon(pre1)==canon(history.start['cases_by_mapping']['M1']),'exact original frozen A M0/M1 BPE prewarm')
  witness_A=encode_witnesses(core,SA,A)
  badge_w=[witness_A[r['key']]for r in A];req(canon(badge_w)==canon(history.start['source_witnesses']),'exact original badge source witnesses')
  initial=nr.digest(core);iw=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick)
  emit(dict(stage='start',protocol='G16 acquired mixed family conditional same-owner fork',seed=av.SEED,eligibility=seal,old_historical_prefix=PREFIX_SHA,pristine_owner=initial,W=iw,tick=tick,original_pristine_exact=initial==INIT_OWNER and iw==INIT_W,cases_A=A,cases_B_raw=B0,source_witnesses_A=witness_A,branches=BRANCHES,cap=32,full_vocab=50257))
  req(initial==INIT_OWNER and iw==INIT_W and tick==0 and len(core.dendritic_plateau_readout.w_ca3_attractors)==0 and getattr(core,'ca3_contrast_memory',None)is None,'strict historical pristine owner/W after combined prewarm, no fallback')
  # Original first M0 arm restored pristine snapshot before its pre panel.
  pr=core.export_runtime_state();prh=nr.data_sha256(pr);t0=torch.get_rng_state().clone();py0=random.getstate();np0=np.random.get_state()
  core.load_runtime_state(pr,remove_missing_attributes=True);torch.set_rng_state(t0);random.setstate(py0);np.random.set_state(np0)
  req(nr.digest(core)==initial and nr.data_sha256(pr)==prh and nr.data_sha256(core.spiking_language_loop.w_projector)==iw and core.chemistry.tick==tick,'exact initial V22 restore')
  del pr;gc.collect()
  knownA=[r for r in A if r['response']is not None];negA=[r for r in A if r['response']is None]
  def logA(r):
   history.observe(r);emit(dict(r,study_stage='found_A',arm='M0-source_cue',mapping='M0',native_mode='source_cue'))
  gate=g11.Gate(core,S,'keyed',logA,capacity=32,key_fn=ms.source_key,parse_fn=ms.literal)
  pre=panel(core,knownA,ids,nr,observe,GenerationCase,score_raw,'pre','source_cue',gate,S,logA,guard)
  doses=[]
  for wave in (1,2,3):
   schedule=av.schedule(A,wave);scope=g11.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
   with gate.scope([r['key']for r in schedule]),g11.source_scope(core,gate,S,'source_cue',logA,True),g11.rn.a2917.observe_training(core,Flat,'stock',schedule,wave,logA,nr,guard):
    t=g11.rn.ar.train(core,Pair,schedule,wave,scope,logA,guard)
   req(t['physical_ticks']==240 and len(scope.rows)==48,'exact original 72-lesson M0 clock and teacher positions')
   doses.append(dict(physical_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_W_applied_norm_sum=sum(float(r['w_applied'])for r in scope.rows),actual_mesh_vector_encoder_applied_norm_sum=sum(float(r['actual_applied_norm'])for r in scope.rows),actual_temporal_applied_norm_sum=sum(float(r['temporal_applied'])for r in scope.rows),actual_mesh_applied_norm_sum=sum(float(r['mesh_applied'])for r in scope.rows)))
  post=panel(core,knownA,ids,nr,observe,GenerationCase,score_raw,'post','source_cue',gate,S,logA,guard)
  unknown=v22.unknown_panel(core,negA,ids,nr,observe,GenerationCase,score_raw,'source_cue',gate,S,logA,guard)
  sm=v22.summary(knownA,pre,post);total=sum(d['actual_W_applied_norm_sum']for d in doses)
  ro=core.dendritic_plateau_readout;ao=nr.digest(core);aw=nr.data_sha256(core.spiking_language_loop.w_projector);at=int(core.chemistry.tick)
  logA(dict(stage='arm_terminal',status='COMPLETE',summary=sm,doses=doses,total_W_path=total,rows=len(gate.rows),row_keys=[sorted(map(repr,r))for r in gate.rows],row_poles=[g11.rn.cap.tensor(q)for q in ro.w_ca3_attractors],trace_statuses=[ro.episode_trace_status(i)for i in range(len(gate.rows))],owner=ao))
  parity=history.result(ao,aw,at,gate.row_digest());emit(dict(stage='acquired_A_gate',**parity,strict_A32=all(r['exact'] for r in post.values()) and sm['complete_acquired_links']==8 and all(x['strict_acquired']==8 for x in sm['strata'].values()),B_started=False))
  if not parity['all_observed_receipts_exact'] or sm['complete_acquired_links']!=8 or not all(r['exact']for r in post.values()) or not all(x['strict_acquired']==8 for x in sm['strata'].values()):
   emit(dict(stage='terminal',status='ABSTAIN_ACQUIRED_A_HISTORICAL_PARITY',B_started=False,release_permitted=False));return
  # Freeze exactly the actual currently acquired A owner. No historical
  # checkpoint import, and no pristine snapshot retained alongside it.
  req(aw==A_W and at==A_CLOCK and gate.row_digest()==A_SIDE and len(gate.rows)==8 and all(ro.episode_trace_status(i)=='unique'for i in range(8)),'exact acquired A32 physical W/clock/8 native rows')
  bank=bank_snapshot(nr,core,gate);saved_rows=[set(x)for x in gate.rows]
  # Bridge only previously declared B raw source BPE into native worker
  # cache after exact historical A. Hash all non-cache runtime tree fields
  # in their actual current form, plus cache separately. No owner changes
  # outside cache are allowed; prove identical actual A read/score/physics
  # AGAIN before any B lesson. No state import or fallback.
  def durable():
   v=core.export_runtime_state(reuse_tensors=True,versions={})
   return dict(fields={k:nr.data_sha256(t)for k,t in v.items()if k!='bpe_cache'},bpe_cache=nr.data_sha256(v['bpe_cache']))
  dbefore=durable();prewarm_owner=ao
  B=g11.rn.ar.freeze(core,B0);g15.frozen_validate(B)
  req(len({tuple(r['prompt_ids'])for r in (*A,*B)})==66,'disjoint mixed actual input BPE')
  witness_B=encode_witnesses(core,SB,B);dafter=durable();ao=nr.digest(core)
  emit(dict(stage='B_BPE_cache_bridge',owner_before=prewarm_owner,owner_after=ao,noncache_fields_before=dbefore['fields'],noncache_fields_after=dafter['fields'],bpe_cache_before=dbefore['bpe_cache'],bpe_cache_after=dafter['bpe_cache'],W=nr.data_sha256(core.spiking_language_loop.w_projector),tick=int(core.chemistry.tick),noncache_exact=dbefore['fields']==dafter['fields'],cases_B=B,source_witnesses_B=witness_B))
  req(dbefore['fields']==dafter['fields']and nr.data_sha256(core.spiking_language_loop.w_projector)==aw and core.chemistry.tick==at and bank_snapshot(nr,core,gate)==bank,'strict cache-only B prewarm; any other state mutation refuses')
  def bridge_log(r):emit(dict(r,study_stage='cache_bridge'))
  gate.emit=bridge_log
  awarm=panel(core,knownA,ids,nr,observe,GenerationCase,score_raw,'post','source_cue',gate,S,bridge_log,guard)
  from history_m0 import selected
  match={k:selected(dict(v,tag='post'))==selected(dict(post[k],tag='post'))for k,v in awarm.items()}
  emit(dict(stage='B_BPE_A_recheck',same_observed_A_full_receipts=sum(match.values()),n=32,all_A_exact=all(r['exact']for r in awarm.values()),case_match=match,current_owner=ao,W=aw,tick=at))
  req(len(match)==32 and all(match.values())and all(r['exact']for r in awarm.values())and nr.digest(core)==ao and bank_snapshot(nr,core,gate)==bank,'all32 prior acquired A actual read/score/physics unchanged after B cache-only bridge')
  snap=core.export_runtime_state();sph=nr.data_sha256(snap);rng=nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])
  state=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  def restore_A():
   req(gate.thread is None and gate.active is None,'unscoped A restore')
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(state);random.setstate(py);np.random.set_state(npr)
   gate.rows=[set(x)for x in saved_rows]
   req(nr.digest(core)==ao and nr.data_sha256(snap)==sph and nr.data_sha256(core.spiking_language_loop.w_projector)==aw and core.chemistry.tick==at and nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])==rng and bank_snapshot(nr,core,gate)==bank,'exact acquired actual A owner, W, RNG, clock, native gate and full bank restore')
  emit(dict(stage='A_snapshot',owner=ao,W=aw,tick=at,rng=rng,snapshot_sha=sph,bank=bank,source_families=('badge','property'),native_gate_capacity=gate.capacity))
  results={}
  for branch in BRANCHES:
   guard();restore_A()
   log=lambda r:emit(dict(r,study_stage='B_fork',branch=branch))
   gate.emit=log
   log(dict(stage='B_fork_start',owner=ao,W=aw,tick=at,rng=rng,bank=bank))
   try:
    preB=panel(core,B,ids,nr,observe,GenerationCase,score_raw,'B_pre',branch,gate,S,log,guard)
    req(nr.digest(core)==ao and bank_snapshot(nr,core,gate)==bank,'read-only B pretest exact A acquired owner/bank')
    ds=[];dtotal=dict(total=0.,ONSET=0.,STOP=0.,scored=0,ticks=0)
    # Wave index continues after A1–3; explicitly preserve original B
    # source-order rotation but use new native wave index4–6.
    for wave in (1,2,3):
     native_wave=wave+3;schedule=bv.schedule(B,wave);scope=g11.rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     with gate.scope([r['key']for r in schedule]),g11.source_scope(core,gate,S,branch,log,True),g11.rn.a2917.observe_training(core,Flat,'stock',schedule,native_wave,log,nr,guard):
      t=g11.rn.ar.train(core,Pair,schedule,native_wave,scope,log,guard)
     req(t['physical_ticks']==160 and len(scope.rows)==32 and t['expected_positions']==32,'same fixed B48 actual teacher budget')
     d=dose_rows(scope,t);ds.append(d)
     for k in dtotal:dtotal[k]+=d[k]
    bo=nr.digest(core);bw=nr.data_sha256(core.spiking_language_loop.w_projector);bt=int(core.chemistry.tick);br=nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng']);bb=bank_snapshot(nr,core,gate)
    postA=panel(core,knownA,ids,nr,observe,GenerationCase,score_raw,'A_retained',branch,gate,S,log,guard)
    postB=panel(core,B,ids,nr,observe,GenerationCase,score_raw,'B_post',branch,gate,S,log,guard)
    req(nr.digest(core)==bo and nr.data_sha256(core.spiking_language_loop.w_projector)==bw and core.chemistry.tick==bt and nr.data_sha256(core.export_runtime_state(reuse_tensors=True,versions={})['rng'])==br and bank_snapshot(nr,core,gate)==bb,'exact B-trained owner/W/RNG/clock/gate after all read panels')
    req(bb['gate_rows'][:8]==bank['gate_rows'],'acquired badge row authority must not change in any property branch')
    retain=[k for k in postA if postA[k]['exact']];bsm=g15.stats(B,preB,postB)
    r=dict(A_retained_exact=len(retain),A_lost=[k for k in postA if k not in retain],B_summary=bsm,actual_B_dose=dtotal,joint_A32_B32_strict=len(retain)==32 and bsm['strict_all32_acquired'],A_row_tensor_exact=sum(x==y for x,y in zip(bb['row_tensors'][:8],bank['row_tensors'])),A_trace_status_exact=sum(x==y for x,y in zip(bb['trace_status'][:8],bank['trace_status'])))
    results[branch]=r;log(dict(stage='B_fork_terminal',**r,doses=ds,owner=bo,W=bw,tick=bt,rng=br,bank=bb))
   finally:
    restore_A();log(dict(stage='B_fork_restored',owner=ao,W=aw,tick=at,rng=rng,bank_sha=bank['native_bank_digest'],sidecar=bank['sidecar']))
  dose={b:g15.dose_compat(results['mixed_typed']['actual_B_dose'],results[b]['actual_B_dose'])for b in BRANCHES if b!='mixed_typed'}
  qualified=all(x['compatible']for x in dose.values())and results['mixed_typed']['joint_A32_B32_strict']and all(not results[b]['joint_A32_B32_strict']for b in dose)
  emit(dict(stage='terminal',status='COMPLETE_CONDITIONAL_MIXED_FORK',B_started=True,branches=results,actual_B_dose_compatibility=dose,qualified_joint_candidate_on_exposed_seed=qualified,independent_efficacy=False,release_permitted=False,owner=ao,W=aw,tick=at,rng=rng,bank=bank,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 finally:core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--v22-raw',type=Path,required=True);p.add_argument('--g15-raw',type=Path,required=True);p.add_argument('--seal-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 verify_pins();seal=require_seal(a.v22_raw,a.g15_raw,a.seal_dir)
 req(g11.rn.ar.available()>=5033165,'original G11 pre-owner memory floor')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n';written+=len(l.encode());req(written<=768*1024**2,'bounded raw receipts');f.write(l);f.flush()
  try:run(a,emit,seal)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,reason=str(e),release_permitted=False));raise
if __name__=='__main__':main()
