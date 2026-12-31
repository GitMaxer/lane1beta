"""Actual Flat physiology probe: source revision changes confidence on same ray.

No native training or decoder claim. Source-attested soft simplex is measured,
not target label. Stock and fixed-angle carrier are negative controls, polar
carrier and full-Gram sham test sensitivity to radial confidence. Same owner
for each physical read, exact rollback and actual ticks. No default change.
"""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from ..hkb.bound_world import HOME,ROLES,report,read_packet
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Query
from ..hkb.joint import factual
from ..hmce.vsa2_projector.native_probe import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham,interact,unit
from .carrier import basis,transmit,recover,H
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(11731,11743,11777)
CUES=('Describe the measurement.','What is the recorded condition?','Read the current observation.','Report the observed state.')

def req(ok,msg):
 if not ok:raise RuntimeError(msg)

def run(core,seed):
 core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
 body=KnowledgeBody('confidence-measurement',['object','sensor'],{'sense':ROLES});q=Query.parse(read_packet('object'));states=((.8,.1,.1),(.6,.2,.2));prob=[];source=[]
 for rev,p in enumerate(states):
  pins=[body.write(report('obs-object',g,'object',{8:p},rev),expected_prior=rev-1 if rev else None).receipt for g in ('red','blue')];f=factual(body,q);req(f.evidence.status=='observed' and len(f.paired.rows)==1,'current joint witness');prob.append(np.asarray(f.paired.rows[0][2],float));source.append(dict(pins=pins,field=f.paired.rows))
 b=basis(seed+17);cues=np.stack([core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)for t in CUES]);rot,rank,dim=compile_sham(cues,seed+341)
 arms={m:[]for m in ('stock','fixed_angle','confidence','gram_sham')}
 for x in cues:
  for p in prob:
   arms['stock'].append(x);arms['fixed_angle'].append(interact(x,unit(b@((p-1/3)@H)),.35));arms['confidence'].append(transmit(x,b,p)[1]);arms['gram_sham'].append(transmit(x,rot@b,p)[1])
 A=np.asarray(arms['confidence']);B=np.asarray(arms['gram_sham']);relative=float(np.max(abs(A@A.T-B@B.T))/max(1.,np.max(abs(A@A.T))));req(relative<1e-9,'Gram mismatch')
 req(np.max(abs(np.asarray(arms['fixed_angle'])[::2]-np.asarray(arms['fixed_angle'])[1::2]))<1e-12,'fixed-angle radial control')
 snap=core.export_runtime_state();pin=data_sha256(snap);before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ts=torch.random.get_rng_state();ns=np.random.get_state();rs=random.getstate()
 def restore():
  core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(ts);np.random.set_state(ns);random.setstate(rs);req(data_sha256(core.export_runtime_state())==pin,'owner rollback')
 def arr(t):return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 def physical(x):
  restore();v=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);rows={k:[]for k in ('router','gate','spikes','mesh','l5')}
  for _ in range(8):
   o=core._single_tick_cortical_step(v,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
   for k,t in (('router',f.router_input),('gate',o.gating_weights),('spikes',o.zone_spikes),('mesh',o.mesh_activity),('l5',o.combined_l5_drive)):rows[k].append(arr(t))
  req((int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(before[0]+8,before[1]+8),'actual clock');return {k:np.stack(v)for k,v in rows.items()}
 result={}
 for mode,stim in arms.items():
  vals=[physical(v)for v in stim];metrics={}
  for k in vals[0]:
   x=np.stack([v[k]for v in vals]).reshape(4,2,*vals[0][k].shape);diff=np.linalg.norm((x[:,0]-x[:,1]).reshape(4,-1),axis=1);y=x.sum(axis=2);cent=y[:2].mean(0);pred=[]
   for row in y[2:]:
    pred.extend([None if abs((d:=np.sum((cent-z)**2,axis=1))[0]-d[1])<=1e-12 else int(d.argmin())for z in row])
   metrics[k]=dict(differing=int(np.count_nonzero(diff>1e-8)),l2_delta=diff.tolist(),held_correct=sum(v==i%2 for i,v in enumerate(pred)),held_refused=pred.count(None),sha256=sha256(x.astype('<f4').tobytes()).hexdigest())
  result[mode]=metrics
 restore();return dict(seed=seed,source=source,owner_pin=pin,rollback=True,physical_ticks=4*len(CUES)*2*8,gram_relative=relative,gram_rank=rank,gram_complement=dim,arms=result,no_training=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for f,h in ASSETS.items():req(sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'BPE pin')
 for seed in SEEDS:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);c=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:r=run(c,seed);out.append(r);print(seed,{m:{k:(v['differing'],v['held_correct'])for k,v in a.items()}for m,a in r['arms'].items()},flush=True);a.out.write_text(json.dumps(out,indent=2))
  finally:c.close()
