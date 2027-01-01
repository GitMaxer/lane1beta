"""Actual HKB fields and captured native trees; detached branch replay only.
Two native query ticks per owner calibrate source-free existing tree states and inputs.
Replayed component steps do not count as organism physical ticks.
"""
import argparse, copy, json, random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hkb.bound_world import world, HOME, FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
from ..y427.native_adapter import scoped
from .branch_codec import BranchCodec
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from contextlib import ExitStack


def capture(core):
    trees=[];records=[[],[]]
    for c in core.moe_cortex.columns: trees.append(copy.deepcopy(c.dendrite))
    with ExitStack() as st:
        for i,c in enumerate(core.moe_cortex.columns):
            original=c.dendrite.step
            def wrapped(*a,_i=i,_orig=original,**kw):
                x=a[0] if a else kw['x_in'];s=a[1] if len(a)>1 else kw['soma_spikes'];ap=kw.get('apical_potential')
                records[_i].append((x.clone().detach(),s.clone().detach(),None if ap is None else ap.clone().detach(),kw.get('dt',1.)))
                return _orig(*a,**kw)
            st.enter_context(scoped(c.dendrite,'step',wrapped))
        p='Report the recorded observation.';ids=core.encode_text(p);x=core.compute_stimulus_vec64(ids)
        start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));core._prepare_language_query(p,x,fast=True,hippocampal_learning_override=False)
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    assert end[0]-start[0]==end[1]-start[1] and end[0]>start[0] and all(records)
    return trees,records,end[0]-start[0]


def replay(tree,rows,codec,drive,scale):
    codec.verify(tree);t=copy.deepcopy(tree);before=[];after=[];base=[];output=[];branch=[];plateau=[];dts=[]
    for i,di in enumerate(drive):
        x,s,ap,dt=rows[min(i,len(rows)-1)];dts.append(dt)
        before.append(t.branch_v[0].detach().numpy().copy());base.append(x[0].detach().numpy().copy())
        out=t.step(x+torch.from_numpy(di).reshape(x.shape),s,apical_potential=ap,dt=dt)
        after.append(t.branch_v[0].detach().numpy().copy());output.append(out.detach().numpy().copy());branch.append(t._last_branch_act.detach().numpy().copy());plateau.append(int((t.plateau>0).sum()))
    assert len(set(dts))==1
    rec=codec.recover(t,before,after,base,dts[0],scale)
    return rec,np.concatenate(output),np.concatenate(branch),sum(plateau)


def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(1);out=[]
 for seed in (27601,27603,27607):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
   start=core.export_runtime_state();pin=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
   trees,rows,ticks=capture(core)
   core.load_runtime_state(start,remove_missing_attributes=True,_transactional=False)
   assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
   codecs=[BranchCodec.fit(t,tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4))) for z,t in enumerate(trees)]
   assert all(c.ticks==3 for c in codecs)
   w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);records=[]
   for s in sorted(w.states):
    q=QualifiedPacket.issue(m,(*HOME,'sense','agent',s,'patient'));packet=q.validate(m);h=packet.h();fields=h.reshape(2,128)
    # Exact common scale across both columns, all supported values retained.
    masses=[]
    for c,f in zip(codecs,fields):
     temp=np.zeros((c.ticks,c.k));temp.flat[:len(c.positions)]=f[list(c.positions)];masses.append(float(np.sum(temp/np.asarray(c.gains))))
    scale=.9/sum(masses);result={}
    for mode in ('temporal','collapsed','sham','stock'):
     recs=[];somas=[];branches=[];plateaus=0;mass=0.
     for z,(c,f) in enumerate(zip(codecs,fields)):
      if masses[z]>0:
       d,s0=c.schedule(f,masses[z]*scale,mode=mode if mode!='stock' else 'temporal');assert abs(s0-scale)<1e-12
      else:d=np.zeros((c.ticks,c.width),dtype='f4')
      if mode=='stock':d*=0
      rec,so,br,pl=replay(trees[z],rows[z],c,d,scale);recs.append(rec);somas.append(so);branches.append(br);plateaus+=pl;mass+=float(d.astype('f8').sum())
     rr=np.stack(recs);ss=np.stack(somas);bb=np.stack(branches)
     result[mode]=dict(mass=mass,max_error=float(np.max(abs(rr-fields))),rmse=float(np.sqrt(np.mean((rr-fields)**2))),support_max_error=float(np.max(abs(rr[fields!=0]-fields[fields!=0]))),soma_sha=sha256(ss.tobytes()).hexdigest(),branch_sha=sha256(bb.tobytes()).hexdigest(),plateau_steps=plateaus,soma=ss.ravel().tolist(),branch=bb.ravel().tolist(),recovered=rr.ravel().tolist())
     assert q.validate(m)==packet and packet.h().tobytes()==h.tobytes()
    records.append(dict(source=s,pin=packet.source_pin,field_sha=packet.h_sha,scale=scale,field=fields.ravel().tolist(),arms=result))
   summary={}
   for mode in ('temporal','collapsed','sham','stock'):
    r=[a['arms'][mode] for a in records];summary[mode]=dict(max_error=max(x['max_error'] for x in r),mean_rmse=float(np.mean([x['rmse'] for x in r])),distinct_soma=len(set(x['soma_sha'] for x in r)),distinct_branch=len(set(x['branch_sha'] for x in r)),mass_range=[min(x['mass'] for x in r),max(x['mass'] for x in r)],plateau_steps=sum(x['plateau_steps'] for x in r))
   print(seed,ticks,summary,flush=True);out.append(dict(seed=seed,native_ticks=ticks,component_steps=12*4*sum(c.ticks for c in codecs),codecs=[dict(positions=c.positions,electrodes=c.electrodes,gains=c.gains,width=c.width,k=c.k,map_sha=c.map_sha) for c in codecs],summary=summary,records=records))
  finally:core.close()
 a.out.write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':main()
