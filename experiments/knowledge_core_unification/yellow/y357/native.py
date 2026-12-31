"""Fresh actual live source-qualified M capture and matched host parity."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.global_merge.native_memory_response import interact
from ziwago.organism.trainer_handoff import data_sha256
from ..y286.bridge import qualified
from ..y295.native import pack
from ..y313.native import address
from ..y329.native import TRAIN,HELD
from ..y338.gateway import target
from .session import Session
SEEDS=(24101,24103,24107)

def native(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    core.external_scco_epoch=0
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().cpu().contiguous().numpy().copy()
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=int(core.chemistry.tick)
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    w=world(seed+20000,4);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);large=Memory.acquire(w.body,('sense',),width=512,seed=seed)
    names=sorted(w.states);keys={s:(*HOME,'sense','agent',s,'patient') for s in names}
    truth={}
    for s,k in keys.items():
        p,q=qualified(m,k);assert (p,q)==qualified(large,k)
        truth[s]=dict(key=k,proof=p,pins=q,target=target(factual(w.body,_probe(k)).paired).tolist())
    seq=[(s,t.format(s),True) for s in names for t in TRAIN]+[(s,HELD[0].format(s),False) for s in names]
    session=Session(core,m);assert session._native==pin
    refusals=[]
    def reject(label,fn):
        before=(digest(),int(core.chemistry.tick),session.root)
        try:fn()
        except (ValueError,AssertionError):pass
        else:raise AssertionError(label+' accepted')
        assert before==(digest(),int(core.chemistry.tick),session.root)
        refusals.append(label)
    def run(s,t,acquire,**overrides):
        k=keys[s];v=truth[s];kw=dict(expected_root=session.root,acquire=acquire,ticks=4);kw.update(overrides)
        return session.present(core,k,t,v['proof'],v['pins'],**kw)
    first=names[0];v=truth[first]
    reject('unadmitted read',lambda:run(first,HELD[0].format(first),False))
    reject('stale root',lambda:run(first,TRAIN[0].format(first),True,expected_root='stale'))
    reject('wrong proof',lambda:session.present(core,keys[first],TRAIN[0].format(first),'wrong',v['pins'],expected_root=session.root,acquire=True))
    reject('foreign owner',lambda:session.present(object(),keys[first],TRAIN[0].format(first),v['proof'],v['pins'],expected_root=session.root,acquire=True))
    records=[]
    for s,t,acquire in seq:
        if not acquire and not any(e.key==keys[s] for e in session._M._events):
            # Direct stock arm must keep identical tick budget. A never-admitted
            # source is not forced through an unauthorized read; keep negative receipt.
            raise RuntimeError('no actual admission for '+' '+s)
        r=run(s,t,acquire);records.append(dict(source=s,text=t,**r))
    assert int(core.chemistry.tick)==start+48;after=digest()
    M=pack(session.state,'<f8');retained_before=len(session._M._events)
    revoked=names[1];old=truth[revoked];w.body.revoke(w.receipts[revoked][0])
    reject('stale generation',lambda:run(first,HELD[0].format(first),False))
    refreshed=m.refresh();delta=session.refresh(refreshed);retained=pack(session.state,'<f8')
    reject('withdrawn source',lambda:session.present(core,keys[revoked],HELD[0].format(revoked),old['proof'],old['pins'],expected_root=session.root,acquire=False))
    assert int(core.chemistry.tick)==start+48 and digest()==after
    restore()
    reject('restored owner',lambda:run(first,TRAIN[0].format(first),True))
    control=[]
    for s,t,_ in seq:
        ids=list(map(int,core.encode_text(t)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(keys[s]),.75)
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);rows=[]
        for i in range(4):
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False);assert len(out.zone_event_frames)==1
            f=out.zone_event_frames[0];assert f.basal_compartment_by_zone is None
            rows.append(dict(tick=int(f.tick_id),active=list(f.active_zone_ids),raw=pack(arr(f.mesh_activity)),sources=pack(arr(f.mesh_final_source),'<i4'),spikes=pack(arr(f.spikes_by_zone))))
        control.append(dict(source=s,text=t,ids=ids,cue_input=pack(cue),input=pack(x),rows=rows))
    assert int(core.chemistry.tick)==start+48;control_after=digest();assert after==control_after
    for a,b in zip(records,control,strict=True):
        assert all(a[k]==b[k] for k in ('source','text','ids','cue_input','input'))
        assert [{k:v for k,v in x.items() if k!='basal'} for x in a['rows']]==b['rows']
    restore()
    return dict(seed=seed,native_owner=pin,owner_after=after,control_after=control_after,rollback_exact=True,physical_ticks=96,start=start,truth=truth,memory=m.generation,records=records,control=control,M=M,retained_M=retained,removed=delta,admissions=retained_before,revoked=revoked,refusals=refusals)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    from ziwago.cortex.moe_cortex import ZoneEventFrame
    if "basal_compartment_by_zone" not in ZoneEventFrame.__dataclass_fields__:
        raise RuntimeError("Y357 requires isolated reviewed Y354 experimental basal witness patch; do not modify qualified branch runtime")
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,a.seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(a.seed,out['admissions'],out['refusals'])
if __name__=='__main__':main()
