"""Equal-time teacher-free extra old physical geometry protection in independent M."""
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
from ..y276.bank import canonical
from ..y250.readout import target
from ..y295.native import pack
from ..y313.native import address
from ..y323.operator import unit_feature,old_span,proposal,read
SEEDS=(22901,22903,22907)
TRAIN=('Describe the recorded observation of {}.','What does the instrument show for {}?')
HELD=('Report the observed status for {}.','What measurement was registered for {}?')
ARMS=('afferent_local','afferent_protect','afferent_augmented','afferent_shuffled','mesh_local','mesh_protect','no_write')
ANCHORS=('Summarize the observed record for {}.','Which condition did the sensor register for {}?')
def native(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    core.moe_cortex.capture_zone_afferents=True
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    def snap():return (core.export_runtime_state(),digest(),(torch.random.get_rng_state(),np.random.get_state(),random.getstate()),(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)))
    def restore(state):
        core.load_runtime_state(state[0],remove_missing_attributes=True,_transactional=False)
        rng=state[2];torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==state[1]
    w=world(seed+20000,16);body=w.body;m=Memory.acquire(body,('sense',),width=256,seed=seed);large=Memory.acquire(body,('sense',),width=512,seed=seed)
    names=np.random.default_rng(seed+734).permutation(tuple(sorted(w.states,key=lambda v:int(v.split('-')[-1])))).tolist();groups=dict(old=names[:8],new=names[8:]);truth={}
    for s in names:
        key=(*HOME,'sense','agent',s,'patient');p,pins=qualified(m,key);assert (p,pins)==qualified(large,key);f=factual(body,_probe(key))
        truth[s]=dict(key=key,pins=list(pins),proof=p,target=target(f.paired).tolist())
    memory256_generation=m.generation;memory512_generation=large.generation
    base=snap();d=len(truth[names[0]]['target']);Ws={a:np.zeros((128,d),dtype='<f8') for a in ARMS};old={'afferent':[],'mesh':[],'augmented':[]};Q={}
    def gate(s):
        key=tuple(truth[s]['key']);p,pins=qualified(m,key);assert p==truth[s]['proof'] and canonical(pins)==canonical(truth[s]['pins'])
    def present(s,templ,part,training,anchor=False):
        gate(s);text=templ.format(s);ids=list(map(int,core.encode_text(text)));cue=arr(core.compute_stimulus_vec64(ids)).reshape(64).astype(float);x=interact(cue,address(truth[s]['key']),.75)
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));rows=[];first=None;writes={};predictions={}
        for i in range(8 if training or anchor else 4):
            o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
            assert f.zone_afferents is not None
            raw=arr(f.mesh_activity).reshape(128);aff=arr(f.zone_afferents).reshape(128);src=f.mesh_final_source.detach().cpu().numpy().reshape(128).copy();count=int(np.count_nonzero(src>=0))
            rows.append(dict(tick=int(f.tick_id),raw=pack(raw),afferent=pack(aff),source_map=pack(src,'<i4'),current_events=count))
            if count and first is None:
                first=i;features={'afferent':unit_feature(aff),'mesh':unit_feature(raw)}
                if training:
                    group=groups[part];assigned=group[(group.index(s)+1)%len(group)]
                    gate(assigned)
                    for arm in ARMS:
                        lane='mesh' if arm.startswith('mesh') else 'afferent';u=features[lane]
                        teacher=assigned if arm.endswith('shuffled') else s
                        before=Ws[arm]
                        if arm=='no_write' or u is None:
                            writes[arm]=dict(applied=False,reason='no_write' if arm=='no_write' else 'zero_physical_feature',teacher=teacher,after_sha256=pack(before,'<f8')['sha256']);continue
                        use_Q=Q.get('augmented' if arm=='afferent_augmented' else lane) if part=='new' and (arm.endswith('protect') or arm=='afferent_augmented') else None
                        updated,receipt=proposal(before,u,np.asarray(truth[teacher]['target']),use_Q);Ws[arm]=updated
                        writes[arm]=dict(**receipt,teacher=teacher,after_sha256=pack(updated,'<f8')['sha256'])
                    if part=='old':
                        for lane,u in features.items():
                            if u is not None:old[lane].append(u)
                        if features['afferent'] is not None:old['augmented'].append(features['afferent'])
                elif anchor:
                    if features['afferent'] is not None:old['augmented'].append(features['afferent'])
                else:
                    for arm in ARMS:
                        lane='mesh' if arm.startswith('mesh') else 'afferent';u=features[lane]
                        predictions[arm]=None if u is None else read(Ws[arm],u).tolist()
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+(8 if training or anchor else 4),start[1]+(8 if training or anchor else 4))
        return dict(source=s,pins=truth[s]['pins'],proof=truth[s]['proof'],cue=text,ids=ids,cue_input=pack(cue),input=pack(x),rows=rows,first=first,writes=writes,predictions=predictions)
    phases={}
    for part in ('old','new'):
        tr=[]
        for s in groups[part]:
            for templ in TRAIN:tr.append(present(s,templ,part,True))
        anchor_rows=[]
        if part=='old':
            for s in groups['old']:
                for templ in ANCHORS:anchor_rows.append(present(s,templ,part,False,True))
            Q={k:old_span(v) for k,v in old.items()}
        state=snap();mem={a:pack(v,'<f8') for a,v in Ws.items()};held=[]
        for s in names:
            for templ in HELD:
                restore(state);held.append(present(s,templ,part,False))
        restore(state);phases[part]=dict(training=tr,anchors=anchor_rows,read=held,operators=mem,owner=state[1]);print(seed,part,sum(r['first'] is not None for r in tr),flush=True)
    # HKB revocation affects current source-qualified access, not dense M erasure.
    withdrawn=names[0];body.revoke(w.receipts[withdrawn][0])
    try:gate(withdrawn)
    except (ValueError,AssertionError):denied=True
    else:raise AssertionError('stale proof accepted')
    m=m.refresh()
    try:gate(withdrawn)
    except (ValueError,AssertionError):denied_after=True
    else:raise AssertionError('withdrawn source accepted')
    gate(names[1]);restore(base)
    return dict(seed=seed,owner=base[1],groups=groups,truth=truth,memory256_generation=memory256_generation,memory512_generation=memory512_generation,phases=phases,protected_ranks={k:v.shape[1] for k,v in Q.items()},physical_ticks=640,native_training=False,rollback_exact=True,withdrawal_denied=denied and denied_after,withdrawn=withdrawn)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:c=native(core,a.seed,torch)
    finally:core.close()
    out=dict(scope='matched actual eight-tick chronology with teacher-free old geometry anchors; independent M; no native learning',assets=ASSETS,torch=torch.__version__,capture=c)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(a.out)
if __name__=='__main__':main()
