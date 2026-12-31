"""Fresh actual full-owner passive basal witness parity in isolated patched package."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from ..y295.native import pack
from ..y327.sparse import selected
from ..y332.geometry import feature
from .capture import current_feature
SEEDS=(23901,23903,23907)
def native(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();rng=(torch.random.get_rng_state(),np.random.get_state(),random.getstate());start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));oldflag=getattr(core.moe_cortex,'capture_zone_basal_compartment',None);hadflag=hasattr(core.moe_cortex,'capture_zone_basal_compartment')
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rng[0]);np.random.set_state(rng[1]);random.setstate(rng[2]);assert digest()==pin
    def arr(t):return t.detach().float().cpu().contiguous().numpy().copy()
    a=core.compute_stimulus_vec64(core.encode_text('Observe the qualified source.')).reshape(64);drive=[selected(('Y354-physical-anchor',seed),z,None) for z in range(2)]
    arms={};after={}
    for enabled in (False,True):
        restore()
        if enabled:core.moe_cortex.capture_zone_basal_compartment=True
        rr=[]
        for _ in range(4):
            observed={};originals=[];columns=[]
            for cid,col in enumerate(core.moe_cortex.columns):
                pool=col.pyr;old=pool.step;had='step' in vars(pool);saved=vars(pool).get('step');originals.append((pool,had,saved))
                def observer(*args,_cid=cid,_old=old,**kwargs):
                    assert _cid not in observed;b=args[0] if args else kwargs['g_ampa'];observed[_cid]=b.detach().clone();return _old(*args,**kwargs)
                pool.step=observer
                oldc=col.step;had='step' in vars(col);saved=vars(col).get('step');columns.append((col,had,saved))
                def with_role(*args,_cid=cid,_old=oldc,**kwargs):
                    x=args[0] if args else kwargs['x_ff'];d=x.new_zeros((x.shape[0],128));d[:,drive[_cid]]=.7;return _old(*args,role_vsa_basal_drive=d,**kwargs)
                col.step=with_role
            try:o=core._single_tick_cortical_step(a,hippocampal_learning_override=False);f=o.zone_event_frames[-1]
            finally:
                for obj,had,saved in [*columns,*originals]:
                    if had:obj.step=saved
                    else:del obj.step
            assert set(observed)==set(f.active_zone_ids);actual=getattr(f,'basal_compartment_by_zone',None)
            if enabled:
                assert type(actual) is dict and set(actual)==set(observed)
                for cid,x in observed.items():assert x.dtype==actual[cid].dtype and x.device==actual[cid].device and torch.equal(x,actual[cid])
                q=f.mesh_final_source.detach().cpu().numpy();z=np.zeros((2,128),dtype='<f4')
                for cid,x in observed.items():z[cid]=arr(x).reshape(128)
                expected=feature(z,'centered') if np.any(q>=0) else None;got=current_feature(f)
                if expected is None:assert got is None
                else:np.testing.assert_array_equal(got,expected)
            else:assert actual is None
            rr.append(dict(tick=int(f.tick_id),ids=list(f.active_zone_ids),basal={str(i):pack(arr(x)) for i,x in observed.items()},raw=pack(arr(f.mesh_activity)),source=pack(f.mesh_final_source.detach().cpu().numpy(),'<i4'),spikes=pack(arr(f.spikes_by_zone))))
        if enabled:
            if hadflag:core.moe_cortex.capture_zone_basal_compartment=oldflag
            else:del core.moe_cortex.capture_zone_basal_compartment
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+4,start[1]+4);after[str(enabled)]=digest();arms[str(enabled)]=rr
    assert arms['False']==arms['True'] and after['False']==after['True'];restore()
    return dict(seed=seed,owner=pin,after=after,physical_ticks=8,arms=arms,qualified=True)
def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    # Must use isolated patched package, never accidentally baseline import.
    assert (Path(ziwago.__file__).resolve().parent/'cortex'/'moe_cortex.py').read_text().count('basal_compartment_by_zone')>=4
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:out=native(core,a.seed,torch)
    finally:core.close()
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(a.seed,out['qualified'],out['after'])
if __name__=='__main__':main()
