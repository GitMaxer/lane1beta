import argparse,json,random,copy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_population_adjoint_p189.correction import encode_corrected
from ziwago.cognition.language import scalable_events as se
from ziwago.organism.trainer_handoff import data_sha256
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10987,10993)
def run(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0;selected={};classes={}
    for text in ('Talia called Nora by phone.','Lucian was named by Mila with a nickname.'):
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
        q=core.compute_stimulus_vec64(core.encode_text(text))
        for i in range(16):
            o=core._single_tick_cortical_step(q,hippocampal_learning_override=False);f=o.zone_event_frames[-1];k='zonal' if bool((f.mesh_final_source>=0).any()) else 'recurrent' if bool((f.mesh_final_source==-2).any()) else 'absent';classes[k]=classes.get(k,0)+1
            if k not in selected:selected[k]=(copy.copy(o),f)
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+16,clocks[1]+16);ticks+=16
    core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    loop=core.spiking_language_loop;results=[]
    for k,(o,f) in selected.items():
        o.zone_event_frames=(f,);o.language_onset=True;previous=loop.last_features[64:128].clone();native=loop.cortical_features(o);a,src,ff,spikes=se.packets((f,));args=(a[None],src[None],ff[None],spikes[None],previous[None],torch.tensor([True]));actual,event=encode_corrected(loop,*args);assert torch.allclose(actual[0],native,atol=1e-5,rtol=1e-5);assert bool(event[0])==(k=='zonal')
        if k!='zonal':assert not bool(native.any()) and not bool(actual.any())
        results.append(dict(kind=k,actual_event=bool(event[0]),feature_norm=float(native.norm()),max_error=float((actual[0]-native).abs().max()),physical_tick=f.tick_id))
    assert 'zonal' in selected
    o,f=selected['zonal'];bad=replace(f,spikes_by_zone=torch.zeros_like(f.spikes_by_zone));o=copy.copy(o);o.zone_event_frames=(bad,);denied=[]
    try:loop.cortical_features(o)
    except ValueError:denied.append('native_same_tick')
    else:raise AssertionError('native fabricated source accepted')
    a,src,ff,spikes=se.packets((bad,));args=(a[None],src[None],ff[None],spikes[None],loop.last_features[64:128][None],torch.tensor([True]))
    try:encode_corrected(loop,*args)
    except ValueError:denied.append('batch_same_tick')
    else:raise AssertionError('corrected fabricated source accepted')
    core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    return dict(seed=seed,ticks=ticks,classes=classes,results=results,denials=denied,rollback=True,gate=any(k!='zonal' for k in classes) and len(denied)==2)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P196_population_event_guard',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
