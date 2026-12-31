"""Existing native readout optimizer and targeted representation protection."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import trial,OLD,STATES
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10481,10487)
ARMS=("rmsprop","freeze","rmsfreeze")
def run(core,seed,arm,torch):
    loop=core.spiking_language_loop
    loop.projector_optimizer="rmsprop" if arm in ("rmsprop","rmsfreeze") else "sgd"
    if arm in ("freeze","rmsfreeze"):
        loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
    assert loop.projector_updates_enabled
    config=dict(optimizer=loop.projector_optimizer,representation_updates=bool(loop.representation_updates_enabled),
                mesh_updates=bool(loop.mesh_synapse_updates_enabled),projector_updates=bool(loop.projector_updates_enabled),
                learning_rate=float(loop.learning_rate),rms_decay=float(getattr(loop,"projector_rms_decay",.99)),
                rms_eps=float(getattr(loop,"projector_rms_eps",1e-4)))
    cls=type(loop);original=cls.learn
    stats={k:dict(calls=0,updates=0,eventless=0,ticks=0,readout_applied_delta_norm=0.,
                  mesh_vector_delta=0.,temporal_delta=0.,mesh_update_norm=0.) for k in ("content","eos")}
    def measured(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        r=original(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        if self is not loop:return r
        k="eos" if int(target_token)==int(core.eos_token_id) else "content";s=stats[k]
        s["calls"]+=1;s["updates"]+=bool(r.get("updated"));s["eventless"]+=r.get("skip_reason")=="no_mesh_winner_event"
        s["ticks"]+=len(tuple(getattr(cortical_out,"zone_event_frames",())))
        for key,metric in (("readout_applied_delta_norm","readout_applied_delta_norm"),
                           ("mesh_vector_delta","mesh_vector_encoder_applied_delta_norm"),
                           ("temporal_delta","temporal_encoder_applied_delta_norm"),("mesh_update_norm","mesh_update_norm")):
            s[key]+=float(r.get(metric,0.))
        return r
    cls.learn=measured
    try:r=trial(core,seed,torch)
    finally:cls.learn=original
    assert sum(s["updates"] for s in stats.values())==sum(w["spiking_token_updates"] or 0 for w in r["waves"])
    if arm in ("freeze","rmsfreeze"):
        assert all(s["mesh_vector_delta"]==s["temporal_delta"]==s["mesh_update_norm"]==0. for s in stats.values())
    norms={}
    for t in sorted({p[1] for p in OLD}|{p[2] for p in STATES}):
        i=int(core.encode_text(t)[0]);norms[t]=float(loop.w_projector[:,loop.token_to_col[i]].detach().float().norm())
    norms["EOS"]=float(loop.w_projector[:,loop.token_to_col[int(core.eos_token_id)]].detach().float().norm())
    return dict(arm=arm,config=config,credit=stats,column_norms=norms,**r)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=ARMS,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=run(core,seed,a.arm,torch)
        a.out.write_text(json.dumps(dict(scope="P142_existing_native_projector",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()
