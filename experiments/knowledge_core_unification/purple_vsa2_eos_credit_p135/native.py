"""Existing native SLL matched-time task modulation ablation."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import trial
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10481,10487)
ARMS=("stock","eos25","uniform625")
def run(core,seed,arm,torch):
    loop=core.spiking_language_loop;cls=type(loop);original=cls.learn
    stats={k:dict(calls=0,updates=0,eventless=0,ticks=0,unscaled_mod_sum=0.,applied_mod_sum=0.,updated_mod_sum=0.,
                  readout_applied_delta_norm=0.) for k in ("content","eos")}
    def wrapped(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        if self is not loop:return original(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        key="eos" if int(target_token)==int(core.eos_token_id) else "content"
        f=1. if arm=="stock" else .625 if arm=="uniform625" else .25 if key=="eos" else 1.
        mod=float(task_modulation);scaled=mod*f
        r=original(self,cortical_out,target_token,token_ids,scaled,modulators)
        c=stats[key];c["calls"]+=1;c["ticks"]+=len(tuple(getattr(cortical_out,"zone_event_frames",())))
        c["unscaled_mod_sum"]+=mod;c["applied_mod_sum"]+=scaled
        c["updates"]+=bool(r.get("updated"));c["eventless"]+=r.get("skip_reason")=="no_mesh_winner_event"
        if r.get("updated"):
            c["updated_mod_sum"]+=scaled;c["readout_applied_delta_norm"]+=float(r.get("readout_applied_delta_norm",0.))
        return r
    # Process-local temporary method instrumentation; no runtime source
    # change, no state attribute, invokes exact native learning rule.
    cls.learn=wrapped
    try:r=trial(core,seed,torch)
    finally:cls.learn=original
    assert sum(c["updates"] for c in stats.values())==sum(w["spiking_token_updates"] or 0 for w in r["waves"])
    return dict(arm=arm,credit=stats,**r)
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
        a.out.write_text(json.dumps(dict(scope="P135_native_eos_credit_matched_time",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()
