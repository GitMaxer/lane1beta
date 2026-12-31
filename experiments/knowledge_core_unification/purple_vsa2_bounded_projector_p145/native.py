"""Native local projector norm cap; matched actual P132/P142 acquisition."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .bound import preview
from ..purple_vsa2_native_projector_p142.native import run as p142run
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10481,10487,10561,10567)
def run(core,seed,arm,torch):
    import ziwago.cortex.spiking_language as module
    original=module._update_projector;records=[]
    def bounded(weights,features,error,gain,**kwargs):
        if kwargs.get("optimizer","sgd")!="rmsprop":
            return original(weights,features,error,gain,**kwargs)
        assert kwargs.get("weight_decay",0.)==0.
        state=kwargs["rms_state"];decay=float(kwargs.get("rms_decay",.99));eps=float(kwargs.get("rms_eps",1e-4))
        scaled,next_state,bound,scale=preview(weights,features,error,gain,state,decay,eps)
        raw,applied=original(weights,features,error,scaled,**kwargs)
        assert torch.equal(state,next_state)
        assert raw<=bound+max(1e-6,1e-5*bound)
        records.append(dict(scale=scale,sgd_bound=bound,raw=raw,applied=applied))
        return raw,applied
    if arm=="bounded":module._update_projector=bounded
    try:r=p142run(core,seed,"rmsfreeze" if arm=="bounded" else "freeze",torch)
    finally:module._update_projector=original
    r["arm"]=arm
    if arm=="bounded":
        assert len(records)==sum(s["updates"] for s in r["credit"].values())
    r["bound_receipt"]=dict(events=len(records),min_scale=min((x["scale"] for x in records),default=None),
                            median_scale=float(np.median([x["scale"] for x in records])) if records else None,
                            stock_bound_sum=sum(x["sgd_bound"] for x in records),
                            raw_sum=sum(x["raw"] for x in records),applied_sum=sum(x["applied"] for x in records),
                            max_ratio=max((x["raw"]/max(x["sgd_bound"],1e-12) for x in records),default=None))
    return r
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--seed",type=int,choices=SEEDS,required=True);p.add_argument("--arm",choices=("bounded","sgd"),required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        r=run(core,seed,a.arm,torch)
        a.out.write_text(json.dumps(dict(scope="P145_norm_bounded_native_RMSProp",runtime=runtime,assets=ASSETS,seeds={str(seed):r}),sort_keys=True,indent=2,allow_nan=False)+"\n")
    finally:core.close()
if __name__=="__main__":main()
