import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .subspace import Subspace
from ..purple_vsa2_native_projector_p142.native import run as p142run
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10639,10643)
ARMS=('stock','mean','pooled','opposite')
def run(core,seed,arm,torch):
    import ziwago.cortex.spiking_language as mod
    loop=core.spiking_language_loop;cls=type(loop);learn0=cls.learn;update0=mod._update_projector
    current=None;R=Subspace(arm);receipt=[]
    def learn(self,cortical_out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal current
        if self is not loop:return learn0(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        assert current is None;current='eos' if int(target_token)==int(core.eos_token_id) else 'content'
        try:return learn0(self,cortical_out,target_token,token_ids,task_modulation,modulators)
        finally:current=None
    def update(weights,features,error,gain,**kwargs):
        assert current is not None and kwargs.get('optimizer','sgd')=='sgd'
        e=R.credit(features,current);bound=float(features.norm()*error.norm())*float(gain)
        raw,applied=update0(weights,e,error,gain,**kwargs)
        assert abs(raw-bound)<=max(1e-6,1e-5*bound)
        receipt.append((raw,applied,bound));return raw,applied
    cls.learn=learn;mod._update_projector=update
    try:r=p142run(core,seed,'freeze',torch)
    finally:cls.learn=learn0;mod._update_projector=update0
    assert len(receipt)==sum(v['updates'] for v in r['credit'].values())
    r['arm']=arm;r['residual']=dict(records=R.records,counts=R.counts,applied=sum(x['applied'] for x in R.records),raw_sum=sum(x[0] for x in receipt),applied_sum=sum(x[1] for x in receipt),bound_sum=sum(x[2] for x in receipt))
    return r
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,a.arm,torch);a.out.write_text(json.dumps(dict(scope='P154_native_phase_subspace',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
