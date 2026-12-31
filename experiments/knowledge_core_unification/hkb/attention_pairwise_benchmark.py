"""Wave17: matched stock vs pairwise rank certificate, zero native ticks."""
import argparse, json, random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from .attention_native import ASSETS, SEEDS, corpus, acquire, PLACE, SENSOR, ROLES
from .attention import Reader
from .contract import require
from ..hmce.vsa2_projector.resonant_binding import MetabolicState

def run(core,seed):
    from ziwago.organism.trainer_handoff import data_sha256
    def clock(): return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def pin(): return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    batch,pointsha=corpus(core,seed)
    owner,_=acquire(batch)
    initial,ownerpin,start=pin(),owner.digest(),clock()
    r=Reader(owner,SENSOR,PLACE,"sense",*ROLES,seed=seed,max_width=256)
    high,low=MetabolicState(1.,0.),MetabolicState(.5,0.)
    results={name:Counter() for name in ("independent","pairwise")}
    times={name:[] for name in results}
    ordermatch=fullcheck=recovered=0
    for j,(_,sha,point,_,label) in enumerate(batch[3]):
        obs=r.capture(point,sha)
        expected=r.read(obs,high,expected_pin=obs.pin,order="full")
        full=r.read(obs,high,expected_pin=obs.pin,certificate="pairwise")
        require((expected.status,expected.candidate,expected.proof)==(full.status,full.candidate,full.proof),"full mismatch")
        fullcheck+=1
        decisions={}
        # Alternate order to distribute warm-cache effects.
        modes=("independent","pairwise") if j%2==0 else ("pairwise","independent")
        for mode in modes:
            t=perf_counter(); d=r.read(obs,low,expected_pin=obs.pin,certificate=mode); dt=1000*(perf_counter()-t)
            decisions[mode]=d
            if d.decoded_pages: times[mode].append(dt)
            results[mode][d.status]+=1
            if d.candidate is not None:
                require(d.candidate[5]==label,"wrong label")
            if d.status!="deferred":
                require((d.status,d.candidate,d.proof)==(expected.status,expected.candidate,expected.proof),"unsafe prefix")
                ordermatch+=1
        a,b=(decisions[m] for m in ("independent","pairwise"))
        if a.status!="deferred": require(a==b,"independent decision changed")
        if a.status=="deferred" and b.candidate is not None: recovered+=1
    require(clock()==start and pin()==initial and owner.digest()==ownerpin,"mutation")
    return dict(seed=seed,points_sha=pointsha,runtime_sha=initial,owner_sha=ownerpin,clock=start,
                exact_full_checks=fullcheck,nondeferred_full_parity=ordermatch,recovered=recovered,
                statuses={k:dict(v) for k,v in results.items()},
                routed_ms_p50={k:median(v) if v else None for k,v in times.items()},rollback_exact=True)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser(); p.add_argument("--assets",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS);a=p.parse_args()
    torch.set_num_threads(1);out=[]
    for seed in a.seeds:
        with TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/"data"/"gpt2";folder.mkdir(parents=True)
            for name,digest in ASSETS.items():
                raw=(a.assets/"data"/"gpt2"/name).read_bytes();require(sha256(raw).hexdigest()==digest,"BPE pin")
                (folder/name).write_bytes(raw)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
            try: result=run(core,seed)
            finally: core.close()
            out.append(result);print(result,flush=True)
            a.out.write_text(json.dumps(dict(assets=ASSETS,torch=torch.__version__,numpy=np.__version__,native_activation=False,runs=out),sort_keys=True,indent=2,allow_nan=False)+"\n")
if __name__=="__main__": main()
