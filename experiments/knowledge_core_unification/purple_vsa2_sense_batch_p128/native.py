"""Actual P127 source queries, batch-local HKB page reconstructions."""
import argparse,json,random,time,statistics
from pathlib import Path
from hashlib import sha256
import numpy as np
from .fixture import fixture
from .batch import Batch
from ..purple_vsa2_sense_hkb_query_p127.native import SCOPES_LIST,PREDS,CHANGE
from ..purple_vsa2_sense_hkb_query_p127.bridge import Reader
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10457,10459)

def trial(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    owner,reader,queries,apply,fact=fixture(core,seed)
    def run(reader):
        return {key:apply(reader,c,SCOPES_LIST[key[2]]) for key,c in queries.items()}
    def parity(a,b):
        for k,r in a.items():
            s=b[k]
            assert (r.status,r.candidate_status,r.key,r.identity,r.frame)==(s.status,s.candidate_status,s.key,s.identity,s.frame)
            if r.field is not None:np.testing.assert_allclose(r.field,s.field,rtol=0.,atol=1e-8)
            else:assert s.field is None
    def benchmark(reader):
        timing={m:[] for m in ("direct","bulk_svd","pageplan")};metrics={};reference=run(reader)
        rng=random.Random(seed)
        for rep in range(3):
            modes=list(timing);rng.shuffle(modes)
            for mode in modes:
                t=time.perf_counter()
                if mode=="direct":r=run(reader)
                else:
                    batch=Batch(reader,mode)
                    with batch as view:r=run(view)
                    metrics[mode]=batch.metrics()
                    assert not batch.a._decoded and not batch.b._decoded
                    key=next(x.key for x in r.values() if x.status=="observed_in_scope")
                    assert batch.a.recover(key)[0]=="stale_batch"
                timing[mode].append(time.perf_counter()-t)
                parity(reference,r)
        return reference,{k:statistics.median(v) for k,v in timing.items()},metrics
    before,bt,bm=benchmark(reader)
    i,j,k=CHANGE;A=queries[i,j,k,0]
    owner.revise((fact(i,j,k,0,1,"replacement"),fact(i,j,k,1,1,"replacement")),expected_digest=owner.digest())
    assert apply(reader,A,"plain").status=="stale_owner"
    current=Reader.compile(owner,PREDS,expected_owner=owner.digest())
    after,at,am=benchmark(current)
    for key,r in after.items():
        if key[:3]==CHANGE:
            assert r.identity=="replacement" and r.field!=before[key].field
        else:parity({key:r},{key:before[key]})
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==start
    return dict(seed=seed,physical_ticks=0,queries=len(queries),before=bt,after=at,before_batch=bm,after_batch=am,
                direct_recover_calls_per_width=sum(r.status=="observed_in_scope" for r in before.values()),
                exact_factual_parity=True,stale_batch_refusal=True,stale_owner_refusal=True,
                gate=all(t["direct"]>=1.2*t["bulk_svd"] for t in (bt,at)),
                pageplan_gate=all(t["bulk_svd"]>t["pageplan"] for t in (bt,at)))

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=trial(core,seed);out[str(seed)]=r;print(r,flush=True)
            a.out.write_text(json.dumps(dict(scope="P128_actual_source_batch_HKB",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
