"""M291 exact batched current-source temporal forecast. No FP reassociation.
Current owner digest at batch boundaries, each actual step immutable snapshot
admission. Benchmark actual HKB source data; timings detached CPU only.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows
from .benchmark_grouped_temporal_composition import sequences,temporal_models
from .temporal_forecast_lease import TemporalForecastLease
from ..global_merge.experience_core import ExperienceCore

def run(seed,seq):
    owner,models,by_pred,preds,z,q,w,sets,fi,ca,he,receipts=temporal_models(seed,seq);g=owner.digest();p=TemporalForecastLease(owner,models[preds[0]],expected_generation=g);snapshot=owner.snapshot()
    t=time.perf_counter();scalar=[p.read(owner,x,expected_generation=g,horizon=3) for x in q];cold=time.perf_counter()-t;t=time.perf_counter();batch=p.read_many(owner,q,expected_generation=g,horizon=3);fast=time.perf_counter()-t;exact=0;hashes=0
    for a,b in zip(scalar,batch):
        assert (a.generation,a.model_pin,a.query_sha256)==(b.generation,b.model_pin,b.query_sha256) and not b.execution_permitted
        for x,y in zip(a.steps,b.steps):
            np.testing.assert_array_equal(x.state,y.state);assert (x.input_sha256,x.output_sha256,x.chain_sha256)==(y.input_sha256,y.output_sha256,y.chain_sha256);exact+=x.state.size;hashes+=3
    assert owner.snapshot() is snapshot;refusals=0
    for c,gen in [(ExperienceCore.restore(snapshot),g),(owner,'0'*64)]:
        try:p.read_many(c,q[:2],expected_generation=gen,horizon=3)
        except ValueError:refusals+=1
        else:raise AssertionError('foreign or stale batch admitted')
    owner.revise(revocations=(by_pred[preds[0]][0],),expected_digest=g)
    try:p.read_many(owner,q[:2],expected_generation=owner.digest(),horizon=3)
    except ValueError:refusals+=1
    else:raise AssertionError('revoked batch admitted')
    return dict(seed=seed,held_sequences=len(q),source_receipts=len(receipts),exact_coords=exact,exact_hashes=hashes,scalar_seconds=cold,batch_seconds=fast,speedup=cold/fast,refusals=refusals)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--limit',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rs,manifest=rows(a.assets,a.limit);seq=sequences(rs);panels=[]
    for seed in (291101,291111,291121):
        q=run(seed,seq);panels.append(q);print(q,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual temporal HKB source forecast batch, exact per-row arithmetic and chain identity, current owner checks, detached CPU only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,total_sequences=len(seq),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
