"""Steady-state prediction kernel, paired dense vs compiled sparse union.

Both paths use the same frozen experts, same anchor stores, same output
matrix; only the number of measured pair coordinates differs. Excludes
ticket/checkpoint/learning costs. CPU microbenchmark, not a native speedup.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from morphogenesis import restore, design, pair_codes
from morphogenesis_audit import Generator, SEEDS


def run(seed,roles,checkpoint_dir):
    path=Path(checkpoint_dir)/f"{seed}-final.json"
    blob=path.read_bytes();p=json.loads(blob)
    model=restore(blob,expected_digest=p["sha256"],role_snapshot=p["payload"]["role_snapshot"])
    schema=model.models[0].schema
    # Fresh geometry seeds and identities, never fitted by this checkpoint.
    g=Generator(seed+9000,roles)
    worlds=[g.world("A",n=80)[:2] for _ in range(5)]
    def predict(dense):
        cols=tuple(range(schema.count)) if dense else model.cols
        ix=schema._all_ix if dense else model.indices
        results=[]
        for store,bindings in worlds:
            q=np.asarray([pair_codes(schema,store,b,ix) for b in bindings],dtype=np.int16)
            x=design(q,cols,model.features,schema.step)
            results.append(np.concatenate([m.predict_design(x[:,i]) for m,i in zip(model.models,model.model_cols)],axis=1))
        return np.vstack(results)
    a=predict(False);b=predict(True)
    assert np.array_equal(a,b)
    times={False:[],True:[]}
    for i in range(5):
        for dense in (False,True) if i%2==0 else (True,False):
            t=time.perf_counter_ns();p=predict(dense);times[dense].append(time.perf_counter_ns()-t)
            assert np.array_equal(p,a)
    sparse=int(np.median(times[False]));dense=int(np.median(times[True]))
    return dict(seed=seed,roles=roles,events=len(a),experts=len(model.models),full_pairs=schema.count,
                sparse_union=len(model.cols),motif_features=sum(len(f)>1 for f in model.features),
                sparse_ns=sparse,dense_ns=dense,speed_ratio=dense/sparse,
                sparse_repeats=times[False],dense_repeats=times[True],exact_prediction_rows=len(a),
                active_primitive_counts=[len({j for f in m.features for j in f}) for m in model.models],
                sparse_pair_products=len(a)*len(model.cols),dense_pair_products=len(a)*schema.count)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--checkpoint-dir",required=True);a=p.parse_args()
    trials=[run(s,r,a.checkpoint_dir) for s,r in [(s,8) for s in SEEDS]+[(1381,32)]]
    Path(a.out).write_text(json.dumps(dict(schema="rfc14-steady-kernel-v1",trials=trials),indent=2,allow_nan=False))
    print(json.dumps(trials,indent=2))
