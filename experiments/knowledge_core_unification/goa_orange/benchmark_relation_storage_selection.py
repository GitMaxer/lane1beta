"""Explicit memory-first exact storage selection (no predictive policy tuning)."""
import argparse,json
from pathlib import Path
from time import perf_counter
from itertools import combinations
import numpy as np
from .factorized_relation_atlas import select_minimum_storage,DenseAtlas
from .benchmark_factorized_relation_atlas import availability,build_records,MODES
from .benchmark_relation_orientation import normalization
from .prepare_chain_shards import file_hash

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];r=[]
    for mode in MODES:
        mask=availability(X,g,a,mode,meta['seed']);norm=normalization(X[mask],Y[mask],g[mask]);rr=build_records(X[mask],Y[mask],g[mask],a[mask],meta['source'],meta['target'],s['fit_hash'][mask],norm);mg=5 if len(set(g))>=20 else 3;dense=DenseAtlas(rr,mg);keys=tuple(combinations(dense.contexts,2))
        for mutable in (False,True):
            t=perf_counter();choice=select_minimum_storage(rr,mg,mutable=mutable);ms=1000*(perf_counter()-t);m=choice.model
            for k in keys:assert m.query(*k)==dense.query(*k)
            t=perf_counter()
            for _ in range(5):
                for k in keys:m.query(*k)
            queryms=1000*(perf_counter()-t)/(5*len(keys));r.append(dict(seed=meta['seed'],source=meta['source'],mode=mode,mutable=mutable,selected=choice.kind,candidate_bytes=choice.candidate_bytes,model_bytes=m.model_bytes,manifest_bytes=m.manifest_bytes,mask_cache_bytes=m.mask_cache_bytes,setup_ms=ms,query_receipt_ms=queryms,pair_checks=len(keys)))
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:rows.extend(case(a.shards,c))
    print(json.dumps(dict(version='goa.relation-storage-selection.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
