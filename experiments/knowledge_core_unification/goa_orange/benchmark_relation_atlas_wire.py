"""Actual canonical packed numerical payload and detached exact restore."""
import argparse,json
from pathlib import Path
from time import perf_counter
from itertools import combinations
import numpy as np
from .factorized_relation_atlas import HybridMaskedAtlas,DenseAtlas,exact_candidate_equal
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas
from .benchmark_factorized_relation_atlas import availability,build_records,MODES
from .benchmark_relation_orientation import normalization
from .prepare_chain_shards import file_hash

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];rows=[]
    for mode in MODES:
        mask=availability(X,g,a,mode,meta['seed']);norm=normalization(X[mask],Y[mask],g[mask]);rr=build_records(X[mask],Y[mask],g[mask],a[mask],meta['source'],meta['target'],s['fit_hash'][mask],norm);mg=5 if len(set(g))>=20 else 3
        for arm,m in [('packed',HybridMaskedAtlas(rr,mg,hybrid=False)),('hybrid',HybridMaskedAtlas(rr,mg)),('dense',DenseAtlas(rr,mg))]:
            t=perf_counter();cap=pack_numeric_atlas(m);packms=1000*(perf_counter()-t);t=perf_counter();cold=restore_numeric_atlas(cap.wire,cap.sha);restorems=1000*(perf_counter()-t);keys=tuple(combinations(m.contexts,2))
            assert all(exact_candidate_equal(m.query(*k),cold.query(*k))for k in keys);assert pack_numeric_atlas(cold)==cap
            rows.append(dict(seed=meta['seed'],source=meta['source'],mode=mode,arm=arm,payload_bytes=cap.payload_bytes,manifest_bytes=cap.manifest_bytes,wire_bytes=len(cap.wire),pack_ms=packms,restore_ms=restorems,exact_pair_checks=len(keys),capsule_sha=cap.sha))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:rows.extend(case(a.shards,c))
    print(json.dumps(dict(version='goa.relation-atlas-wire.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
