"""Strong exact incrementally revisable dense-pair comparator."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from itertools import combinations
import numpy as np
from .factorized_relation_atlas import FactorizedAtlas,DenseSumAtlas,ObservedEndpoint,HybridMaskedAtlas,exact_candidate_equal
from .benchmark_factorized_relation_atlas import MODES,availability,build_records
from .benchmark_relation_orientation import normalization
from .prepare_chain_shards import file_hash

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];hashes=s['fit_hash'];mg=5 if len(set(g))>=20 else 3;rows=[]
    for mode in MODES:
        keep=availability(X,g,a,mode,meta['seed']);norm=normalization(X[keep],Y[keep],g[keep]);rr=build_records(X[keep],Y[keep],g[keep],a[keep],meta['source'],meta['target'],hashes[keep],norm);t=perf_counter();f=FactorizedAtlas(rr,mg);fms=1000*(perf_counter()-t);t=perf_counter();d=DenseSumAtlas(rr,mg);dms=1000*(perf_counter()-t);t=perf_counter();h=HybridMaskedAtlas(rr,mg);hms=1000*(perf_counter()-t);keys=tuple(combinations(f.contexts,2));parity=0;times=[]
        for m in (f,d,h):
            tt=[]
            for ev in (False,True):
                t=perf_counter()
                for _ in range(5):
                    for k in keys:m.query(*k,with_evidence=ev)
                tt.append(1000*(perf_counter()-t)/(5*len(keys)))
            times.append(tt)
        for k in keys:z=f.query(*k);assert exact_candidate_equal(z,d.query(*k))and exact_candidate_equal(z,h.query(*k));parity+=2
        fm=f.model_bytes;dm=d.model_bytes;hm=h.model_bytes;rr=list(rr);updates=[];before={k:f.query(*k)for k in keys}
        for step in range(12):
            i=(step*7)%len(rr);old=rr[i];x=list(old.coordinate);x[step%len(x)]=1e-22 if step==1 else x[step%len(x)]+.125
            new=ObservedEndpoint(old.actor,old.context,old.source_sha,sha256((old.target_sha+str(step)).encode()).hexdigest(),tuple(x));t=perf_counter();a1=f.revise_value(old,new);ft=1000*(perf_counter()-t);t=perf_counter();a2=d.revise_value(old,new);dt=1000*(perf_counter()-t);t=perf_counter();a3=h.revise_value(old,new);ht=1000*(perf_counter()-t);rr[i]=new
            changed=0
            for k in keys:
                z=f.query(*k);assert exact_candidate_equal(z,d.query(*k))and exact_candidate_equal(z,h.query(*k));parity+=2
                if old.context not in k or old.actor not in z.actors:assert exact_candidate_equal(z,before[k])
                if z!=before[k]:changed+=1
                before[k]=z
            updates.append(dict(step=step,changed_context=old.context,changed_relations=changed,fac_update_ms=ft,dense_update_ms=dt,hybrid_update_ms=ht,hybrid_changed_sum_slots=a3['changed_sum_slots'],hybrid_changed_raw_slots=a3['changed_raw_slots'],fac_changed_sum_slots=a1['changed_sum_slots'],dense_changed_sum_slots=a2['changed_sum_slots'],fac_rescaled_slots=a1['rescaled_sum_slots'],dense_rescaled_slots=a2['rescaled_sum_slots'],rescaled_coordinates=a1['rescaled_coordinates']))
        rows.append(dict(seed=meta['seed'],source=meta['source'],mode=mode,fac_model_bytes=fm,dense_sum_model_bytes=dm,hybrid_model_bytes=hm,hybrid_setup_ms=hms,hybrid_query_ms=times[2][0],hybrid_receipt_ms=times[2][1],manifest_bytes=f.manifest_bytes,mask_cache_bytes=f.mask_cache_bytes,fac_setup_ms=fms,dense_setup_ms=dms,fac_query_ms=times[0][0],fac_receipt_ms=times[0][1],dense_query_ms=times[1][0],dense_receipt_ms=times[1][1],exact_pair_checks=parity,updates=updates))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:rows.extend(case(a.shards,c))
    print(json.dumps(dict(version='goa.factorized-relation-revision.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
