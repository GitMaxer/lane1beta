"""Actual endpoint inventories, controlled fragmented→complete→fragmented
availability; exact adaptive mutable representation switch."""
import argparse,json
from pathlib import Path
from time import perf_counter
from itertools import combinations
import numpy as np
from .benchmark_factorized_relation_atlas import availability,build_records
from .benchmark_relation_orientation import normalization
from .factorized_relation_atlas import HybridMaskedAtlas,DenseAtlas,exact_candidate_equal
from .relation_availability import choose_migration_storage,migrate_numeric,MutableDenseRelationAtlas
from .relation_atlas_wire import pack_numeric_atlas,restore_numeric_atlas
from .prepare_chain_shards import file_hash

def case(root,meta):
    path=root/meta['source_file'];assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/meta['fit_target'];assert file_hash(p)==meta['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_ids'])
    X=s['fit_x'];g=s['fit_g'];a=s['fit_a'];mask=availability(X,g,a,'random30',meta['seed']+700001);norm=normalization(X[mask],Y[mask],g[mask]);mg=5 if len(set(g))>=20 else 3
    full=build_records(X,Y,g,a,meta['source'],meta['target'],s['fit_hash'],norm);initial=tuple(v for v,k in zip(full,mask,strict=True)if k);choice=choose_migration_storage(HybridMaskedAtlas(initial,mg),known_records=initial);rows=[];before=choice.model;old=initial
    for label,new in [('restore_actual',full),('fragment_again',initial)]:
        t=perf_counter();patched,stats=migrate_numeric(before,old,new,known_records=new);patchms=1000*(perf_counter()-t);t=perf_counter();after=choose_migration_storage(patched,known_records=new);selectms=1000*(perf_counter()-t);oracle=DenseAtlas(new,mg);keys=tuple(combinations(oracle.contexts,2));cap=pack_numeric_atlas(after.model);cold=restore_numeric_atlas(cap.wire,cap.sha)
        assert all(exact_candidate_equal(after.model.query(*k),oracle.query(*k))and exact_candidate_equal(cold.query(*k),oracle.query(*k))for k in keys)
        no_operands=choose_migration_storage(patched)
        rows.append(dict(seed=meta['seed'],source=meta['source'],step=label,before_kind=choice.kind,patched_kind=type(patched).__name__,after_kind=after.kind,before_model_bytes=before.model_bytes,after_model_bytes=after.model.model_bytes,after_capsule_bytes=len(cap.wire),candidates=after.candidates,without_retained_operands_kind=no_operands.kind,without_retained_operands_unavailable=no_operands.unavailable,old_endpoint_count=len(old),new_endpoint_count=len(new),old_operand_bytes=sum(96+4+len(v.context.encode())+len(v.coordinate)*8 for v in old),new_operand_bytes=sum(96+4+len(v.context.encode())+len(v.coordinate)*8 for v in new),exact_pairs=2*len(keys),eligible_pairs=oracle.pair_count,affected_actors=stats.affected_actors,changed_classes=stats.changed_classes,changed_pair_slots=stats.changed_pair_slots,patch_ms=patchms,select_ms=selectms,execution_permitted=False))
        before=after.model;choice=after;old=new
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:rows.extend(case(a.shards,c))
    print(json.dumps(dict(version='goa.mutable-relation-availability-switch.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
