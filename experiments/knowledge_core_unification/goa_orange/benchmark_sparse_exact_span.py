"""FIT-only exact observed source span for every selected real sparse map."""
import argparse,json
from pathlib import Path
import numpy as np
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA
from .sparse_observed_map import fit_sparse_family,choose_sparse_control
from .benchmark_sparse_downstream import BLOCKS,CONFIGS,METHODS
from .observed_span import select_witness_span

def run(root):
    m=json.loads((root/"manifest.json").read_bytes())
    if m["descriptor_sha"]!=DESCRIPTOR_SHA:raise ValueError("pinned descriptors")
    rows=[]
    for meta in m["cases"]:
        pp=root/meta["public"]
        if file_hash(pp)!=meta["public_sha"]:raise ValueError("FIT shard")
        # No held input/target opened or needed: geometry source support.
        with np.load(pp,allow_pickle=False)as z:X,Y,g=(z["fit2_"+k]for k in ("x","y","g"))
        fam=fit_sparse_family(X,Y,g,BLOCKS,sizes=(1,2,3),ranks=(1,2,3,4,6))
        for b,r in CONFIGS:
            for method in METHODS:
                model=choose_sparse_control(fam,b,r,method=method,seed=meta["seed"])
                W=np.zeros((12,model.model.effective_rank))
                W[list(model.selected_coordinates)]=model.model.P/model.source_scale[:,None]
                # Exact actually required input block span; no assumed
                # access to other axes, no input mean filling.
                blocks=tuple(BLOCKS[j]for j in model.selected_blocks)
                plan=select_witness_span(np.zeros((0,12)),W,blocks,budget=len(model.selected_coordinates))
                assert plan.exact_rank==model.model.effective_rank
                assert not np.any(W[[j for j in range(12)if j not in model.selected_coordinates]])
                rows.append(dict(seed=meta["seed"],device=meta["source"],blocks=b,rank=r,method=method,
                    map_digest=model.digest,source_coordinates=len(model.selected_coordinates),
                    exact_required_coordinates=len(plan.coordinate_indices),exact_output_rank=plan.exact_rank,
                    unknown_target_rank=model.model.unknown_target_rank,execution_permitted=False))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--shards",type=Path,required=True);a=p.parse_args()
    print(json.dumps(dict(version="goa.sparse-exact-span.v1",rows=run(a.shards)),sort_keys=True,indent=2))
