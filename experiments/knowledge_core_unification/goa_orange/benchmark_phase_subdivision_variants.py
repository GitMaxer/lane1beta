"""Fixed source-only comparison: local extrema reuse and active facet policy."""
import argparse,json
from pathlib import Path
import numpy as np
from . import benchmark_triangle_transport as prep
from .benchmark_nonlinear_phase_constraints import SEEDS,DEPTHS,CAPS,tasks
from .triangle_transport import encode_source,triangular_envelope
from .nonlinear_phase_constraints import refine_phase_constraints,evaluate_point
from .prepare_chain_shards import file_hash

def case(root,m):
    path=root/m['source_path'];assert file_hash(path)==m['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/m['fit_path'];assert file_hash(p)==m['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_id'])
    mu,scale,_,fi,maps,_=prep.fit_maps(s['fit_x'],Y,s['fit_g']);p,x=encode_source(s['held_x'],mu,scale);F=x.shape[1]//2;t,_,_=tasks(maps,fi,Y,m['seed']+m['source']*100003);rows=[]
    for dep in DEPTHS:
      for i in np.linspace(0,len(x)-1,8,dtype=int):
        cell=triangular_envelope(p[i],(dep,)*F,engine='vectorized')
        for name,ps,_ in t:
            old=refine_phase_constraints(cell,ps,caps=CAPS);cached=refine_phase_constraints(cell,ps,caps=CAPS,cached=True);active=refine_phase_constraints(cell,ps,caps=CAPS,active=True);truth=evaluate_point(x[i],ps)
            for k,(a,b,c) in enumerate(zip(old,cached,active,strict=True)):
                assert (a.status,a.evaluated_nodes,a.split_nodes,a.all_leaves,a.none_leaves,a.unresolved_leaves)==(b.status,b.evaluated_nodes,b.split_nodes,b.all_leaves,b.none_leaves,b.unresolved_leaves)
                for z in (a,b,c):
                    if z.status!='unresolved':assert truth==(z.status=='all_satisfy')
                rows.append(dict(dataset=m['dataset'],seed=m['seed'],source=m['source'],depth=dep,held_index=int(i),task=name,cap=CAPS[k],status=a.status,cached_status=b.status,active_status=c.status,nodes=a.evaluated_nodes,cached_nodes=b.evaluated_nodes,active_nodes=c.evaluated_nodes,ms=a.elapsed_ms,cached_ms=b.elapsed_ms,active_ms=c.elapsed_ms,frontier_bytes=a.frontier_bytes,cached_frontier_bytes=b.frontier_bytes,active_frontier_bytes=c.frontier_bytes,exact_full_true=truth))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:
        if c['source']!=SEEDS[c['dataset']].index(c['seed'])%3:continue
        rows.extend(case(a.shards,c))
    print(json.dumps(dict(version='goa.phase-subdivision-variant.v1',rows=rows),sort_keys=True,allow_nan=False))
