"""Numerical LP proposes exact rational dual witnesses on fixed source-only sample."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from . import benchmark_triangle_transport as prep
from .benchmark_cross_target_constraints import constraints,full_truth
from .triangle_transport import AffineImage,triangle_cell,box_cell,simplex_box,triangular_envelope,encode_source
from .cross_target_constraints import decide_images,lp_none_certificate
from .prepare_chain_shards import file_hash

def case(root,m):
    path=root/m['source_path'];assert file_hash(path)==m['source_sha']
    with np.load(path,allow_pickle=False)as f:s={k:f[k]for k in f.files}
    p=root/m['fit_path'];assert file_hash(p)==m['fit_sha']
    with np.load(p,allow_pickle=False)as f:Y=f['y'];assert np.array_equal(f['ids'],s['fit_id'])
    mu,scale,_,fi,maps,_=prep.fit_maps(s['fit_x'],Y,s['fit_g']);p,x=encode_source(s['held_x'],mu,scale);F=x.shape[1]//2;lo,hi=simplex_box(F);tasks=constraints(np.column_stack(tuple(fi@m[0]+m[1]for m in maps)));y=np.column_stack(tuple(x@m[0]+m[1]for m in maps));rows=[]
    # Fixed 4 equally spaced row indices, all six tasks, all depths/codecs.
    # No held truth target or activity used in selecting this audit.
    for i in np.linspace(0,len(x)-1,4,dtype=int):
      for depth in (2,4,6):
       for codec in ('triangle','box'):
        cell=triangle_cell(triangular_envelope(p[i],(depth,)*F),str(s['held_id'][i]))if codec=='triangle'else box_cell(x[i].reshape(F,2),(depth,)*F,lo,hi,str(s['held_id'][i]))
        ims=tuple(AffineImage(cell,m[0],m[1])for m in maps)
        for task,C,t in tasks:
            start=perf_counter();bank=decide_images(ims,C,t,rational_audit=True);bankms=1000*(perf_counter()-start)
            for common in (False,True):
                start=perf_counter();z=lp_none_certificate(ims,C,t,common_source=common);ms=1000*(perf_counter()-start);truth=full_truth(y[i],C,t)
                if z.status=='none_satisfy' and truth:raise ArithmeticError('false LP certificate')
                b=bank['joint' if common else 'independent_chart']
                if b.status=='none_satisfy' and z.status!='none_satisfy':raise ArithmeticError('exact bank certificate missed in LP audit')
                rows.append(dict(dataset=m['dataset'],seed=m['seed'],source=m['source'],row=int(i),codec=codec,depth=depth,task=task,common_source=common,bank_status=b.status,lp_status=z.status,lp_weights=z.weights,lp_denominator=z.denominator,lp_lower=z.lower_bound,lp_objective=z.solver_objective,full_true=truth,bank_ms=bankms,lp_ms=ms))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[]
    for c in m['cases']:
        rows.extend(case(a.shards,c));print(c['dataset'],c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.constraint-lp-audit.v1',rows=rows),sort_keys=True,allow_nan=False))
