"""Actual archived source lifecycle parity and separately replicated scale cost."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from .paged import PagedMemory
from ..y281.moments import TransitionMemory
from ..y281 import measure as prior
from ..y280.dynamics import contraction

def numeric_bytes(m):
    # Unique numerical arrays only; Python node/dictionary/string overhead excluded.
    arrays={id(m.theta):m.theta};stack=[m._tree];nodes=0
    while stack:
        n=stack.pop()
        if n is None:continue
        nodes+=1
        if n.moment is not None:
            for a in (n.moment.mx,n.moment.mr,n.moment.G,n.moment.C):arrays[id(a)]=a
        stack.extend((n.left,n.right))
    if hasattr(m,'_pages'):
        for page in m._pages.values():
            for e in page.values():
                for a in (e.x,e.y):
                    if a is not None:arrays[id(a)]=a
    return dict(numeric_bytes=sum(v.nbytes for v in arrays.values()),nodes=nodes,unique_arrays=len(arrays))

def scale(n,template):
    x=np.stack([template[i%len(template)][0] for i in range(n)]);y=np.stack([template[i%len(template)][1] for i in range(n)])
    leaf=TransitionMemory('synthetic-scale','g',np.eye(8),capacity=n)
    page=PagedMemory('synthetic-scale','g',np.eye(8),capacity=n,page_size=32)
    build={}
    for m,label in ((leaf,'leaf'),(page,'page')):
        t=time.perf_counter()
        for i in range(n):m.replace(f'synthetic:{i}',0,'replicated observed shape',x[i:i+1],y[i:i+1],expected_root=m.root)
        build[label]=time.perf_counter()-t
    paths={'leaf':[],'page':[],'direct':[]};maxdelta=0
    for j in range(12):
        i=(j*7919)%n;newx,newy=template[(i+1)%len(template)]
        for m,label in ((leaf,'leaf'),(page,'page')):
            t=time.perf_counter();m.replace(f'synthetic:{i}',1,'replicated observed shape',newx[None],newy[None],expected_root=m.root)
            p=m.compile(.1,expected_root=m.root);paths[label].append(time.perf_counter()-t)
            if label=='leaf':lp=p
            else:pp=p
        x[i]=newx;y[i]=newy;t=time.perf_counter()
        r=y-x;mx=x.mean(0);mr=r.mean(0);a=x-mx;b=r-mr;scale=max(float(np.mean(np.sum(a*a,axis=1))),1e-12)
        A=np.eye(8)+np.linalg.solve(a.T@a+.1*scale*np.eye(8),a.T@b);A,_,_=contraction(A);bias=mx+mr-mx@A
        paths['direct'].append(time.perf_counter()-t)
        for p in (lp,pp):
            np.testing.assert_allclose(p.A,A,atol=2e-10,rtol=1e-8);np.testing.assert_allclose(p.b,bias,atol=2e-10,rtol=1e-8)
        maxdelta=max(maxdelta,float(np.max(abs(lp.A-pp.A))),float(np.max(abs(lp.b-pp.b))))
    return dict(sources=n,build_seconds=build,median_seconds={k:statistics.median(v) for k,v in paths.items()},
                leaf=numeric_bytes(leaf),page=numeric_bytes(page),direct_projected_rows_bytes=x.nbytes+y.nbytes,
                max_plan_delta=maxdelta)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[];template=[]
    original=prior.TransitionMemory
    try:
        # Same actual receipts, independent direct dual refit, no different fit/held choices.
        prior.TransitionMemory=PagedMemory
        for path in a.paths:r,t=prior.actual(path);res.append(r);template+=t
    finally:prior.TransitionMemory=original
    out=dict(actual=res,scales=[scale(n,template) for n in (1024,4096,16384,32768)])
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
