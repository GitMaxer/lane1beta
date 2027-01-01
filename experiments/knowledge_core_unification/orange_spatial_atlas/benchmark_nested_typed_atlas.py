"""A79: nested C64/256/512 typed atlas with exact source-local prefix.
Separate dimensions within each extension, no reshuffling prior bands.
Full source pool with clean and perturbed local geometry.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_degree_allocated_atlas import selection
from .benchmark_energy_balanced_atlas import allocate,band
from .benchmark_lazy_typed_atlas import phases
from .benchmark_hierarchical_atlas import PIN

def layout(g,cap,mode):
    if mode.startswith('contiguous'):
        power=.5 if mode.endswith('sqrt') else 0.
        return {r:(s,) for r,s in allocate(g,cap,power,0.).items()}
    dims=[32]+([96]if cap>=128 else [])+([128]if cap>=256 else [])
    out={r:[]for r in sorted(g)};offset=0
    for i,w in enumerate(dims):
        if mode=='nested_equal':power=0.
        elif mode=='nested_sqrt':power=.5
        elif mode=='nested_base_equal':power=0. if i==0 else .5
        else:raise ValueError('unknown nested mode')
        for r,(a,b) in allocate(g,w,power,0.).items():out[r].append((a+offset,b+offset))
        offset+=w
    return {r:tuple(v)for r,v in out.items()}

def build(g,cap,points,addr,gamma=.5):
    v=np.zeros(cap,np.complex64)
    for r,spans in addr.items():
        for i,j in spans:v[i:j]=band(g[r],points,i,j,gamma)
    return v

def repair(g,points,addr,v,r,targets):
    out=v.copy()
    for i,j in addr[r]:out[i:j]=band(targets,points,i,j,.5)
    return out

def evaluate(g,Q,points,seed,cap,mode,noise):
    rng=np.random.default_rng(seed);hits=total=single=single_n=protected=repaired=prefix=layout_prefix=0
    for h,r in Q:
        z=g[h];addr=layout(z,cap,mode);v=build(z,cap,points,addr)
        n=(rng.normal(size=256)+1j*rng.normal(size=256)).astype(np.complex64)[:cap]
        n*=noise*np.linalg.norm(v)/max(np.linalg.norm(n),1e-12);q=v+n
        # All local coordinate pieces contribute to a single dot product;
        # no factor-specific target or candidate mask.
        sc=np.zeros(len(points),np.float32);span_width=0
        for i,j in addr[r]:
            sc+=np.real(points[:,i:j]@np.conj(q[i:j]));span_width+=j-i
        sc/=span_width
        targets=z[r];k=len(targets);kk=max(2,k)
        ix=np.argpartition(-sc,kk-1)[:kk];ix=ix[np.argsort(-sc[ix],kind='stable')]
        hits+=len(set(ix[:k])&targets);total+=k
        single+=int(k==1 and ix[0]in targets and sc[ix[0]]-sc[ix[1]]>1e-6);single_n+=k==1
        if noise==0 and cap>32:
            prior=32 if cap==128 else 128
            old=layout(z,prior,mode);base=build(z,prior,points,old)
            prefix+=int(base.tobytes()==v[:prior].tobytes())
            layout_prefix+=int(all(tuple(s for s in addr[r]if s[1]<=prior)==old[r]for r in addr))
        if noise==0 and k>=2:
            alt={a:set(b)for a,b in z.items()};alt[r].remove(max(targets))
            w=repair(z,points,addr,v,r,alt[r])
            assert w.tobytes()==build(alt,cap,points,addr).tobytes()
            for other,spans in addr.items():
                if other==r:continue
                for i,j in spans:
                    assert w[i:j].tobytes()==v[i:j].tobytes();protected+=2*(j-i)
            restored=repair(alt,points,addr,w,r,targets)
            assert restored.tobytes()==v.tobytes();repaired+=1
    return dict(hits=hits,total=total,single=single,single_n=single_n,protected_coords=protected,exact_repairs=repaired,prefix_exact=prefix,layout_prefix_exact=layout_prefix,queries=len(Q))

MODES=('contiguous_equal','contiguous_sqrt','nested_equal','nested_sqrt','nested_base_equal')
def run(seed,ids,edges):
    g=groups(edges);C,H=selection(seed,g);points=phases(seed+77,np.arange(len(ids)),0,256);out=[]
    for cap in (32,128,256):
        rows=[]
        for mode in MODES:
            cal=[evaluate(g,C,points,seed+7,cap,mode,n)for n in (0.,.35)]
            util=float(np.mean([.5*d['hits']/d['total']+.5*d['single']/d['single_n']for d in cal]))
            held=[evaluate(g,H,points,seed+8,cap,mode,n)for n in (0.,.35,.7)]
            rows.append(dict(mode=mode,cal=cal,held=held,utility=util))
        selected=max(range(2,len(rows)),key=lambda i:(rows[i]['utility'],-i))
        out.append(dict(width=2*cap,selected=selected,modes=rows))
        print(seed,2*cap,rows[selected]['mode'],[(r['mode'],[(p['hits'],p['single'],p['prefix_exact'])for p in r['held']])for r in rows],flush=True)
    coherent=max(MODES[2:],key=lambda m:sum(next(q['utility']for q in row['modes']if q['mode']==m)for row in out))
    return dict(seed=seed,cal=len(C),held=len(H),coherent_selected=coherent,results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13201,13202,13203):
        out.append(run(seed,ids,edges))
        Path(__file__).with_name('A79_RESULTS.json').write_text(json.dumps(dict(scope='Fresh OEWN source-disjoint local typed C with exact width prefixes, matched real coordinates and relative complex noise, no candidate masks, fixed-layout source repair',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
