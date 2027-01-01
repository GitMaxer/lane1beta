"""A75 adaptive local relation allocation for source-observed topology.
CAL and HELD source entities disjoint; matched width, noise seeds, full
candidate competition. Fixed-layout repair separately from chart rebalance.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups,unitphase
from .benchmark_hierarchical_atlas import PIN

def allocate(g,cap,power):
    rs=sorted(g)
    if not rs or len(rs)>cap:raise ValueError('occupied relation floor')
    # One complex-coordinate floor and largest remainder by observed
    # relation degree. Allocation depends on the source, not a query.
    weights=np.array([len(g[r])**power for r in rs],float)
    raw=(cap-len(rs))*weights/weights.sum();length=1+np.floor(raw).astype(int)
    rank=np.argsort(-(raw-np.floor(raw)),kind='stable')
    length[rank[:cap-length.sum()]]+=1
    ends=np.r_[0,np.cumsum(length)]
    return {r:(int(ends[i]),int(ends[i+1])) for i,r in enumerate(rs)}

def build(g,cap,points,addr):
    v=np.zeros(cap,np.complex64)
    for r,(i,j) in addr.items():
        v[i:j]=points[np.array(sorted(g[r]),int),i:j].sum(0)
    return v

def selection(seed,g):
    rng=np.random.default_rng(seed);H=np.array(sorted(h for h,z in g.items()if len(z)>=2));rng.shuffle(H)
    def sample(nodes):
        buckets=defaultdict(list)
        for h in nodes:
            z=g[int(h)];deg=sum(map(len,z.values()));b=0 if deg<=4 else 1 if deg<=8 else 2 if deg<=16 else 3
            for r in z:buckets[(b,len(z[r])>1)].append((int(h),r))
        return [v[i]for k,v in sorted(buckets.items())for i in rng.choice(len(v),min(16,len(v)),replace=False)]
    C=sample(H[:len(H)//2]);E=sample(H[len(H)//2:])
    assert not(set(h for h,r in C)&set(h for h,r in E));return C,E

def eval_panel(g,queries,points,seed,cap,power,noise):
    rng=np.random.default_rng(seed);hits=total=single=single_n=0
    by={str(i):dict(hits=0,total=0,single=0,single_n=0)for i in range(4)}
    protected=restored=rebalance=0
    for h,r in queries:
        z=g[h];addr=allocate(z,cap,power);v=build(z,cap,points,addr)
        n=(rng.normal(size=cap)+1j*rng.normal(size=cap)).astype(np.complex64);n*=noise*np.linalg.norm(v)/max(np.linalg.norm(n),1e-12)
        i,j=addr[r];q=v+n;sc=np.real(points[:,i:j]@np.conj(q[i:j]))/(j-i)
        targets=z[r];k=len(targets);kk=max(k,2)
        ix=np.argpartition(-sc,kk-1)[:kk];ix=ix[np.argsort(-sc[ix],kind='stable')]
        a=len(set(ix[:k]).intersection(targets));t=int(k==1 and ix[0]in targets and sc[ix[0]]-sc[ix[1]]>1e-6)
        hits+=a;total+=k;single+=t;single_n+=k==1
        deg=sum(map(len,z.values()));b=0 if deg<=4 else 1 if deg<=8 else 2 if deg<=16 else 3
        vrow=by[str(b)];vrow['hits']+=a;vrow['total']+=k;vrow['single']+=t;vrow['single_n']+=k==1
        if noise==0 and k>=2:
            alt={a:set(b)for a,b in z.items()};alt[r].remove(max(targets))
            repaired=v.copy();repaired[i:j]=points[np.array(sorted(alt[r]),int),i:j].sum(0)
            full=build(alt,cap,points,addr);assert repaired.tobytes()==full.tobytes()
            assert repaired[:i].tobytes()==v[:i].tobytes() and repaired[j:].tobytes()==v[j:].tobytes()
            restored+=int(build(z,cap,points,addr).tobytes()==v.tobytes());protected+=2*(cap-j+i)
            rebalance+=int(allocate(alt,cap,power)!=addr)
    return dict(hits=hits,total=total,single=single,single_n=single_n,degree=by,protected_coords=protected,restored=restored,requires_requalification_if_rebalanced=rebalance)

def run(seed,ids,edges):
    g=groups(edges);C,H=selection(seed,g);points=unitphase(np.random.default_rng(seed+77),(len(ids),256));out=[]
    for cap in (32,128,256):
        c=[]
        for power in (0.,.5,1.):
            panels=[eval_panel(g,C,points,seed+7,cap,power,n) for n in (0.,.35)]
            # Equally weight single-target accuracy and total set recall,
            # average across clean/noisy panels; CAL only.
            u=np.mean([.5*p['hits']/p['total']+.5*p['single']/p['single_n']for p in panels])
            c.append(dict(power=power,utility=float(u),cal=panels))
        sel=max(range(len(c)),key=lambda i:(c[i]['utility'],-c[i]['power']))
        for v in c:v['held']=[eval_panel(g,H,points,seed+8,cap,v['power'],n)for n in (0.,.35)]
        row=dict(width=2*cap,selected=sel,policies=c);out.append(row)
        print(seed,2*cap,'selected',c[sel]['power'],[(v['power'],[(p['hits'],p['total'],p['single'],p['single_n'])for p in v['held']])for v in c],flush=True)
    return dict(seed=seed,cal=len(C),held=len(H),results=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (12801,12802,12803):
        out.append(run(seed,ids,edges))
        Path(__file__).with_name('A75_RESULTS.json').write_text(json.dumps(dict(scope='Actual OEWN observed local typed topology; CAL/HELD source entity-disjoint, source-local degree allocation matched width and relative noise; exact repair fixed-layout vs requalification on rebalance',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
