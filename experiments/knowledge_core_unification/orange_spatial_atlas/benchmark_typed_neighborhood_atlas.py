"""A74 source-local multi-answer topology C: actual OEWN outgoing relations.
No learning of hidden link truth. Same-width dense FHRR vs relation-local
bands and shared/local hybrid. Complete candidate pool, no score masks.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .benchmark_typed_rotation_atlas import source
from .benchmark_hierarchical_atlas import PIN

def unitphase(rng,shape):
    return np.exp(1j*rng.uniform(-np.pi,np.pi,shape)).astype(np.complex64)

def groups(edges):
    g=defaultdict(lambda:defaultdict(set))
    for h,r,t in edges:g[int(h)][int(r)].add(int(t))
    return g

def chart(g,relwidth,points,roles,mode,cap):
    # All geometry is derived from source-local observed edges and their
    # relation codes; no target query can change allocations.
    if mode=='dense':
        w=cap;v=np.zeros(w,np.complex64)
        for r,ts in sorted(g.items()):
            v+=points[np.array(sorted(ts)),:w].sum(0)*roles[r,:w]
        return v,{r:(0,w)for r in g}
    shared=cap//2 if mode=='hybrid' else 0
    v=np.zeros(cap,np.complex64);offset=shared
    if shared:
        for r,ts in sorted(g.items()):
            v[:shared]+=points[np.array(sorted(ts)),:shared].sum(0)*roles[r,:shared]
    # at least one complex coordinate per active relation if feasible;
    # width apportioned equally across occupied categories.
    each=(cap-shared)//len(g);remain=(cap-shared)%len(g);addr={}
    for i,(r,ts) in enumerate(sorted(g.items())):
        w=each+(i<remain)
        addr[r]=(offset,offset+w)
        if w:v[offset:offset+w]=points[np.array(sorted(ts)),offset:offset+w].sum(0)
        offset+=w
    return v,addr

def query(v,addr,r,points,roles,mode,cap):
    i,j=addr[r]
    if mode=='dense':return np.real(points[:,:cap]@np.conj(v*roles[r,:cap].conj()))/cap
    loc=np.real(points[:,i:j]@np.conj(v[i:j]))/max(j-i,1)
    if mode=='local':return loc
    shared=cap//2
    raw=np.real(points[:,:shared]@np.conj(v[:shared]*roles[r,:shared].conj()))/shared
    # Fixed equal-coordinate evidence weighting, not calibrated using
    # targets. No hidden target count determines the ranking.
    return (raw*shared+loc*(j-i))/(shared+j-i)

def evaluate(g,points,roles,selected,cap,mode):
    result=[];protected=0;update_exact=0;refused=0
    for h,r in selected:
        vals=g[h];v,addr=chart(vals,None,points,roles,mode,cap);targets=sorted(vals[r]);k=len(targets)
        sc=query(v,addr,r,points,roles,mode,cap)
        order=np.argsort(-sc,kind='stable')[:max(k,2)]
        hits=len(set(order[:k]).intersection(targets))
        # Ties at top cannot qualify a unique candidate. Set recall@k
        # only a descriptive metric; k is observed cardinality, not
        # an implemented source-unknown decoder.
        top1=int(k==1 and order[0]==targets[0] and sc[order[0]]-sc[order[1]]>1e-6)
        total=sum(map(len,vals.values()))
        result.append(dict(h=h,r=r,degree=total,relations=len(vals),k=k,hits=hits,unique_top1=top1))
        if k>=2 and mode!='dense':
            # Actual observed edge deletion, same relation remains.
            # Other local bands must remain bitwise exact; shared
            # coordinates may change by design.
            revised={x:set(y)for x,y in vals.items()};revised[r].remove(targets[-1])
            z,newaddr=chart(revised,None,points,roles,mode,cap)
            assert addr==newaddr
            for other,(i,j)in addr.items():
                if other==r:continue
                assert v[i:j].tobytes()==z[i:j].tobytes();protected+=2*(j-i)
            restored,_=chart(vals,None,points,roles,mode,cap)
            assert restored.tobytes()==v.tobytes();update_exact+=1
    return dict(rows=result,protected_coords=protected,delete_restore_exact=update_exact)

def select(seed,g):
    rng=np.random.default_rng(seed)
    buckets=defaultdict(list)
    for h,z in g.items():
        degree=sum(map(len,z.values()))
        if len(z)<2:continue
        b=0 if degree<=4 else 1 if degree<=8 else 2 if degree<=16 else 3
        for r in z:buckets[(b,len(z[r])>1)].append((h,r))
    return [x[i]for k,x in sorted(buckets.items())for i in rng.choice(len(x),min(36,len(x)),replace=False)]

def run(seed,ids,rels,edges):
    rng=np.random.default_rng(seed);g=groups(edges);selected=select(seed,g)
    # Nested phase coordinate source, all widths exact prefixes.
    points=unitphase(rng,(len(ids),256));roles=unitphase(rng,(len(rels),256))
    modes={}
    for cap in (32,128,256):
        modes[str(2*cap)]={}
        for mode in ('dense','local','hybrid'):
            z=evaluate(g,points,roles,selected,cap,mode)
            modes[str(2*cap)][mode]=z
            print(seed,2*cap,mode,'hits',sum(r['hits']for r in z['rows']),'total',sum(r['k']for r in z['rows']),'single',sum(r['unique_top1']for r in z['rows']),flush=True)
    return dict(seed=seed,n=len(ids),edges=len(edges),queries=len(selected),modes=modes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (12701,12702,12703):
        out.append(run(seed,ids,rels,edges))
        Path(__file__).with_name('A74_RESULTS.json').write_text(json.dumps(dict(scope='OEWN observed local multi-answer topology; matched complex-coordinate budget, shared random phase codebook, exact unrelated local bands on observed edge delete and restore; no learned semantic completion',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),separators=(',',':'),sort_keys=True)+'\n')
