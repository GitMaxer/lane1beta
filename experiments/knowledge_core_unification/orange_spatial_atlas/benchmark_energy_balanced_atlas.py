"""A76: source-local volume and amplitude as separate noise controls.
Fresh source-disjoint calibration/evaluation, same physical chart width.
No target masks; observed cardinality only diagnostic and local encoding.
"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups,unitphase,chart,query
from .benchmark_degree_allocated_atlas import selection
from .benchmark_hierarchical_atlas import PIN

def allocate(g,cap,power,floor_fraction):
    rs=sorted(g)
    if not rs or len(rs)>cap:raise ValueError('occupied relation floor')
    floor=max(1,int(floor_fraction*cap/len(rs)))
    weights=np.array([len(g[r])**power for r in rs],float)
    raw=(cap-len(rs)*floor)*weights/weights.sum();length=floor+np.floor(raw).astype(int)
    rank=np.argsort(-(raw-np.floor(raw)),kind='stable')
    length[rank[:cap-length.sum()]]+=1
    ends=np.r_[0,np.cumsum(length)]
    return {r:(int(ends[i]),int(ends[i+1])) for i,r in enumerate(rs)}

def band(targets,points,i,j,gamma):
    # Positive amplitude scaling leaves clean local ordering unchanged.
    return (points[np.array(sorted(targets),int),i:j].sum(0)*len(targets)**(-gamma)).astype(np.complex64)

def build(g,cap,points,addr,gamma):
    v=np.zeros(cap,np.complex64)
    for r,(i,j) in addr.items():v[i:j]=band(g[r],points,i,j,gamma)
    return v

def panel(g,queries,points,roles,seed,cap,policy,noise):
    power,floor,gamma=policy
    rng=np.random.default_rng(seed);hits=total=single=single_n=protected=restored=rebalance=0
    by={str(i):dict(hits=0,total=0,single=0,single_n=0)for i in range(4)}
    for h,r in queries:
        z=g[h];dense=power<0
        if dense:v,addr=chart(z,None,points,roles,'dense',cap)
        else:
            addr=allocate(z,cap,power,floor);v=build(z,cap,points,addr,gamma)
        n=(rng.normal(size=cap)+1j*rng.normal(size=cap)).astype(np.complex64);n*=noise*np.linalg.norm(v)/max(np.linalg.norm(n),1e-12)
        i,j=addr[r];q=v+n
        if dense:sc=query(q,addr,r,points,roles,'dense',cap)
        else:sc=np.real(points[:,i:j]@np.conj(q[i:j]))/(j-i)
        targets=z[r];k=len(targets);kk=max(k,2)
        ix=np.argpartition(-sc,kk-1)[:kk];ix=ix[np.argsort(-sc[ix],kind='stable')]
        a=len(set(ix[:k]).intersection(targets));t=int(k==1 and ix[0]in targets and sc[ix[0]]-sc[ix[1]]>1e-6)
        hits+=a;total+=k;single+=t;single_n+=k==1
        deg=sum(map(len,z.values()));b=0 if deg<=4 else 1 if deg<=8 else 2 if deg<=16 else 3
        row=by[str(b)];row['hits']+=a;row['total']+=k;row['single']+=t;row['single_n']+=k==1
        if noise==0 and k>=2 and not dense:
            alt={a:set(b)for a,b in z.items()};alt[r].remove(max(targets))
            repaired=v.copy();repaired[i:j]=band(alt[r],points,i,j,gamma)
            assert repaired.tobytes()==build(alt,cap,points,addr,gamma).tobytes()
            assert repaired[:i].tobytes()==v[:i].tobytes() and repaired[j:].tobytes()==v[j:].tobytes()
            restored+=int(build(z,cap,points,addr,gamma).tobytes()==v.tobytes());protected+=2*(cap-j+i)
            rebalance+=int(allocate(alt,cap,power,floor)!=addr)
    return dict(hits=hits,total=total,single=single,single_n=single_n,degree=by,protected_coords=protected,restored=restored,requires_requalification_if_rebalanced=rebalance)

POLICIES=[('dense',(-1,0.,0.)),('equal',(0.,0.,0.)),('sqrt',(.5,0.,0.)),('linear',(1.,0.,0.)),
          ('sqrt_floor',(.5,.5,0.)),('sqrt_energy25',(.5,0.,.25)),('sqrt_energy50',(.5,0.,.5)),
          ('sqrt_floor_energy25',(.5,.5,.25)),('sqrt_floor_energy50',(.5,.5,.5)),('equal_energy50',(0.,0.,.5))]
def run(seed,ids,rels,edges):
    g=groups(edges);C,H=selection(seed,g);rng=np.random.default_rng(seed+77)
    points=unitphase(rng,(len(ids),256));roles=unitphase(rng,(len(rels),256));out=[]
    for cap in (32,128,256):
        c=[]
        for name,policy in POLICIES:
            panels=[panel(g,C,points,roles,seed+7,cap,policy,n) for n in (0.,.35)]
            u=np.mean([.5*p['hits']/p['total']+.5*p['single']/p['single_n']for p in panels])
            c.append(dict(name=name,policy=policy,utility=float(u),cal=panels))
        # Select among local only, compare separate dense control.
        sel=max(range(1,len(c)),key=lambda i:(c[i]['utility'],-i))
        for v in c:v['held']=[panel(g,H,points,roles,seed+8,cap,v['policy'],n)for n in (0.,.35,.7)]
        out.append(dict(width=2*cap,selected=sel,policies=c))
        print(seed,2*cap,'selected',c[sel]['name'],[(v['name'],[(p['hits'],p['single'])for p in v['held']])for v in c],flush=True)
    return dict(seed=seed,cal=len(C),held=len(H),results=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (12901,12902,12903):
        out.append(run(seed,ids,rels,edges))
        Path(__file__).with_name('A76_RESULTS.json').write_text(json.dumps(dict(scope='Fresh OEWN source-disjoint calibration, matched numerical width local volume and amplitude shaping, common global relative noise, exact fixed-layout repair; dense control',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
