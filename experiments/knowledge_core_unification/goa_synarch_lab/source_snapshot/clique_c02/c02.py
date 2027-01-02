import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import itertools, numpy as np, json, time, sys, hashlib
from pathlib import Path
def make(seed,n,p,k,d=16,mode="aligned"):
    rng=np.random.default_rng(seed)
    cluster=np.arange(n)%4; rng.shuffle(cluster); ids=np.flatnonzero(cluster==0)
    if len(ids)<k: raise ValueError("small latent zone")
    planted=rng.choice(ids,k,replace=False)
    m=rng.random((n,n))<p
    m=np.triu(m,1);m=m|m.T
    m[np.ix_(planted,planted)]=True;np.fill_diagonal(m,False)
    centers=rng.normal(size=(4,d));centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    coords=centers[cluster]+rng.normal(size=(n,d))*.22
    coords/=np.linalg.norm(coords,axis=1,keepdims=True)
    # Query corresponds to an observed zone and is not the planted node list.
    q=centers[0 if mode=="aligned" else 1].copy()
    if mode=="shuffled": coords=coords[rng.permutation(n)]
    return m,coords,q
def bits(m):
    return [sum(1<<int(i) for i in np.flatnonzero(row)) for row in m]
def valid(adj,clique):
    return len(set(clique))==len(clique) and all((adj[i]>>j)&1 for i,j in itertools.combinations(clique,2))
def greedy(adj,order,starts=8):
    n=len(adj);best=[]; checks=0; full=(1<<n)-1; order=[int(v) for v in order]
    for v in order[:starts]:
        P=adj[v];c=[v]
        while P:
            # fixed priority among feasible candidates
            for u in order:
                checks+=1
                if P>>u&1:
                    c.append(u);P &= adj[u];break
        if len(c)>len(best):best=c
    return best, checks
def solve(m,coords,q,policy,cap,seed):
    t=time.perf_counter(); n=len(m); adj=bits(m)
    deg=m.sum(1); degree=np.argsort(-deg,kind='stable')
    gate_selected=False
    if policy=='degree':
        seed_order=degree; order=degree
    else:
        score=coords@q
        if policy=='sham':score=score[np.random.default_rng(seed+200000).permutation(n)]
        geo=np.lexsort((-deg,-score))
        # mixed: geometry for seed; standard coloring order for proof
        seed_order=geo;order=geo if policy=='geo_order' else degree
        if policy=='gate':
            ktop=min(16,n)
            gate_selected=bool(m[np.ix_(geo[:ktop],geo[:ktop])].mean() > m[np.ix_(degree[:ktop],degree[:ktop])].mean()+.05)
            if not gate_selected: seed_order=degree
    setup_ms=(time.perf_counter()-t)*1e3
    if policy=='hybrid':
        d0,dc=greedy(adj,degree,4);g0,gc=greedy(adj,seed_order,4);c0=max((d0,g0),key=len);greedy_checks=dc+gc
    else: c0,greedy_checks=greedy(adj,seed_order)
    # relabel vertices into chosen proof order. Every graph vertex retained.
    inv=np.empty(n,int);inv[order]=np.arange(n)
    A=bits(m[np.ix_(order,order)])
    best=[int(inv[v]) for v in c0]
    nodes=0; color_steps=0; intersections=0; aborted=False
    def expand(P,C):
        nonlocal best,nodes,color_steps,intersections,aborted
        if nodes>=cap:aborted=True;return
        nodes+=1
        if len(C)+P.bit_count()<=len(best):return
        seq=[];colors=[];remaining=P; c=0
        while remaining:
            c+=1;avail=remaining
            while avail:
                b=avail&-avail;v=b.bit_length()-1
                seq.append(v);colors.append(c);remaining^=b
                avail &= ~(A[v]|b); color_steps+=1
        for v,c in zip(seq[::-1],colors[::-1]):
            if len(C)+c<=len(best):return
            b=1<<v
            if (P&b)==0: continue
            Q=P&A[v]; intersections+=1
            X=C+[v]
            if len(X)>len(best):best=X
            if Q:expand(Q,X)
            if aborted:return
            P^=b
    expand((1<<n)-1,[])
    out=[int(order[i]) for i in best]
    assert valid(adj,out)
    return dict(policy=policy,gate_selected=gate_selected,cap=cap,exact=not aborted,max_size=len(out),initial=len(c0),nodes=nodes,color_steps=color_steps,intersections=intersections,greedy_checks=greedy_checks,clique=out,setup_ms=setup_ms,wall_ms=(time.perf_counter()-t)*1e3)
def tiny():
    for seed in range(10):
        rng=np.random.default_rng(5151+seed); n=14
        a=np.triu(rng.random((n,n))<.5,1);m=a|a.T;ad=bits(m)
        gold=0
        for s in range(n,0,-1):
            if any(valid(ad,c) for c in itertools.combinations(range(n),s)):gold=s;break
        x=rng.random((n,8));q=rng.random(8)
        for pol in ['degree','geo_seed','geo_order','sham','hybrid','gate']:
            z=solve(m,x,q,pol,100000,seed);assert z['exact'] and z['max_size']==gold
    return 60
def main():
    large='--large' in sys.argv
    tiny_n=tiny();rows=[]
    for seed in range(16,28) if large else range(30,36):
        for n,p,k in ([(96,.60,12),(160,.64,16),(256,.49,18)] if large else [(80,.60,10),(120,.50,13)]):
            for mode in ['aligned','shuffled','opposed']:
                m,x,q=make(20270602+seed,n,p,k,mode=mode)
                pair=[]
                order=['degree','geo_seed','geo_order','sham','hybrid','gate']
                rng=np.random.default_rng(1212+seed);rng.shuffle(order)
                for pol in order:pair.append(solve(m,x,q,pol,20000 if large else 8000,seed))
                exacts={z['max_size'] for z in pair if z['exact']};assert len(exacts)<=1
                if exacts:assert all(z['max_size']<=next(iter(exacts)) for z in pair)
                rows.append(dict(seed=seed,n=n,p=p,k=k,mode=mode,arms=pair))
    r=dict(protocol='C02',tiny_bruteforce_checks=tiny_n,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=rows)
    Path('c02_result.json').write_text(json.dumps(r,indent=2))
    for mode in ['aligned','shuffled','opposed']:
        rr=[r for r in rows if r['mode']==mode]
        print(mode,len(rr))
        for pol in ['degree','geo_seed','geo_order','sham','hybrid','gate']:
            z=[a for r in rr for a in r['arms'] if a['policy']==pol]
            print(pol, {f:sum(a[f] for a in z) for f in ['exact','max_size','initial','nodes','color_steps','greedy_checks','wall_ms','gate_selected']})
if __name__=='__main__':main()
