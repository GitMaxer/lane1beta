import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,time,json,sys,hashlib
from pathlib import Path
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def mask(xs):return sum(1<<int(i) for i in xs)
def fixture(seed,n=1024,degree=16,d=32):
    rng=np.random.default_rng(seed);group=np.arange(n)%16;u_group=group.copy();v_group=group.copy();rng.shuffle(u_group);rng.shuffle(v_group)
    uc=unit(rng.normal(size=(16,d)));vc=uc.copy()
    ux=unit(uc[u_group]+rng.normal(size=(n,d))*.17)
    vx=unit(vc[v_group]+rng.normal(size=(n,d))*.17)
    edges=[];rev=[[] for _ in range(n)]
    for u,g in enumerate(u_group):
        local=np.flatnonzero(v_group==g);glob=np.flatnonzero(v_group!=g)
        ids=np.r_[rng.choice(local,min(len(local),degree*3//4),replace=False),rng.choice(glob,degree-degree*3//4,replace=False)]
        edges.append(mask(ids))
        for v in ids:rev[v].append(u)
    return dict(u_group=u_group,v_group=v_group,coords=(ux,vx),centers=uc,adj=(edges,[mask(x) for x in rev]),degrees=(np.array([a.bit_count() for a in edges]),np.array([len(r) for r in rev])))
def query_batch(f,seed,qcount=256):
    rng=np.random.default_rng(seed+123);n=len(f['u_group']);out=[]
    for j in range(qcount):
        g=int(rng.integers(16));g2=int(rng.integers(16))
        # Mixed size and direction. Larger left set can exploit reverse index.
        s=int(rng.choice([16,32,128]));t=int(rng.choice([4,8,32]))
        # Candidate U not derived from true witness, B endpoint tags known.
        a=rng.choice(n,s,replace=False)
        b=rng.choice(np.flatnonzero(f['v_group']==g),min(t,n//16),replace=False)
        if j%4==0:
            # Negative challenge: choose endpoint candidates with structurally
            # disjoint adjacency from given A, no labels supplied to order.
            neigh=0
            for u in a:neigh |= f['adj'][0][int(u)]
            empty=np.array([i for i in range(n) if (neigh>>i&1)==0])
            if len(empty):b=rng.choice(empty,min(t,len(empty)),replace=False)
        q=f['centers'][g];q_bad=f['centers'][(g+1)%16]
        pos=any(f['adj'][0][int(u)]&mask(b) for u in a)
        out.append((a,b,q,q_bad,pos))
    return out
def execute(f,a,b,q,mode,cap,shuffle):
    t0=time.perf_counter();side=0
    if mode in ('index_id','index_degree','geo_small','geo_sham'):
        side=int(len(b)<len(a))
    x,y=(a,b) if side==0 else (b,a)
    other=mask(y);adj=f['adj'][side];deg=f['degrees'][side]
    if mode=='id':order=np.sort(x)
    elif mode=='index_id':order=x
    elif mode in ('degree','index_degree'):order=x[np.argsort(-deg[x],kind='stable')]
    else:
        z=f['coords'][side][x]@q
        if mode=='geo_sham':z=z[shuffle]
        order=x[np.lexsort((-deg[x],-z))]
    t_order=time.perf_counter();exam=0;witness=None
    for v in order[:cap]:
        exam+=1;r=adj[int(v)]&other
        if r:
            w=(r&-r).bit_length()-1; witness=(int(v),w) if side==0 else (w,int(v));break
    status='positive' if witness is not None else ('absent' if exam==len(x) else 'unresolved')
    return dict(status=status,exam=exam,witness=witness,us=(time.perf_counter()-t0)*1e6,order_us=(t_order-t0)*1e6,side=side)
def main():
    large='--large' in sys.argv;rows=[];modes=['id','degree','index_id','index_degree','geo_left','geo_small','geo_sham']
    for seed in range(12,24) if large else range(30,36):
     for n,deg in ([(1024,16),(4096,16),(4096,64)] if large else [(512,16),(1024,32)]):
      t0=time.perf_counter();f=fixture(20270902+seed,n,deg);build=(time.perf_counter()-t0)*1e3
      qs=query_batch(f,20270902+seed,512 if large else 256)
      for regime in ['aligned','opposed']:
       for cap in [4,16,128]:
        metrics={m:dict(positive=0,absent=0,unresolved=0,correct=0,exam=0,us=0.,order_us=0.) for m in modes}
        for j,(a,b,q,qbad,gold) in enumerate(qs):
          qq=q if regime=='aligned' else qbad
          order=modes.copy();np.random.default_rng(seed*123+j).shuffle(order)
          for mode in order:
            L=len(b) if mode=='geo_sham' and len(b)<len(a) else len(a)
            perm=np.random.default_rng(seed*273+j+5).permutation(L)
            r=execute(f,a,b,qq,mode,cap,perm)
            z=metrics[mode];z[r['status']]+=1;z['exam']+=r['exam'];z['us']+=r['us'];z['order_us']+=r['order_us']
            if r['status']=='positive':
                u,v=r['witness'];assert u in a and v in b and f['adj'][0][u]>>v&1;assert gold;z['correct']+=1
            if r['status']=='absent':assert not gold;z['correct']+=1
        rows.append(dict(seed=seed,n=n,degree=deg,regime=regime,cap=cap,build_ms=build,nq=len(qs),gold_positive=sum(x[4] for x in qs),arms=metrics))
    Path('c03_result.json').write_text(json.dumps(dict(protocol='C03',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),panels=rows),indent=2))
    for regime in ['aligned','opposed']:
      for cap in [4,16,128]:
       rr=[r for r in rows if r['regime']==regime and r['cap']==cap]
       print(regime,cap,'queries',sum(r['nq'] for r in rr),'gold+',sum(r['gold_positive'] for r in rr))
       for m in modes:print(m,{k:round(sum(r['arms'][m][k] for r in rr),2) for k in ['positive','absent','unresolved','exam','us','order_us']})
if __name__=='__main__':main()
