"""A78: stateless canonical random-phase coordinates, streamed full cleanup.
Exact observed CSR is an independently measured source comparator, NOT a
replacement for expressive geometry. No semantic embedding is claimed.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_degree_allocated_atlas import selection
from .benchmark_energy_balanced_atlas import allocate
from .benchmark_hierarchical_atlas import PIN

def phases(seed,ids,begin,end):
    """Counter mapping: stable ID, absolute coordinate, seed -> unit phase.
    No mutable RNG state or width-specific table; FP64 trig -> complex64.
    """
    ids=np.asarray(ids,dtype=np.uint64)[:,None]
    col=np.arange(begin,end,dtype=np.uint64)[None,:]
    with np.errstate(over='ignore'):
        x=ids*np.uint64(0x9E3779B97F4A7C15)+col*np.uint64(0xD1B54A32D192ED03)+np.uint64(seed)
        x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        x=x^(x>>np.uint64(31))
    angle=(x>>np.uint64(40)).astype(np.float64)*(2*np.pi/(1<<24))
    return (np.cos(angle)+1j*np.sin(angle)).astype(np.complex64)

def csr(edges,n):
    t0=time.perf_counter()
    # Canonical sorted unique edges already provided by source().
    e=np.asarray(sorted(map(tuple,edges)),np.int64)
    offsets=np.zeros(n+1,np.uint32);offsets[1:]=np.cumsum(np.bincount(e[:,0],minlength=n),dtype=np.uint64)
    return (offsets,e[:,1].astype(np.uint16),e[:,2].astype(np.uint32)),time.perf_counter()-t0

def csr_query(c,h,r):
    off,rel,t=c;i,j=map(int,off[h:h+2]);return t[i:j][rel[i:j]==r]

def queries(seed,g,cap,ids,rels,selected):
    rng=np.random.default_rng(seed+11);banks=[];targets=[];kind=[]
    for h,r in selected:
        z=g[h];addr=allocate(z,cap,.5,.5);v=np.zeros(cap,np.complex64)
        for k,(i,j) in addr.items():
            ts=sorted(z[k]);v[i:j]=phases(seed,ts,i,j).sum(0)*len(ts)**(-.5)
        i,j=addr[r];n=(rng.normal(size=cap)+1j*rng.normal(size=cap)).astype(np.complex64)
        n*=.35*np.linalg.norm(v)/max(np.linalg.norm(n),1e-12)
        banks.append((i,j,(v+n)[i:j]));targets.append(z[r]);kind.append('present')
        # Actual source deletion of entire queried relation: fixed
        # tombstone band then perturb with noise from remaining chart.
        if len(z)>1:
            w=v.copy();w[i:j]=0
            u=n.copy();u*=np.linalg.norm(w)/max(np.linalg.norm(v),1e-12)
            banks.append((i,j,(w+u)[i:j]));targets.append(set());kind.append('revoked')
    return banks,targets,kind

def scan(n,cap,seed,Q,block,table=None):
    """One block, all current local query slices. Retain top16 only.
    Fixed row reduction is identical for lazy and eager candidates.
    """
    gs={}
    for k,(i,j,q) in enumerate(Q):gs.setdefault((i,j),[]).append(k)
    winners=np.full((len(Q),16),-1,np.int32);scores=np.full((len(Q),16),-np.inf,np.float32)
    t0=time.perf_counter();peak_block=0
    for start in range(0,n,block):
        stop=min(n,start+block)
        P=phases(seed,np.arange(start,stop),0,cap) if table is None else table[start:stop]
        peak_block=max(peak_block,P.nbytes)
        for (i,j),ks in gs.items():
            A=np.stack([Q[k][2] for k in ks])
            norms=np.linalg.norm(A,axis=1)
            S=np.real(np.einsum('nd,qd->qn',P[:,i:j],A.conj(),optimize=False))
            S*=np.sqrt(2)/np.maximum(norms[:,None],1e-12)
            for ii,k in enumerate(ks):
                s=S[ii];ix=np.argpartition(-s,min(15,len(s)-1))[:16]
                c=np.r_[scores[k],s[ix]];idx=np.r_[winners[k],ix+start]
                order=np.lexsort((idx,-c))[:16]
                scores[k]=c[order];winners[k]=idx[order]
    return winners,scores,time.perf_counter()-t0,peak_block

def run(seed,ids,rels,edges):
    g=groups(edges);C,H=selection(seed,g)
    # Independent HELD source entity sample, same across widths.
    rng=np.random.default_rng(seed+17);selected=[H[i]for i in rng.choice(len(H),48,replace=False)]
    c,csr_time=csr(edges,len(ids));t0=time.perf_counter()
    checks=0;empty=0
    for h,r in selected:
        assert set(csr_query(c,h,r))==g[h][r];checks+=1
        absent=next((k for k in range(len(rels)) if k not in g[h]),None)
        if absent is not None:assert len(csr_query(c,h,absent))==0;empty+=1
    csr_query_time=time.perf_counter()-t0
    out=[]
    for cap in (32,128,256):
        Q,targets,kind=queries(seed,g,cap,ids,rels,selected)
        # Exact prefix and random-access invariance of generated code.
        assert phases(seed,[1,5,20],0,cap).tobytes()==np.concatenate((phases(seed,[1,5,20],0,cap//2),phases(seed,[1,5,20],cap//2,cap)),axis=1).tobytes()
        t0=time.perf_counter();table=phases(seed,np.arange(len(ids)),0,cap);build_seconds=time.perf_counter()-t0
        # Fixed block length avoids differing reduction kernels.
        a,s,ea,ep=scan(len(ids),cap,seed,Q,2048,table)
        b,t,la,lp=scan(len(ids),cap,seed,Q,2048)
        same_ids=np.array_equal(a,b);same_scores=s.tobytes()==t.tobytes()
        assert same_ids and same_scores
        bound=float(np.sqrt(2*np.log(len(ids)/.05)))
        stat={}
        for type_ in ('present','revoked'):
            tp=fp=fn=nonempty=queries_n=exact=0
            for i,k in enumerate(kind):
                if k!=type_:continue
                pred=set(map(int,b[i][t[i]>=bound]));target=targets[i]
                tp+=len(pred&target);fp+=len(pred-target);fn+=len(target-pred);nonempty+=bool(pred);queries_n+=1;exact+=pred==target
            stat[type_]=dict(tp=tp,fp=fp,fn=fn,queries=queries_n,nonempty=nonempty,exact=exact)
        row=dict(width=2*cap,queries=len(Q),same_ids=same_ids,same_scores=same_scores,eager_build_seconds=build_seconds,
            eager_scan_seconds=ea,lazy_scan_seconds=la,eager_codebook_bytes=table.nbytes,generated_block_bytes=lp,
            live_query_payload_bytes=sum(q.nbytes for i,j,q in Q),bound=bound,stats=stat)
        out.append(row);print(seed,row,flush=True)
        del table
    return dict(seed=seed,n=len(ids),edges=len(edges),exact_csr_payload_bytes=sum(a.nbytes for a in c),
        csr_build_seconds=csr_time,csr_query_seconds=csr_query_time,csr_present_checks=checks,csr_absent_checks=empty,results=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13101,13102,13103):
        out.append(run(seed,ids,rels,edges))
        Path(__file__).with_name('A78_RESULTS.json').write_text(json.dumps(dict(scope='Fresh OEWN observed source topology, deterministic lazy unit phase codebook vs eager exact same full cleanup, explicit entire relation revocation to empty noisy local band, CSR exact observed baseline without provenance',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
