"""A52 fixed C64 geometry, local factors + nonlinear relational bridge.
Actual observed SVO tuples are bundled; A exact conditional score and
B independent FIT/CAL ridge over candidate-free inverse features. Held
banks use GUM/PUD tuples absent EWT FIT/CAL. No native ticks or role labels
extracted autonomously. Alternative observed witnesses are not chronology.
"""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit
from .benchmark_crossed_readers import TRAIN,DEV,top
from .factored_binding import FactoredBinding
from .role_binding import RoleBinding
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h

LAYOUTS=((24,24,16,0),(12,12,12,28),(8,8,8,40),(4,4,8,48),(0,0,0,64))
def banks(pool,loads,n,rng):
    out=[]
    for load in loads:
        k=[]
        while len(k)<n:
            t=pool[rng.choice(len(pool),load,replace=False)]
            if len(set(map(tuple,t[:,:2])))!=load:continue
            k.append(t)
        out.extend(k)
    return out

def make(g,banks,z,rng,noise,role=2):
    # The first observed row is the query, fixed prospectively. Distractors
    # are equally supplied to C for all arms; target withheld from reader.
    c=np.stack([g.bundle(z[t])for t in banks])
    if noise:c=c+noise*unit(rng.normal(size=c.shape))*np.linalg.norm(c,axis=1,keepdims=True)
    t=np.array([x[0]for x in banks]);known={k:z[t[:,k]]for k in range(3)if k!=role}
    return g.score_query(c,known,role),g.inverse_features(c,known,role),t[:,role],c
def fit(g,ff,cc,z,table):
    _,x,y,_=make(g,ff,z,None,0);_,q,t,_=make(g,cc,z,None,0)
    x=np.c_[x,np.ones(len(x))];q=np.c_[q,np.ones(len(q))]
    out=[]
    for lam in (.001,.01,.1,1.,10.,100.):
        w=np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@table[y])
        err=float(np.mean((q@w-table[t])**2));out.append((err,lam,w))
    return min(out,key=lambda a:a[0])[1:]
def eval_read(g,bank,z,table,w,noise,rng):
    a,b,y,c=make(g,bank,z,rng,noise);pa=top(a.astype(np.float32)@table.T)
    pb=top(unit(np.c_[b,np.ones(len(b))]@w).astype(np.float32)@table.T)
    return pa,pb,y,c
def run(seed,assets):
    rng=np.random.default_rng(seed)
    vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc)
    allfit=triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc)
    fset=set(allfit);allcal=[row for row in triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc)if row not in fset]
    held=sorted(set(triples(assets/'ud-gum/en_gum-ud-test.conllu',UD['gum'],enc)+triples(assets/'ud-pud/en_pud-ud-test.conllu',UD['pud'],enc))-set(allfit)-set(allcal))
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)))
    H=h.encode(tab.bins,dtype=np.float64).reshape(-1,64);z=H[:,::2]+1j*H[:,1::2];assert np.all(abs(z)>1e-12);z/=abs(z);V=unit(RoleBinding.real(z)).astype(np.float32)
    f,c,t=map(lambda a:np.asarray(a,int),(allfit,allcal,held))
    loads=(1,2,4,8,16)
    F={n:banks(f,[n],512,rng)for n in loads};C={n:banks(c,[n],128,rng)for n in loads};T={n:banks(t,[n],128,rng)for n in loads}
    src=defaultdict(set)
    for s,p,o in t:src[(int(s),int(p))].add(int(o))
    keys=sorted(k for k,v in src.items()if len(v)>1);rng.shuffle(keys);keys=keys[:24]
    rev=[]
    for k in keys:
        a,b=sorted(src[k])[:2];pool=np.array([r for r in t if tuple(r[:2])!=k]);others=banks(pool,[3],1,rng)[0]
        rev.append((np.r_[np.array([[*k,a]]),others],np.r_[np.array([[*k,b]]),others]))
    rows=[]
    for widths in LAYOUTS:
        g=FactoredBinding.seeded(seed+20000,widths);stats={}
        for n in loads:
            lam,w=fit(g,F[n],C[n],z,V);r={}
            for noise in (0.,.3,.6):
                a,b,y,_=eval_read(g,T[n],z,V,w,noise,np.random.default_rng(seed+n*100+int(10*noise)))
                r[str(noise)]=dict(A=int((a==y).sum()),B=int((b==y).sum()),both=int(((a==y)&(b==y)).sum()),n=len(y),A_ties=int((a<0).sum()),B_ties=int((b<0).sum()))
            stats[str(n)]=dict(ridge_lambda=lam,reads=r)
        _,w=fit(g,F[4],C[4],z,V);o=[r[0]for r in rev];n=[r[1]for r in rev]
        a0,b0,y0,c0=eval_read(g,o,z,V,w,0,None);a1,b1,y1,c1=eval_read(g,n,z,V,w,0,None)
        assert np.array_equal(c0[:,:sum(widths[:2])],c1[:,:sum(widths[:2])])
        # Each bank's three unchanged witnesses are read before/after.
        # Rotate row order only in query selection; canonical C must not
        # be re-summed in changed order, avoiding false roundoff claims.
        def protected(C0,C1):
            oids=np.concatenate([x[1:]for x in o]);known={k:z[oids[:,k]]for k in (0,1)}
            all0=np.repeat(C0,3,axis=0);all1=np.repeat(C1,3,axis=0)
            def read(c):
                q=g.score_query(c,known,2);r=g.inverse_features(c,known,2)
                return top(q.astype(np.float32)@V.T),top(unit(np.c_[r,np.ones(len(r))]@w).astype(np.float32)@V.T)
            aa,bb=read(all0);an,bn=read(all1);y=oids[:,2]
            return dict(n=len(y),A_old=int((aa==y).sum()),B_old=int((bb==y).sum()),A_correct_retained=int(((aa==y)&(an==y)).sum()),B_correct_retained=int(((bb==y)&(bn==y)).sum()),A_output_exact=int((aa==an).sum()),B_output_exact=int((bb==bn).sum()))
        revision=dict(n=len(rev),A_both=int(((a0==y0)&(a1==y1)).sum()),B_both=int(((b0==y0)&(b1==y1)).sum()),both_readers=int(((a0==y0)&(a1==y1)&(b0==y0)&(b1==y1)).sum()),protected_C_coords=int(np.count_nonzero(c0==c1)),protected_reads=protected(c0,c1))
        q=dict(widths=widths,chart_bytes=g.plane_bytes,point_fp32_bytes=256,reader_bytes=w.nbytes,capacity=stats,revision=revision)
        rows.append(q);print(seed,widths,{k:v['reads']['0.0']for k,v in stats.items()},revision,flush=True)
    assert generation(enc)==pin
    return dict(seed=seed,fit=len(f),cal=len(c),held=len(t),vocab=len(V),rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
    for seed in (11201,11202,11203):
        r=run(seed,a.assets);out.append(r);Path(__file__).with_name('A52_RESULTS.json').write_text(json.dumps(dict(scope='actual source tuples bundled, two fixed budget readers, no native ticks',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
