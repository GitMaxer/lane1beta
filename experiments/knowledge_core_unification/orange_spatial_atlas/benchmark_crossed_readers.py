"""A49 actual frozen C × readout factorial, exact Blue Walsh reference.

Readout A conditionally reconstructs a candidate C for each vocabulary ID,
using two supplied source roles. B is a separate learned linear mapping
from C to native role coordinates (no other role IDs). Both use full BPE
competition and no target filtering. External source snapshot checks are
reported separately from numerical cleanup, never taken as learned facts.
"""
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,BLUE_SHA,verify,unit,triples
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
TRAIN='d68e06122a702464c613076523d56740f047e5bbe89dd90ec32737e04d952143'
DEV='39239e0a60db3ae68f4b7036189f11b6692741d10ff8240dd91f74f2760d90f8'
FAST='8836c97c035c95334d2fca6952346abb50783377d6ede14f279fc18b2a9cd197'
SLOTS=(24,24,16)
def walsh_rows(x):
    v=x.copy()
    for s in (1,2,4,8,16,32):
        w=v.reshape(len(v),-1,2*s);a=w[:,:,:s].copy();b=w[:,:,s:].copy();w[:,:,:s]=a+b;w[:,:,s:]=a-b
    return v/8

class Chart:
    def __init__(self,name,role_tables,layout,meta):
        self.name=name;self.T=tuple(np.asarray(t,np.float64)for t in role_tables);self.layout=layout;self.meta=meta
    def encode(self,ids):
        z=[self.T[i][ids[:,i]]for i in range(3)]
        return (np.concatenate(z,axis=1)/np.sqrt(3)if self.layout=='local' else unit(sum(z))).astype(np.float32)
    def scores(self,C,ids,role):
        T=self.T[role]
        if self.layout=='local':
            return C[:,sum(SLOTS[:role]):sum(SLOTS[:role+1])]@T.T
        b=sum(self.T[i][ids[:,i]]for i in range(3)if i!=role)
        den=np.sqrt(np.maximum(np.sum(b*b,axis=1)[:,None]+np.sum(T*T,axis=1)[None,:]+2*b@T.T,1e-24))
        return (C@T.T+np.sum(C*b,axis=1)[:,None])/den

def top(s):
    k=s.argmax(1);m=s[np.arange(len(s)),k];tie=np.sum(abs(s-m[:,None])<=1e-6,axis=1)!=1
    return np.where(tie,-1,k)
def rows(X):
    return [tuple(map(int,t))for t in X]
def reader_features(C,ids,role,V,access):
    if access=='C_only':return np.c_[C,np.ones(len(C))]
    if access=='same_roles':return np.concatenate([C,*[V[ids[:,k]]for k in range(3)if k!=role],np.ones((len(C),1))],axis=1)
    raise ValueError('reader access')

def predict(chart,C,t,role,model,V,access='C_only'):
    a=top(chart.scores(C,t,role))
    b=top(unit(reader_features(C,t,role,V,access)@model)@V.T)
    return a,b

def run(seed,assets,blue,extra=None,include=None,reader_access='C_only'):
    rng=np.random.default_rng(seed)
    vp=assets/'data/gpt2/vocab.json';mp=assets/'data/gpt2/merges.txt';verify(vp,ASSETS['vocab.json']);verify(mp,ASSETS['merges.txt'])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc)
    allfit=triples(assets/'ud-ewt/en_ewt-ud-train.conllu',TRAIN,enc)
    allcal=triples(assets/'ud-ewt/en_ewt-ud-dev.conllu',DEV,enc)
    test={k:triples(assets/f'ud-{k}'/f'en_{k}-ud-test.conllu',v,enc)for k,v in UD.items() if k!='ewt'}
    # Exact tuple disjoint: target identities can remain familiar, not
    # zero-shot lexical transfer. All readers see the same fit/cal.
    f=np.array([allfit[i]for i in rng.permutation(len(allfit))[:1536]],int);fs=set(rows(f))
    pool=[t for t in allcal if t not in fs];c=np.array([pool[i]for i in rng.permutation(len(pool))[:192]],int);cs=set(rows(c))
    held=[]
    for src,raw in test.items():
        p=[t for t in raw if t not in fs|cs];held.extend(p[i]for i in rng.permutation(len(p))[:72])
    t=np.array(held,int);assert len(t)==144
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));V=unit(h.encode(tab.bins,dtype=np.float64).reshape(-1,64))
    geo,walsh=blue.Geometry(seed+10000),blue.WalshGeometry(seed+10000)
    perm=rng.permutation(32);picks=[np.sort(perm[:12]),np.sort(perm[12:24]),np.sort(perm[24:])]
    local=[unit(V[:,np.ravel(np.column_stack((2*p,2*p+1)))])for p in picks]
    ws=[unit(walsh_rows(V[:,p]*s)[:,:d])for p,s,d in zip(walsh.perm,walsh.sign,SLOTS)]
    for i in rng.choice(len(t),24,replace=False):
        actual=walsh.frame(V[t[i]],'factorized').h
        expected=np.concatenate([ws[k][t[i,k]]for k in range(3)])/np.sqrt(3)
        assert np.allclose(actual,expected,rtol=0,atol=2e-15)
    dense=np.linalg.qr(rng.normal(size=(192,64)))[0]
    charts=[Chart('orange_local',local,'local',sum(p.nbytes for p in picks)),
        Chart('blue_walsh',ws,'local',sum(p.nbytes+s.nbytes for p,s in zip(walsh.perm,walsh.sign))),
        Chart('blue_qr',[unit(V@p)for p in geo.proj],'local',sum(p.nbytes for p in geo.proj)),
        Chart('dense64',[V@p for p in np.split(dense,3,axis=0)],'sum',dense.nbytes),
        Chart('hmt64',[h.rotate(V.reshape(-1,8,8),s).reshape(-1,64)for s in geo.shifts],'sum',sum(s.nbytes for s in geo.shifts))]
    if extra is not None:charts.extend(extra(V,geo,rng))
    if include is not None:charts=[arm for arm in charts if arm.name in include]
    # Choose real observed held replacements for role2 at same role0/1 key;
    # candidate witness instances are separate, not chronology/truth claims.
    pool=defaultdict(set)
    for row in set(test['gum']+test['pud'])-fs-cs:pool[row[:2]].add(row[2])
    keys=sorted(k for k,v in pool.items()if len(v)>1)
    rng.shuffle(keys);keys=keys[:12];old=[];new=[]
    for k in keys:
        a,b=sorted(pool[k])[:2];old.append((*k,a));new.append((*k,b))
    old=np.array(old,int);new=np.array(new,int)
    protected=t[:16]
    # Same additive perturbation in C coordinates across arms/readers.
    perturb=unit(rng.normal(size=(len(t),64))).astype(np.float32)
    result=[]
    for arm in charts:
        F,C,T=map(arm.encode,(f,c,t));models=[];chosen=[]
        for role in range(3):
            x=reader_features(F,f,role,V,reader_access);q=reader_features(C,c,role,V,reader_access)
            opts=[]
            for lam in (.001,.01,.1,1.,10.):
                w=np.linalg.solve(x.T@x+lam*np.eye(x.shape[1]),x.T@V[f[:,role]])
                loss=float(np.mean((q@w-V[c[:,role]])**2));opts.append((loss,lam,w))
            _,lam,w=min(opts,key=lambda z:z[0]);models.append(w);chosen.append(lam)
        metrics={}
        for noise in (0.,.3,.6):
            zz=unit(T+noise*perturb)
            stats=[]
            for role in range(3):
                a,b=predict(arm,zz,t,role,models[role],V,reader_access)
                correct=[a==t[:,role],b==t[:,role]]
                stats.append(dict(A=int(correct[0].sum()),B=int(correct[1].sum()),both=int((correct[0]&correct[1]).sum()),A_tie=int((a<0).sum()),B_tie=int((b<0).sum())))
            metrics[str(noise)]=stats
        rev={}
        if len(old):
            p0,p1=arm.encode(old),arm.encode(new);base=arm.encode(protected)
            src0=np.r_[old,protected];src1=np.r_[new,protected]
            cand0=np.r_[p0,base];cand1=np.r_[p1,base]
            A0,B0=predict(arm,cand0,src0,2,models[2],V,reader_access);A1,B1=predict(arm,cand1,src1,2,models[2],V,reader_access)
            n=len(old)
            # External current witness exact gate, after numerical argmax;
            # unresolved conflict/unknown refuse before candidate use.
            def gate(keys,source,candidate):
                z=source.get(keys,())
                return int(candidate) if len(z)==1 and candidate==next(iter(z)) else None
            bank0={tuple(a[:2]):{a[2]}for a in old};bank1={tuple(a[:2]):{a[2]}for a in new}
            conflicts={k:pool[k]for k in keys}
            for a,b in zip(old,new):
                k=tuple(a[:2]);assert gate(k,conflicts,a[2])is None and gate((-1,-1),bank0,a[2])is None
                assert gate(k,bank1,a[2])is None and gate(k,bank0,b[2])is None
            rev=dict(pairs=n,exact_protected_C=int(np.sum(np.all(cand0[n:]==cand1[n:],axis=1))),A_protected_exact=int(np.sum(A0[n:]==A1[n:])),B_protected_exact=int(np.sum(B0[n:]==B1[n:])),
                A_both_correct=int(np.sum((A0[:n]==old[:,2])&(A1[:n]==new[:,2]))),B_both_correct=int(np.sum((B0[:n]==old[:,2])&(B1[:n]==new[:,2]))),
                both_readers=int(np.sum((A0[:n]==old[:,2])&(A1[:n]==new[:,2])&(B0[:n]==old[:,2])&(B1[:n]==new[:,2]))),
                # No reader receives source candidate before scoring.
                conflicts_refused=n,unknown_refused=n,stale_candidate_refused=2*n,
                preserved_factor_coords=int(np.count_nonzero(p0==p1)))
        result.append(dict(mode=arm.name,metrics=metrics,revision=rev,ridge_lambda=chosen,point_fp32_bytes=256,chart_numeric_bytes=arm.meta,candidate_cache_fp64_bytes=sum(p.nbytes for p in arm.T),linear_reader_fp64_bytes=sum(w.nbytes for w in models)))
        print(seed,arm.name,metrics['0.0'],rev,flush=True)
    assert generation(enc)==pin
    return dict(seed=seed,fit=len(f),cal=len(c),held=len(t),vocab=len(V),blue_walsh_exact_checks=24,reader_access=reader_access,rows=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--blue',type=Path,required=True);a=p.parse_args()
    verify(a.blue/'geometry.py',BLUE_SHA);verify(a.blue/'fast.py',FAST)
    sys.path.insert(0,str(a.blue.parent.resolve()));from blue_pinned.geometry import Geometry
    from blue_pinned.fast import WalshGeometry
    class Blue:pass
    Blue.Geometry=Geometry;Blue.WalshGeometry=WalshGeometry
    torch.set_num_threads(1);out=[]
    for seed in (10901,10902,10903):
        r=run(seed,a.assets,Blue);out.append(r);Path(__file__).with_name('A49_RESULTS.json').write_text(json.dumps(dict(scope='frozen C64 × two independent readers, observed source tuple splits, full BPE, no native ticks',blue_commit='6bac45cd84adcdad6d9e2420f44b452a5c1ae3c2',blue_geometry_sha=BLUE_SHA,blue_fast_sha=FAST,rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
