"""M147: frozen-reference local PPMI before HDC/spectral projection.

Raw word-context counts are additive and source-withdrawable. A pinned
context prior is learned on the first independent article half only;
row-local positive PMI rejects background frequency. Neither SimLex nor
held article geometry defines the learned projection; fixed candidates.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .benchmark_corpus_hdc_geometry import source,matrices,codes,evaluate,normalize,WIKI_SHA,SIM_SHA,WIKI_URL

def prior(m,exponent=.75):
    marg=np.asarray(m.sum(0),dtype=np.float64).ravel()
    # Full pinned vocabulary, smoothing for absent reference contexts.
    p=(marg+1.)**exponent;return p/p.sum()

def local_ppmi(m,p,shift=0.):
    if not sparse.isspmatrix_csr(m) or np.any(m.data<0) or p.shape!=(m.shape[1],) or np.any(p<=0):raise ValueError('nonnegative sparse row counts and pinned positive prior')
    q=m.tocoo();r=np.asarray(m.sum(1),dtype=np.float64).ravel()
    z=np.maximum(np.log(q.data.astype(np.float64)/(r[q.row]*p[q.col]))-shift,0.)
    out=sparse.csr_matrix((z,(q.row,q.col)),shape=m.shape);out.eliminate_zeros();return out

def sketch(m,code):
    return m@code

def stability(u,v,common):
    uu=normalize(u[common]);vv=normalize(v[common]);valid=np.where((np.linalg.norm(uu,axis=1)>0)&(np.linalg.norm(vv,axis=1)>0))[0]
    scores=uu@vv.T
    return dict(n=len(valid),same_cos=float(np.mean(np.diag(scores)[valid])),different_cos=float(np.mean(scores[valid,np.roll(valid,1)])),top1=float(np.mean(np.argmax(scores[valid],axis=1)==valid)))

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab)
    rng=np.random.default_rng(146101);per=rng.permutation(len(docs));half=len(docs)//2;first=per[:half];second=per[half:];a=matrices(encoded,first,n);b=matrices(encoded,second,n);allm=[x+y for x,y in zip(a,b)];source_doc=int(first[0]);drop=matrices(encoded,[source_doc],n)
    rows=[(ix[s['word1']],ix[s['word2']],float(s['SimLex999']),s['POS'],float(s['Assoc(USF)'])) for s in sl if s['word1'] in ix and s['word2'] in ix]
    common=sorted(set(x for r in rows for x in r[:2]));out={}
    # Predeclared priors and shifts. Independent article half establishes
    # context stability; labels only audit each fixed representation.
    for mode in ('bag','ordered'):
        aa=[sum(a)] if mode=='bag' else a;bb=[sum(b)] if mode=='bag' else b;mm=[sum(allm)] if mode=='bag' else allm;dd=[sum(drop)] if mode=='bag' else drop
        affected=np.zeros(n,bool)
        for q in dd:affected|=np.diff(q.indptr)>0
        for exponent in (.75,1.):
            for shift in (0.,1.):
                pp=[prior(x,exponent) for x in aa]
                u=[local_ppmi(x,p,shift) for x,p in zip(aa,pp)];v=[local_ppmi(x,p,shift) for x,p in zip(bb,pp)];whole=[local_ppmi(x,p,shift) for x,p in zip(mm,pp)]
                # Local source withdrawal is reconstructed only on affected rows.
                keep=[local_ppmi(x-y,p,shift) for x,y,p in zip(mm,dd,pp)];local=[local_ppmi((x-y)[affected],p,shift) for x,y,p in zip(mm,dd,pp)]
                for z,w,l in zip(whole,keep,local):
                    assert (z[~affected]!=w[~affected]).nnz==0 and (w[affected]!=l).nnz==0
                all_sparse=sparse.hstack(whole,format='csr');key=f'{mode}:{exponent}:{shift}';results={'exact_ppmi':evaluate(all_sparse,rows,sparse_mode=True),'unaffected_exact':int((~affected).sum()),'affected_local_refit_exact':int(affected.sum()),'outcomes':{}}
                for width in (64,256,512):
                    code=codes(n,width,147000+width).astype(np.float64);rand=np.random.default_rng(147101);outputs=[np.zeros((n,width)) for _ in range(3)];correct=np.zeros((int(affected.sum()),width))
                    for i,(x,y,z,l) in enumerate(zip(u,v,whole,local)):
                        c=code if mode=='bag' else code[:,rand.permutation(width)]*rand.choice((-1,1),size=width)
                        outputs[0]+=sketch(x,c);outputs[1]+=sketch(y,c);outputs[2]+=sketch(z,c);correct+=sketch(l,c)
                    x,y,z=outputs;candidate=z.copy();candidate[affected]=correct
                    assert np.array_equal(candidate[~affected],z[~affected])
                    results['outcomes'][str(width)]=dict(simlex=evaluate(z,rows),stability=stability(x,y,common),shuffled=evaluate(z[np.random.default_rng(147101+width).permutation(n)],rows),logical_bytes=z.astype(np.float32).nbytes)
                # Same fixed projection applied to disjoint article views.
                # Fit spectral model on first-half alone (not second or SimLex).
                if exponent==.75 and shift==0.:
                    first_sparse=sparse.hstack(u,format='csr');second_sparse=sparse.hstack(v,format='csr')
                    svd=TruncatedSVD(n_components=128,n_iter=5,random_state=147101);x=svd.fit_transform(first_sparse);y=svd.transform(second_sparse);z=svd.transform(all_sparse)
                    results['spectral128']=dict(simlex=evaluate(z,rows),stability=stability(x,y,common),explained_variance=float(svd.explained_variance_ratio_.sum()),logical_bytes=z.astype(np.float32).nbytes)
                out[key]=results;print(key,{k:round(z['simlex']['all']['rho'],4) for k,z in results['outcomes'].items()},'exact',results['exact_ppmi']['all']['rho'],flush=True)
    return dict(scope='pinned reference distribution, row-local PPMI, HDC projection vs first-half learned spectral geometry, exact source withdrawal',sources=[WIKI_URL,'https://fh295.github.io/simlex','https://aclanthology.org/Q15-1016/'],archive_sha=WIKI_SHA,simlex_sha=SIM_SHA,articles=len(docs),vocabulary=n,tokens=sum(counts.values()),simlex_pairs=len(rows),outcomes=out,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
