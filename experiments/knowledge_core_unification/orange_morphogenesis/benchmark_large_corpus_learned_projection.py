"""M376 learned context projection from independent actual corpus.
Same pinned Wiki2 prior and known vocabulary, split fresh source-disjoint
Wiki103 articles into FIT projection and SUPPORT geometry by title hash.
Compare random sparse/dense bipolar and FIT spectral real/bipolar nested
prefixes. Local support withdrawal retains exact source row semantics.
Human similarity audit only; source geometry, not lexical fact discovery.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .benchmark_corpus_hdc_geometry import source,matrices,codes,evaluate,WIKI_SHA,WIKI_URL,SIM_SHA
from .benchmark_corpus_scale_ppmi import stream,aggregate,W103_SHA,W103_URL
from .corpus_ppmi_primitives import prior,local_ppmi
from .corpus_context_bank import project_rows
def run(seed,assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));ref=sum(matrices(encoded,per[:314],n));q=prior(ref,.75);path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA;exclude={tuple(d[0])for d in docs if d};A=sparse.csr_matrix((n,n),dtype=np.int64);B=A.copy();buffers=[[],[]];sizes=[0,0];tokens=[0,0];articles=[0,0];selected=None;total=0
    def flush():
        nonlocal A,B
        if buffers[0]:A=A+aggregate(buffers[0],n);buffers[0].clear();sizes[0]=0
        if buffers[1]:B=B+aggregate(buffers[1],n);buffers[1].clear();sizes[1]=0
    for title,doc,skip in stream(path,exclude):
        group=int(sha256(repr((seed,title)).encode()).hexdigest()[:8],16)%5!=0;group=int(group);enc=[np.asarray([ix.get(w,-1)for w in row],dtype=np.int32)for row in doc];size=sum(map(len,enc));total+=size;tokens[group]+=size;articles[group]+=1;buffers[group].append(enc);sizes[group]+=size
        if group==1 and selected is None and size>=5000:selected=enc
        if max(sizes)>160000:flush()
        if total>=10_000_000:break
    flush();assert selected is not None and min(tokens)>1_000_000;print(seed,'actual split',tokens,articles,flush=True)
    # FIT only: no SUPPORT statistics or human scores enter learned basis.
    fit=local_ppmi(A,q,1.);support=local_ppmi(B,q,1.);t=time.perf_counter();svd=TruncatedSVD(n_components=1024,n_iter=3,random_state=seed);svd.fit(fit);spectral=svd.components_.T.copy();train_seconds=time.perf_counter()-t;print(seed,'projection learned',train_seconds,flush=True)
    # Balanced bipolar sign per FIT-derived spectral column (median threshold
    # computed on the FIT loadings only). Same nested prefix geometry.
    bipolar=np.where(spectral>=np.median(spectral,axis=0,keepdims=True),1.,-1.)
    dense=np.random.default_rng(seed+376000).choice((-1.,1.),size=(n,1024));sparse_code=codes(n,1024,148024).astype(float);projections={'spectral':spectral,'bipolar_learned':bipolar,'dense_random':dense,'sparse_random':sparse_code}
    rows=[(ix[r['word1']],ix[r['word2']],float(r['SimLex999']),r['POS'],float(r['Assoc(USF)']))for r in sl if r['word1']in ix and r['word2']in ix];result={}
    # Same SUPPORT articles and exact PPMI, human values not used in fitting.
    for name,p in projections.items():
        result[name]={}
        for width in (256,512,1024):
            zz=support@p[:,:width];result[name][str(width)]=evaluate(zz,rows)['all'];del zz
    # Actual source-local withdrawal. Numerical equality of projected values
    # under sparse operator checked on affected vs full rebuilt source rows.
    delta=aggregate([selected],n);aff=np.flatnonzero(np.diff(delta.indptr));after=B-delta;after.eliminate_zeros();before=local_ppmi(B,q,1.);full=local_ppmi(after,q,1.);local=local_ppmi(after[aff],q,1.);mask=np.ones(n,bool);mask[aff]=False;assert (full[aff]!=local).nnz==0 and (full[mask]!=before[mask]).nnz==0
    a1=full[aff]@bipolar[:,:1024];a2=local@bipolar[:,:1024];assert np.array_equal(a1,a2)
    return dict(seed=seed,tokens=tokens,articles=articles,fit_projection_seconds=train_seconds,explained_variance=float(svd.explained_variance_ratio_.sum()),exact_sparse=evaluate(support,rows,sparse_mode=True)['all'],projections=result,withdrawal=dict(affected=len(aff),unaffected_exact=int(mask.sum()),local_bipolar_exact=len(aff)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();panels=[]
    for seed in (376101,376111,376121):
        x=run(seed,a.assets);panels.append(x);print(x,flush=True)
        a.out.write_text(json.dumps(dict(scope='large independent observed article FIT projection and SUPPORT source geometry, nested widths, learned spectral/bipolar vs random, exact source-local withdrawal, human audit only',sources=[WIKI_URL,W103_URL,'https://fh295.github.io/simlex','https://aclanthology.org/Q15-1016/'],wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,simlex_sha=SIM_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
