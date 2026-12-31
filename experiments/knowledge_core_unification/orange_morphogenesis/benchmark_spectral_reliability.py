"""M385 source-only calibration of packed bipolar spectral coordinate weights.
Article-disjoint FIT/CAL-A/CAL-B/support. No SimLex labels used for calibration.
Fixed width and learned basis, compare predetermined singular-value exponents.
"""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .benchmark_corpus_hdc_geometry import source,matrices,evaluate,WIKI_SHA,WIKI_URL,SIM_SHA
from .benchmark_corpus_scale_ppmi import stream,aggregate,W103_SHA,W103_URL
from .corpus_ppmi_primitives import prior,local_ppmi
def run(seed,assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));ref=sum(matrices(encoded,per[:314],n));q=prior(ref,.75);path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA;exclude={tuple(d[0])for d in docs if d};M=[sparse.csr_matrix((n,n),dtype=np.int64)for _ in range(4)];buffers=[[]for _ in M];sizes=[0]*4;tokens=[0]*4;articles=[0]*4;total=0
    def flush():
        for j in range(4):
            if buffers[j]:M[j]=M[j]+aggregate(buffers[j],n);buffers[j].clear();sizes[j]=0
    for title,doc,_ in stream(path,exclude):
        h=int(sha256(repr((seed,title)).encode()).hexdigest()[:8],16);group=3 if h%5 else (0 if (h//5)%10<6 else 1 if (h//5)%10<8 else 2);enc=[np.asarray([ix.get(w,-1)for w in row],dtype=np.int32)for row in doc];size=sum(map(len,enc));total+=size;tokens[group]+=size;articles[group]+=1;buffers[group].append(enc);sizes[group]+=size
        if max(sizes)>160000:flush()
        if total>=10_000_000:break
    flush();print(seed,'split',tokens,articles,flush=True)
    fit,a,b,support=[local_ppmi(m,q,1.)for m in M];svd=TruncatedSVD(n_components=1024,n_iter=3,random_state=seed);t=time.perf_counter();svd.fit(fit);spectral=svd.components_.T.copy();train_seconds=time.perf_counter()-t;bipolar=np.where(spectral>=np.median(spectral,axis=0,keepdims=True),1.,-1.)
    # CAL objective same observed coordinate versus frequency-matched nearby
    # row (sort by combined counts then fixed circular pair within frequency).
    ca=np.asarray(M[1].sum(1)).ravel();cb=np.asarray(M[2].sum(1)).ravel();eligible=np.flatnonzero((ca>=5)&(cb>=5));freq=ca+cb;eligible=eligible[np.argsort(freq[eligible],kind='stable')];r=np.random.default_rng(seed+3850);groups=np.array_split(eligible,max(1,len(eligible)//32));left=[];right=[]
    for group in groups:
        if len(group)<2:continue
        order=r.permutation(group);left.extend(order);right.extend(np.roll(order,1))
    u,v=np.asarray(left),np.asarray(right);assert len(u)>50
    # Human scores accessed only by evaluate() after CAL choices are frozen.
    rows=[(ix[r['word1']],ix[r['word2']],float(r['SimLex999']),r['POS'],float(r['Assoc(USF)']))for r in sl if r['word1']in ix and r['word2']in ix];A=a@bipolar;B=b@bipolar;H=support@bipolar
    def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    out={}
    for width in (256,512,1024):
        values=svd.singular_values_[:width]/max(svd.singular_values_[0],1e-12);cal={}
        for power in (0.,.5,1.,2.):
            w=values**power;aa=norm(A[:,:width]*w);bb=norm(B[:,:width]*w);good=np.sum(aa[u]*bb[u],axis=1);sham=np.sum(aa[u]*bb[v],axis=1);cal[str(power)]={'contrast':float(np.mean(good-sham)),'same':float(np.mean(good)),'sham':float(np.mean(sham))}
        chosen=max(cal,key=lambda k:cal[k]['contrast']);audits={k:evaluate(H[:,:width]*(values**float(k)),rows)['all']for k in cal}
        out[str(width)]={'cal':cal,'chosen':chosen,'human_audit':audits,'selected':audits[chosen]}
    return dict(seed=seed,tokens=tokens,articles=articles,fit_seconds=train_seconds,cal_words=len(u),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();panels=[]
    for seed in (385101,385111,385121):
        x=run(seed,a.assets);panels.append(x);print(x,flush=True);a.out.write_text(json.dumps(dict(complete=len(panels)==3,scope='source-only FIT and independent CAL singular weighting vs fixed unweighted, human similarity audit only, no native semantic output',wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,simlex_sha=SIM_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
