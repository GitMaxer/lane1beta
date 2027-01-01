"""A33 learned distributional geometry from observed word contexts.

FIT uses only actual normalized BPE identity and relative neighbour positions.
Held UD POS is used *only* for geometry evaluation, not FIT or a classifier.
Same 64D payload: HMT identity, context superposition, random projection,
PPMI-SVD. Exact sparse PPMI is a stronger larger-source comparator.
"""
from pathlib import Path
import argparse,json,collections
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.app import tokenizer
from ziwago.core import harmonic_microzones as h
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from .role_binding import RoleBinding

TRAIN="d68e06122a702464c613076523d56740f047e5bbe89dd90ec32737e04d952143"
OFFSETS=(-2,-1,1,2)

def sentences(path,sha,enc):
    verify(path,sha);cache={};out=[]
    for block in path.read_text().split("\n\n"):
        sent=[]
        for line in block.splitlines():
            r=line.split("\t")
            if len(r)!=10 or not r[0].isdigit():continue
            w=r[1].lower()
            if w not in cache:
                ids=tokenizer._bpe_encode_piece(" "+w,enc.vocab,enc.bpe_ranks,{})if w.isascii()and w.isalpha()else []
                cache[w]=int(ids[0])if len(ids)==1 else -1
            sent.append((cache[w],r[3]))
        if sent:out.append(sent)
    return out

def counts(sentences,vocab,features=None):
    rows=[];cols=[]
    for s in sentences:
        for i,(t,_pos)in enumerate(s):
            if t<0:continue
            for j,off in enumerate(OFFSETS):
                k=i+off
                if 0<=k<len(s)and s[k][0]>=0:rows.append(t);cols.append(j*vocab+s[k][0])
    x=sparse.coo_matrix((np.ones(len(rows),dtype=np.float32),(rows,cols)),shape=(vocab,4*vocab)).tocsr()
    if features is None:features=np.flatnonzero(np.asarray(x.sum(0)).ravel())
    return x[:,features],features

def ppmi(x):
    z=x.tocoo(copy=True);r=np.asarray(x.sum(1)).ravel();c=np.asarray(x.sum(0)).ravel();total=float(r.sum())
    z.data=np.maximum(np.log((z.data*total)/np.maximum(r[z.row]*c[z.col],1e-12)),0)
    z.eliminate_zeros();return z.tocsr()

def norm_sparse(x):
    n=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
    return sparse.diags(1/np.maximum(n,1e-12))@x

def held_labels(sents,eligible):
    d=collections.defaultdict(collections.Counter)
    for s in sents:
        for t,p in s:
            if t in eligible:d[t][p]+=1
    labels={}
    for t,c in d.items():
        p,n=c.most_common(1)[0]
        if sum(c.values())>=2 and n/sum(c.values())>=.8 and p not in ("PUNCT","X","SYM","NUM"):labels[t]=p
    return labels

def metric(G,ids,labels):
    if sparse.issparse(G):
        A=norm_sparse(G[ids]);S=(A@A.T).toarray()
    else:
        A=unit(G[ids]);S=A@A.T
    np.fill_diagonal(S,-np.inf);order=np.argsort(-S,axis=1,kind="stable")[:,:5]
    y=np.asarray([labels[i]for i in ids]);hit=y[order]==y[:,None]
    by={p:float(np.mean(hit[y==p,0]))for p in np.unique(y)}
    return dict(n=len(ids),top1=float(hit[:,0].mean()),top5_fraction=float(hit.mean()),macro_top1=float(np.mean(list(by.values()))),classes=by)

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,features=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    P=ppmi(X)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(v)));H=unit(h.encode(tab.bins,dtype=np.float64).reshape(-1,64))
    z=H[:,::2]+1j*H[:,1::2];m=abs(z);assert np.all(m>1e-12);z/=m
    # Fixed independent role permutations + phase role keys; geometry
    # learns from context superposition, not from held POS.
    perms=[rng.permutation(32)for _ in OFFSETS];keys=np.exp(1j*rng.uniform(-np.pi,np.pi,(4,32)))
    F=np.empty((len(features),64),np.float32)
    for j in range(4):
        k=np.flatnonzero(features//v==j);tok=features[k]%v
        F[k]=RoleBinding.real(z[tok][:,perms[j]]*keys[j]).astype(np.float32)/np.sqrt(32)
    R=rng.choice(np.array([-1.,1.],np.float32),size=F.shape)/np.sqrt(64)
    models={"identity_hmt":H,"count_phase":X@F,"ppmi_phase":P@F,"count_random":X@R,"ppmi_random":P@R,"sparse_ppmi":P}
    # FIT-only SVD: all nonzero fit rows; output 64D.
    svd=TruncatedSVD(n_components=64,n_iter=5,random_state=seed)
    svd.fit(P[eligible]);models["ppmi_svd"]=svd.transform(P)
    results={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        lab=held_labels(ss,set(map(int,eligible)));ids=np.asarray(sorted(lab),int)
        results[src]=dict(types=len(ids),labels=dict(collections.Counter(lab.values())),metrics={k:metric(G,ids,lab)for k,G in models.items()})
    assert generation(enc)==g0
    return dict(seed=seed,fit_types=len(eligible),feature_count=len(features),fit_pairs=int(X.sum()),nnz=X.nnz,results=results,
        model_metadata=dict(context_feature_table_bytes=F.nbytes,random_table_bytes=R.nbytes,svd_basis_bytes=svd.components_.nbytes,point_fp32_bytes=256,sparse_bytes=P.data.nbytes+P.indices.nbytes+P.indptr.nbytes))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (9701,9702,9703):
        q=run(seed,a.assets);rows.append(q);print(seed,{s:{k:round(v["macro_top1"],3)for k,v in c["metrics"].items()}for s,c in q["results"].items()},flush=True)
        Path(__file__).with_name("A33_RESULTS.json").write_text(json.dumps(dict(scope="real UD contexts FIT-only, held POS geometric proximity, no classifier/native speech",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
