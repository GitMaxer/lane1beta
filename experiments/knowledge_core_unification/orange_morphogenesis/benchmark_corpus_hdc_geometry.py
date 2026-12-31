"""M146 corpus-observed distributed context geometry.
Train-only WikiText2 raw text, independent article groups, no human
similarity scores or activity labels in vocabulary/geometry construction.
Integer random indexing supports exact article contribution withdrawal.
SimLex evaluation and exact lexical row access are diagnostics, not
source-qualified native cue routing or learned language generation.
"""
import argparse,json,re,zipfile,csv,io
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_bpe_geometry_acquisition import feature
WIKI_SHA='49280f3dd993cbdfd322186194133d5d1935f81e1c91064c239f2a70ebb02701'
SIM_SHA='30f40eb18f41b08b65dfbc328f473e8b69ba444b1c9d053c1adde2324fc76315'
WIKI_URL='https://huggingface.co/datasets/Salesforce/wikitext/tree/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-2-raw-v1'
WORD=re.compile(r"[a-z]+(?:'[a-z]+)?")
HEAD=re.compile(r'\s*= [^=]+ =\s*')
def source(assets):
    import pyarrow.parquet as pq
    path=assets/'wikitext'/'train.parquet';assert sha256(path.read_bytes()).hexdigest()==WIKI_SHA
    texts=pq.read_table(path)['text'].to_pylist();docs=[];doc=[]
    for row in texts:
        if HEAD.fullmatch(row) and doc:docs.append(doc);doc=[]
        words=WORD.findall(row.lower())
        if words:doc.append(words)
    if doc:docs.append(doc)
    counts=Counter(w for d in docs for row in d for w in row);vocab=sorted(w for w,n in counts.items() if n>=5);ix={w:i for i,w in enumerate(vocab)};encoded=[[np.asarray([ix.get(w,-1) for w in row],dtype=np.int32) for row in d] for d in docs]
    sim=assets/'simlex'/'SimLex-999.zip';assert sha256(sim.read_bytes()).hexdigest()==SIM_SHA
    with zipfile.ZipFile(sim) as z:
        with z.open('SimLex-999/SimLex-999.txt') as f:sl=list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8'),delimiter='\t'))
    return docs,encoded,vocab,ix,counts,sl

def matrices(docs,ids,n,radius=3):
    """Integer counts, no crossings of actual paragraph boundaries."""
    pairs=[([],[]) for _ in range(radius*2)]
    for i in ids:
        for row in docs[i]:
            for o in range(1,radius+1):
                if len(row)<=o:continue
                a,b=row[:-o],row[o:];valid=(a>=0)&(b>=0);a,b=a[valid],b[valid]
                pairs[o-1][0].append(a);pairs[o-1][1].append(b)
                pairs[radius+o-1][0].append(b);pairs[radius+o-1][1].append(a)
    out=[]
    for a,b in pairs:
        u=np.concatenate(a);v=np.concatenate(b);m=sparse.coo_matrix((np.ones(len(u),dtype=np.int32),(u,v)),shape=(n,n)).tocsr()
        m.sum_duplicates();out.append(m)
    return out

def codes(n,d,seed,sparsity=8):
    rng=np.random.default_rng(seed);v=np.zeros((n,d),dtype=np.int32)
    for i in range(n):
        pos=rng.choice(d,sparsity,replace=False);v[i,pos[:sparsity//2]]=1;v[i,pos[sparsity//2:]]=-1
    return v

def sketch(mats,base,freq,mode,seed):
    # Frozen inverse-frequency weights (integer); weighted coordinates
    # remain exact sums and support local source subtraction.
    f=np.asarray(freq,float);w=np.maximum(1,np.rint(16/np.sqrt(f/np.median(f)))).astype(np.int32).clip(1,32)
    a=np.zeros(base.shape,dtype=np.int32);rng=np.random.default_rng(seed+4000);d=base.shape[1]
    for i,m in enumerate(mats):
        c=base if mode=='bag' else base[:,rng.permutation(d)]*rng.choice((-1,1),size=d).astype(np.int32)
        a+=(m@(c*w[:,None])).astype(np.int32)
    return a

def normalize(x):
    a=np.asarray(x,float);return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)

def evaluate(v,rows,*,sparse_mode=False):
    a=np.asarray([r[0] for r in rows]);b=np.asarray([r[1] for r in rows]);truth=np.asarray([r[2] for r in rows]);pos=np.asarray([r[3] for r in rows]);assoc=np.asarray([r[4] for r in rows])
    if sparse_mode:
        x=v[a];y=v[b];norm=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel()*np.asarray(y.multiply(y).sum(1)).ravel());pred=np.asarray(x.multiply(y).sum(1)).ravel()/np.maximum(norm,1e-12);valid=norm>1e-12
    else:
        x=v[a];y=v[b];norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1);pred=np.sum(x*y,axis=1)/np.maximum(norm,1e-12);valid=norm>1e-12
    def val(q):
        z=q&valid;n=int(z.sum());r=float(spearmanr(truth[z],pred[z]).statistic) if n>=3 else None
        return dict(n=n,rho=r if r is not None and np.isfinite(r) else None)
    med=float(np.median(assoc))
    return dict(all=val(np.ones(len(a),bool)),noun=val(pos=='N'),verb=val(pos=='V'),adj=val(pos=='A'),high_association=val(assoc>=med),low_association=val(assoc<med))

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab)
    rng=np.random.default_rng(146101);per=rng.permutation(len(docs));half=len(docs)//2;first=per[:half];second=per[half:];a=matrices(encoded,first,n);b=matrices(encoded,second,n);allm=[x+y for x,y in zip(a,b)]
    f=np.asarray([counts[w] for w in vocab]);rows=[]
    for s in sl:
        if s['word1'] in ix and s['word2'] in ix:rows.append((ix[s['word1']],ix[s['word2']],float(s['SimLex999']),s['POS'],float(s['Assoc(USF)'])))
    common=sorted(set(x for r in rows for x in r[:2]));native=Native(assets,146101);key=np.zeros((n,64),dtype=np.float32)
    for i in common:key[i]=feature(native.views(tuple(native.ids(vocab[i]))),'position_map')
    base=evaluate(key,rows);assert native.pins()==native.initial
    # PPMI full sparse diagnostic, no model tuning with SimLex.
    m=sum(allm);co=m.tocoo();r=np.asarray(m.sum(1)).ravel();c=np.asarray(m.sum(0)).ravel();total=float(co.data.sum());p=np.log(np.maximum(co.data.astype(float)*total/np.maximum(r[co.row]*c[co.col],1),1));pp=sparse.csr_matrix((p,(co.row,co.col)),shape=m.shape);pp.eliminate_zeros()
    outcomes={};source_doc=int(first[0]);drop=matrices(encoded,[source_doc],n);affected=np.zeros(n,bool)
    for q in drop:affected|=np.diff(q.indptr)>0
    for width in (64,256,512,1024):
        code=codes(n,width,146000+width);outcomes[str(width)]={}
        for mode in ('bag','ordered'):
            u=sketch(a,code,f,mode,146101);v=sketch(b,code,f,mode,146101);both=u+v;direct=sketch(allm,code,f,mode,146101);assert np.array_equal(both,direct)
            # Held articles are independent observed contexts, not a held
            # identity test. Compare same-word correspondence across halves.
            uu=normalize(u[common]);vv=normalize(v[common]);both_nonzero=(np.linalg.norm(uu,axis=1)>0)&(np.linalg.norm(vv,axis=1)>0);ss=uu@vv.T;valid=np.where(both_nonzero)[0]
            rr=float(np.mean(np.diag(ss)[valid]));sh=float(np.mean(ss[valid,np.roll(valid,1)]));rank=float(np.mean(np.argmax(ss[valid],axis=1)==valid))
            removed=sketch(drop,code,f,mode,146101);without=sketch([mm-dm for mm,dm in zip(allm,drop)],code,f,mode,146101)
            assert np.array_equal(both-removed,without) and np.array_equal(both[~affected],without[~affected])
            rand=np.random.default_rng(146101+width).permutation(n)
            outcomes[str(width)][mode]=dict(simlex=evaluate(both,rows),shuffled=evaluate(both[rand],rows),article_half_same_cos=rr,article_half_shuffled_cos=sh,article_half_exact_top1=rank,article_half_supported=len(valid),withdrawn_source_words=int(affected.sum()),changed_words=int(np.sum(np.any(both!=without,axis=1))),unrelated_words_exact=int((~affected).sum()),projection_additive_exact=True,source_withdrawal_exact=True,logical_bytes=both.nbytes)
    return dict(scope='corpus acquired HDC distributional word context geometry; exact identity diagnostic, no native physical route or claimed unseen word semantics',sources=[WIKI_URL,'https://fh295.github.io/simlex','https://redwood.berkeley.edu/wp-content/uploads/2018/01/kanerva2014computing.pdf','https://www.ercim.eu/publication/Ercim_News/enw50/sahlgren.html'],archive_sha=WIKI_SHA,simlex_sha=SIM_SHA,assets=ASSETS,articles=len(docs),tokens=sum(counts.values()),vocabulary=n,simlex_pairs=len(rows),simlex_words=len(common),native64=base,exact_sparse_ppmi=evaluate(pp,rows,sparse_mode=True),outcomes=outcomes,native_weights_frozen=True,complete=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print({k:v for k,v in z.items() if k!='outcomes'},flush=True)
