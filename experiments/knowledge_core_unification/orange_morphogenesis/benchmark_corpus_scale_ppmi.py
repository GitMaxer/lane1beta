"""M154 source-disjoint larger corpus geometry with pinned prior/projection.
WikiText-103 first train shard, complete articles, exclude WikiText2
article-title identities, fixed known vocabulary from previous stage.
Nested observed support 2/5/10M tokens; no SimLex tuning. Stream batches
of complete articles, no raw corpus or learned weights committed.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy import sparse
from .benchmark_corpus_hdc_geometry import source,matrices,codes,evaluate,WORD,HEAD,WIKI_SHA,SIM_SHA,WIKI_URL
from .benchmark_corpus_ppmi_geometry import prior,local_ppmi,stability
W103_SHA='eda855422d336638fe4507fe7b7a7961f3f7b821a93306bab7b43578e243a2ca'
W103_URL='https://huggingface.co/datasets/Salesforce/wikitext/tree/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-103-raw-v1'
def stream(path,exclude):
    import pyarrow.parquet as pq
    title=None;doc=[];seen=set();skipped=0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['text']):
        for row in batch.column(0).to_pylist():
            words=WORD.findall(row.lower())
            if HEAD.fullmatch(row):
                if title is not None and doc:
                    if title not in exclude and title not in seen:
                        seen.add(title);yield title,doc,skipped
                    else:skipped+=1
                title=tuple(words);doc=[]
            if words and title is not None:doc.append(words)
    if title is not None and doc and title not in exclude and title not in seen:yield title,doc,skipped

def aggregate(batch,n):
    if not batch:return sparse.csr_matrix((n,n),dtype=np.int64)
    return sum(matrices(batch,range(len(batch)),n)).astype(np.int64)

def run(assets):
    docs,encoded,vocab,ix,counts,sl=source(assets);n=len(vocab);rng=np.random.default_rng(148101);per=rng.permutation(len(docs));ref=sum(matrices(encoded,per[:314],n));q=prior(ref,.75)
    base=sum(matrices(encoded,per[314:-16],n));rows=[(ix[s['word1']],ix[s['word2']],float(s['SimLex999']),s['POS'],float(s['Assoc(USF)'])) for s in sl if s['word1'] in ix and s['word2'] in ix];common=sorted(set(x for r in rows for x in r[:2]))
    proj={w:codes(n,w,147000+w).astype(np.float64) for w in (256,512,1024)}
    def metrics(count):
        z=local_ppmi(count,q,1.);return dict(exact=evaluate(z,rows,sparse_mode=True),hdc={str(w):evaluate(z@p,rows) for w,p in proj.items()},nonzero_rows=int(np.sum(np.diff(z.indptr)>0)),count_nnz=count.nnz)
    baseline=metrics(base);path=assets/'wikitext103'/'train0.parquet';assert sha256(path.read_bytes()).hexdigest()==W103_SHA
    exclude={tuple(d[0]) for d in docs if d};a=sparse.csr_matrix((n,n),dtype=np.int64);b=a.copy();buffers=[[],[]];sizes=[0,0];budget=(2_000_000,5_000_000,10_000_000);tokens=known=articles=0;out=[];chosen=None;skipped=0;digest=sha256()
    def flush():
        nonlocal a,b
        if buffers[0]:a=a+aggregate(buffers[0],n);buffers[0].clear();sizes[0]=0
        if buffers[1]:b=b+aggregate(buffers[1],n);buffers[1].clear();sizes[1]=0
    for title,doc,skipped in stream(path,exclude):
        enc=[np.asarray([ix.get(w,-1) for w in row],dtype=np.int32) for row in doc];size=sum(map(len,enc));tokens+=size;known+=sum(int((row>=0).sum()) for row in enc);articles+=1
        g=articles%2;buffers[g].append(enc);sizes[g]+=size
        digest.update(sha256(repr(title).encode()).digest())
        if chosen is None and size>=5000:chosen=enc
        if max(sizes)>160000:flush()
        if len(out)<len(budget) and tokens>=budget[len(out)]:
            flush();z=a+b;m=metrics(z);m.update(tokens=tokens,known_tokens=known,articles=articles,skipped_titles=skipped,source_order_pin=digest.hexdigest());out.append(m);print(tokens,articles,m['exact']['all']['rho'],{w:r['all']['rho'] for w,r in m['hdc'].items()},flush=True)
            if len(out)==len(budget):break
    flush();whole=a+b;cross={}
    for width,p in proj.items():cross[str(width)]=stability(local_ppmi(a,q,1.)@p,local_ppmi(b,q,1.)@p,common)
    if chosen is None:raise AssertionError('large actual source required')
    d=aggregate([chosen],n);af=np.flatnonzero(np.diff(d.indptr));after=whole-d;after.eliminate_zeros();before=local_ppmi(whole,q,1.);full=local_ppmi(after,q,1.);local=local_ppmi(after[af],q,1.);mask=np.ones(n,bool);mask[af]=False
    assert (full[af]!=local).nnz==0 and (full[mask]!=before[mask]).nnz==0
    return dict(scope='scale of real additional articles, pinned context prior/known vocabulary, exact row-local source withdrawal, independent corpus half stability',sources=[WIKI_URL,W103_URL,'https://fh295.github.io/simlex','https://aclanthology.org/Q15-1016/'],wiki2_sha=WIKI_SHA,wiki103_shard_sha=W103_SHA,simlex_sha=SIM_SHA,vocabulary=n,baseline_wiki2_support=baseline,outcomes=out,independent_halves=cross,withdrawal=dict(source_tokens=sum(map(len,chosen)),affected_words=len(af),unaffected_exact=int(mask.sum()),local_exact=len(af)),complete=len(out)==len(budget))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();z=run(a.assets);a.out.write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
