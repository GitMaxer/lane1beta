import sys,json,hashlib
from pathlib import Path
import numpy as np
import panel as rp
from native_flat_scope import require
from source_bound_sbc import similarity
from conformal_source_sets import fit,predict,metrics
def synthetic(seed):
    rng=np.random.default_rng(seed);K=32;D=512;book=rng.choice(np.array([-1,1],np.int16),size=(K,D))
    def sample(n,low,high):
        y=rng.integers(0,K,n);p=rng.uniform(low,high,n);x=book[y]*np.where(rng.random((n,D))<p[:,None],-1,1)
        return x.astype(np.float32)@book.astype(np.float32).T/D,y
    ca,yc=sample(256,.05,.35);test,yt=sample(2048,.05,.35);shift,ys=sample(1024,.4,.49);ood=rng.choice(np.array([-1,1],np.float32),size=(1024,D))@book.astype(np.float32).T/D
    rows=[]
    for mode in ('absolute','relative'):
        for alpha in(.05,.1):
            q,k=fit(ca,yc,mode,alpha);rows.append(dict(mode=mode,alpha=alpha,q=q if np.isfinite(q)else None,k=k,exchangeable=metrics(predict(test,mode,q),yt),distribution_shift=metrics(predict(shift,mode,q),ys),ood=metrics(predict(ood,mode,q))))
    return dict(seed=seed,rows=rows)
def archive(path):
    raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'terminal actual source fork')
    p={q.source_id:q for q in rp.source_panel()};table=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in x['historical_address_roster']]
    keys=sorted({r['key']for r in table});out=[];labels=[];train=[];ids=[]
    for r in x['arms']['cue_token_raw']['actual_retrieval']:
        rawq=tuple(tuple(c)for c in r['raw_query']);rows=[];q=p[r['source']];k=q.key+(q.context.literal,q.operation)
        for v in table:
            ss=[similarity(a,b,x['geometry'][1],x['geometry'][2],j)for j,(a,b)in enumerate(zip(rawq,v['codes']))]
            s=sum(d*(1+.05*v['salience'])for d in ss if d>=.25)/x['geometry'][0]
            rows.append((v['episode_id'],v['key'],s))
        ranked=sorted((r for r in rows if r[2]>0),key=lambda z:(-z[2],z[0]))[:5];require([(i,round(v,4))for i,_,v in ranked]==list(zip(r['returned'],r['returned_scores'])),'exact actual raw native source rank')
        values=[max(v for i,z,v in rows if z==key)for key in keys];out.append(values);labels.append(keys.index(k));train.append(r['source']in x['train']);ids.append(r['source'])
    return dict(seed=x['seed'],sha=hashlib.sha256(raw).hexdigest(),keys=keys,scores=np.array(out),labels=np.array(labels),train=np.array(train),sources=ids)
def actual(a,b):
    require(a['keys']==b['keys'],'same declared semantic slot universe')
    rows=[]
    for mode in('absolute','relative'):
     for alpha in(.1,.25):
        q,k=fit(a['scores'][a['train']],a['labels'][a['train']],mode,alpha);rows.append(dict(mode=mode,alpha=alpha,threshold=q if np.isfinite(q)else None,k=k,calibration=int(sum(a['train'])),slots=len(a['keys']),same_owner_held=metrics(predict(a['scores'][~a['train']],mode,q),a['labels'][~a['train']]),independent_owner=metrics(predict(b['scores'],mode,q),b['labels']),descriptive_only=True,actual_unknown_dht_unavailable=True))
    return dict(calibration_seed=a['seed'],test_seed=b['seed'],source_shas=[a['sha'],b['sha']],rows=rows)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',synthetic=[synthetic(17601),synthetic(17603)],actual=actual(archive(Path(sys.argv[2])),archive(Path(sys.argv[3]))),no_authority=True),indent=2)+'\n')
