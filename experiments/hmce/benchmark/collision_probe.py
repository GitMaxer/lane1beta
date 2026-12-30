"""Fresh B1c exact identity collision discriminator; B1 source unmodified."""
import argparse,json,time,resource
from pathlib import Path
import numpy as np
import benchmark as b
SEEDS=(6067,6073,6089)
def world(seed):
    n=160;w=8;r=np.random.default_rng(seed)
    static=r.integers(w,size=(n//2,8));static=np.repeat(static,2,axis=0);alt=(static+1+r.integers(w-1,size=(n//2,8)).repeat(2,axis=0))%w
    prot=r.normal(size=(8,w,40));prot=4.5*prot/np.linalg.norm(prot,axis=-1,keepdims=True)
    tex=r.normal(0,1.6,size=(n,8,4))
    def obs(ids,repeats,changed=False):
        rows=np.repeat(ids,repeats);p=static[rows].copy()
        if changed:p[:,6:]=(p[:,6:]+np.array([1,3]))%w
        y=np.zeros((len(rows),8,w),'float32');y[np.arange(len(rows))[:,None],np.arange(8),p]=1
        for a in b.MULTI:y[np.arange(len(rows)),a,alt[rows,a]]=1
        x=np.einsum('nab,abc->nac',y,prot)/np.sqrt(y.sum(-1,keepdims=True));x=np.concatenate((x,tex[rows]),axis=2)+r.normal(0,.35,size=(len(rows),8,44))
        return x.reshape(len(rows),-1).astype('float32'), y.reshape(len(rows),-1),rows
    return { 'fit':obs(np.arange(64),8),'cal':obs(np.arange(64,96),4),'gallery':obs(np.arange(96,160),1),'query':obs(np.arange(96,160),1),'changed':obs(np.arange(96,160),1,True)}
def run(seed):
    d=world(seed);results=[]
    assert np.array_equal(d['gallery'][1][::2],d['gallery'][1][1::2]);assert not np.array_equal(d['gallery'][0][::2],d['gallery'][0][1::2]);assert np.array_equal(d['query'][1],d['gallery'][1])
    for mode in b.MODES:
        enc=b.Encoder(mode,8,d['fit'],d['cal'],seed);W,bias=b.ridge(enc.encode(d['fit'][0]),d['fit'][1]);cal=enc.encode(d['cal'][0])@W+bias;ts=np.zeros(8)
        for a in b.MULTI:ts[a]=b.threshold(cal[:,a*8:(a+1)*8],d['cal'][1][:,a*8:(a+1)*8])
        g=enc.encode(d['gallery'][0]);row={'seed':seed,'mode':mode,'model_bytes':enc.bytes()+W.nbytes+bias.nbytes+ts.astype('float32').nbytes,'gallery_bytes':g.nbytes,'latent_bytes':g.shape[1]*g.itemsize,'gallery_twin_exact':int(np.sum((g[::2]==g[1::2]).all(1))),'twin_pairs':len(g)//2}
        for condition in ('query','changed'):
            q=enc.encode(d[condition][0]);S=b.unit(q)@b.unit(g).T;i=np.arange(len(q));rival=i^1;exact=(S.argmax(1)==i);strict=(S[i,i]>S[i,rival]);ties=(S[i,i]==S[i,rival]);row[condition]={'top1':int(exact.sum()),'twin_pair_strict':int(strict.sum()),'twin_ties':int(ties.sum()),'n':len(q),'query_twin_exact':int(np.sum((q[::2]==q[1::2]).all(1))),'block_exact':b.pred_metrics(q@W+bias,d[condition][1],8,ts)['block_exact']}
        results.append(row)
    assert len({r['model_bytes'] for r in results})==1
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();t=time.perf_counter();v=sum((run(seed) for seed in SEEDS),[]);a.out.write_text(json.dumps({'seeds':SEEDS,'rows':v,'wall_s':time.perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2,allow_nan=False))
