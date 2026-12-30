"""Independent exact forward-source dense chunk oracle vs HDC37 packed LUT, synthetic full-vocab size."""
import hashlib,json,os,resource,sys,time
import numpy as np
from banked_bipolar import FastBank
from factorized_lut import PackedLUT
from osc_recognition import rng

def oracle(s,path,chunk=128):
    p=[];sgn=[]
    for i,d in enumerate(s.shape):
        r=rng(s.seed,'factorized-bipolar-path',[path,i]);p.append(r.permutation(d));sgn.append(r.integers(0,2,d,dtype=np.int8)*2-1)
    t=s.trace.reshape(-1).astype(np.int64);out=[]
    for a in range(0,s.vocab,chunk):
        b=min(a+chunk,s.vocab);f=[]
        for k,d in enumerate(s.shape):
            v=np.unpackbits(s.books[k][a:b],axis=1,count=d,bitorder='little').astype(np.int8)*2-1
            f.append(v[:,p[k]]*sgn[k]);
        x=f[0]
        for q in f[1:]:x=x.reshape(len(q),-1,1)*q[:,None,:]
        z=x.reshape(b-a,-1).astype(np.int64)@t
        assert np.all((z>=-2**31)&(z<2**31));out.append(z.astype(np.int32))
    return np.concatenate(out)

def run():
    p=PackedLUT(os.environ['ORANGE_FB_BINARY']);rows=[]
    for i,shape in enumerate(((4096,),(64,64),(16,16,16))):
        s=FastBank(13201+i,shape,50257);r=np.random.default_rng(13301+i)
        s.trace=r.integers(-32768,32768,shape,dtype=np.int16);s.trace.flat[0]=-32768;s.trace.flat[-1]=32767
        for path in ((17,9,3),(3,9,17)):
            a=time.perf_counter();q=p.scores(s,path);b=time.perf_counter();z=oracle(s,path);c=time.perf_counter();assert np.array_equal(q,z)
            rows.append(dict(shape=shape,path=path,vocab=s.vocab,sha=hashlib.sha256(q.tobytes()).hexdigest(),argmax=int(q.argmax()),max_score=int(q.max()),min_score=int(q.min()),equal_bytes=q.nbytes,book_bytes=s.book_bytes,packed_seconds=b-a,oracle_seconds=c-b))
    return dict(rows=rows,exact_scores=sum(x['vocab']for x in rows),synthetic_size_matched_full_vocab=True,native=False,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 x=run();open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n');print(x)
