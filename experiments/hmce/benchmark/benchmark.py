"""HMCE-B1 detached synthetic benchmark; no native or external input."""
import argparse, json, time, resource
from pathlib import Path
import numpy as np
MODES=('A_typed','B_one','B_multi','C_hybrid','dense_PCA','dense_supervised')
SEEDS=(6031,6043,6053); WIDTHS=(8,16,32); FAMILIES=('independent','correlated','random_negative')
AX=8; SENSOR=44; MULTI=(4,5); RIDGE=.75

def ridge(x,y,lam=RIDGE):
    m=x.mean(0); n=y.mean(0); q=x-m
    w=np.linalg.solve(q.T@q+lam*np.eye(x.shape[1]),q.T@(y-n))
    return w.astype('float32'), (n-m@w).astype('float32')
def pca(x,k):
    m=x.mean(0); q=x-m
    _,v=np.linalg.eigh(q.T@q); w=v[:,-k:][:,::-1].copy()
    return w.astype('float32'),(-m@w).astype('float32')
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def make(seed,b,family):
    rng=np.random.default_rng(seed+100*b+100000*FAMILIES.index(family)); n=160
    ids=np.arange(n); kind=rng.integers(b,size=n//2); stat=rng.integers(b,size=(n//2,6,2)); stat[:,0,0]=kind
    if family=='correlated':
        for a in range(1,6):
            same=rng.random(n//2)<.88; stat[same,a,0]=(kind[same]+a)%b
    for a in MULTI:
        stat[:,a,1]=(stat[:,a,0]+1+rng.integers(b-1,size=n//2))%b
    stat=np.repeat(stat,2,axis=0); fake=stat[rng.permutation(n)] if family=='random_negative' else stat
    prototypes=rng.normal(size=(AX,b,40)); prototypes/=np.linalg.norm(prototypes,axis=2,keepdims=True); prototypes*=4.5
    texture=rng.normal(size=(n,AX,4))*1.6
    def generate(group,count,held,rep):
        # q includes only measured sensor signals; labels are never passed to encode.
        rows=np.repeat(group,count); m=len(rows); role=rng.integers(b,size=m); context=rng.integers(b,size=m)
        wanted=(role+context)%3==0
        for _ in range(100):
            bad=wanted!=held
            if not bad.any():break
            context[bad]=rng.integers(b,size=bad.sum());wanted=(role+context)%3==0
        assert np.all(wanted==held)
        physical=np.zeros((m,AX,b),dtype=np.float32); label=physical.copy(); rr=np.arange(m)
        for a in range(6):
            physical[rr,a,stat[rows,a,0]]=1;label[rr,a,fake[rows,a,0]]=1
            if a in MULTI:physical[rr,a,stat[rows,a,1]]=1;label[rr,a,fake[rows,a,1]]=1
        physical[rr,6,role]=1;physical[rr,7,context]=1
        label[rr,6,rng.integers(b,size=m) if family=='random_negative' else role]=1
        label[rr,7,rng.integers(b,size=m) if family=='random_negative' else context]=1
        f=np.einsum('nab,abc->nac',physical,prototypes)/np.sqrt(physical.sum(2,keepdims=True))
        x=np.concatenate((f,texture[rows]),axis=2)+rng.normal(0,.35,size=(m,AX,SENSOR))
        if family=='correlated': # real sensor cross-coupling not supplied to decoder
            x[:,:,:40]+=0.18*np.roll(f,1,axis=1)
        return x.reshape(m,-1).astype('float32'),label.reshape(m,-1),rows,role,context,np.full(m,rep)
    groups={'fit':ids[:80],'cal':ids[80:112],'test':ids[112:]}
    return {'fit':generate(groups['fit'],8,False,0),'cal':generate(groups['cal'],4,False,0),
            'test_known':generate(groups['test'],4,False,0),'test_held':generate(groups['test'],4,True,0),
            'cal_gallery':generate(groups['cal'][:24],1,False,1),'cal_query':generate(groups['cal'][:24],2,True,2),
            'cal_unknown':generate(groups['cal'][24:],2,True,3),'test_gallery':generate(groups['test'][:36],1,False,1),
            'test_query':generate(groups['test'][:36],2,True,2),'test_same':generate(groups['test'][:36],2,False,3),
            'test_unknown':generate(groups['test'][36:],2,True,4)}

def fold(y,k,b):
    q=y.reshape(-1,AX,b); out=np.zeros((len(y),AX,k),'float32')
    for i in range(b):out[:,:,i%k]=np.maximum(out[:,:,i%k],q[:,:,i])
    return out

def threshold(scores,y):
    # fixed grid, ties select stronger threshold (less false acceptance), CAL only.
    opts=(.10,.20,.30,.40,.50,.60,.70,.80,.90)
    def f(t):
        p=scores>=t;tp=np.sum(p*y);return 2*tp/max(1,np.sum(p)+np.sum(y))
    return max(opts,key=lambda t:(f(t),t))

class Encoder:
    def __init__(self,mode,b,fit,cal,seed):
        self.mode=mode;self.b=b;self.z=AX*b; self.w=np.zeros((AX*SENSOR,self.z),'float32');self.bias=np.zeros(self.z,'float32');self.thresholds=np.zeros(self.z,'float32');self.mix=np.zeros((self.z,self.z),'float32')
        x,y=fit[:2];cx,cy=cal[:2]
        if mode=='dense_PCA':self.w[:],self.bias[:]=pca(x,self.z)
        elif mode=='dense_supervised':
            rng=np.random.default_rng(seed+771);self.mix[:]=np.linalg.qr(rng.normal(size=(self.z,self.z)))[0].astype('float32')
            self.w[:],self.bias[:]=ridge(x,y@self.mix)
        elif mode=='A_typed':
            for a in range(AX):
                s=slice(a*SENSOR,(a+1)*SENSOR); t=slice(a*b,(a+1)*b);self.w[s,t],self.bias[t]=pca(x[:,s],b)
        elif mode in ('B_one','B_multi','C_hybrid'):
            k=b if mode.startswith('B') else b//2
            yy=fold(y,k,b);cyy=fold(cy,k,b)
            if mode=='C_hybrid':
                # Fit global residual axis using only FIT paired source labels; raw X
                # projects onto learned residual directions at inference (no y).
                rw,rb=ridge(y,x);res=x-(y@rw+rb);gw,gb=pca(res,AX)
            for a in range(AX):
                s=slice(a*SENSOR,(a+1)*SENSOR);t=slice(a*b,a*b+k)
                self.w[s,t],self.bias[t]=ridge(x[:,s],yy[:,a,:]);self.thresholds[t]=threshold(cx[:,s]@self.w[s,t]+self.bias[t],cyy[:,a,:])
                if mode=='C_hybrid':
                    u=slice(a*b+k,(a+1)*b-1);self.w[s,u],self.bias[u]=pca(x[:,s],b-k-1)
                    self.w[:,(a+1)*b-1]=gw[:,a];self.bias[(a+1)*b-1]=gb[a]
        else:raise ValueError(mode)
    def encode(self,x):
        q=x@self.w+self.bias
        if self.mode in ('B_one','B_multi','C_hybrid'):
            k=self.b if self.mode.startswith('B') else self.b//2
            for a in range(AX):
                t=slice(a*self.b,a*self.b+k);v=q[:,t]
                if self.mode=='B_one':
                    u=np.zeros_like(v);u[np.arange(len(v)),v.argmax(1)]=1;q[:,t]=u
                else:q[:,t]=(v>=self.thresholds[t]).astype('float32')
        return q
    def bytes(self):return sum(x.nbytes for x in (self.w,self.bias,self.thresholds,self.mix))

def pred_metrics(scores,y,b,ts):
    y=y.reshape(-1,AX,b).astype(bool);s=scores.reshape(-1,AX,b);p=np.zeros_like(y)
    for a in range(AX):
        if a in MULTI:p[:,a]=s[:,a]>=ts[a]
        else:p[np.arange(len(p)),a,s[:,a].argmax(1)]=True
    both=(p&y).sum(0);den=p.sum(0)+y.sum(0);f=np.divide(2*both,den,out=np.zeros_like(den,dtype=float),where=den!=0)
    return dict(block_exact=float((p==y).all(2).mean()),all_exact=float((p==y).all((1,2)).mean()),multi_exact=float((p[:,MULTI]==y[:,MULTI]).all(2).mean()),macro_bit_f1=float(f.mean()),role_context_exact=float((p[:,6:]==y[:,6:]).all(2).mean()),per_axis_exact=(p==y).all(2).mean(0).tolist())
def retrieval(enc,d,prefix):
    g=d[prefix+'_gallery'];q=d[prefix+'_query'];u=d[prefix+'_unknown'];G=unit(enc.encode(g[0]));Q=unit(enc.encode(q[0]));U=unit(enc.encode(u[0]));S=Q@G.T;T=U@G.T
    rank=S.argmax(1);return dict(correct=g[2][rank]==q[2],max=S.max(1),unknown=T.max(1),raw=S,ids=g[2],query_ids=q[2],gallery=enc.encode(g[0]))
def ident_metrics(enc,d):
    ca=retrieval(enc,d,'cal');te=retrieval(enc,d,'test');vals=np.sort(ca['unknown']);thr=float(vals[min(len(vals)-1,int(np.ceil(.95*len(vals)))-1)])
    # Strict acceptance makes calibration ties safely conservative; TEST never chosen.
    accepted=te['max']>thr;qq=d['test_same'];same=unit(enc.encode(qq[0]))@unit(te['gallery']).T
    # Count exact float32 collisions across distinct gallery sources; no hash approximation.
    G=te['gallery'];pairs=0
    for i in range(len(G)):
        pairs+=int(np.sum(np.all(G[i+1:]==G[i],axis=1)))
    return dict(changed_top1=float(te['correct'].mean()),same_distribution_top1=float((te['ids'][same.argmax(1)]==qq[2]).mean()),changed_correct_accepted=float((te['correct']&accepted).mean()),changed_wrong_accepted=float((~te['correct']&accepted).mean()),unknown_false_accept=float((te['unknown']>thr).mean()),cal_unknown_false_accept=float((ca['unknown']>thr).mean()),threshold=thr,exact_gallery_collision_pairs=pairs,gallery_n=len(G),ties=float((te['raw']==te['max'][:,None]).sum(1).mean()))

def evaluate(seed,b,family):
    d=make(seed,b,family);result=[]
    for mode in MODES:
        t=time.perf_counter();enc=Encoder(mode,b,d['fit'],d['cal'],seed);x=enc.encode(d['fit'][0]);w,bb=ridge(x,d['fit'][1]);c=enc.encode(d['cal'][0])@w+bb;ts=np.zeros(AX,'float32')
        for a in MULTI:ts[a]=threshold(c[:,a*b:(a+1)*b],d['cal'][1][:,a*b:(a+1)*b])
        fit_s=time.perf_counter()-t;t=time.perf_counter();metrics={k:pred_metrics(enc.encode(d[k][0])@w+bb,d[k][1],b,ts) for k in ('test_known','test_held')};identity=ident_metrics(enc,d);pred_s=time.perf_counter()-t
        result.append(dict(seed=seed,width=b,family=family,mode=mode,latent_bytes=4*AX*b,model_bytes=enc.bytes()+w.nbytes+bb.nbytes+ts.nbytes,gallery_bytes=36*4*AX*b,encoder_nnz=int(np.count_nonzero(enc.w)),fit_s=fit_s,predict_s=pred_s,metrics=metrics,identity=identity))
    assert len({r['model_bytes'] for r in result})==1
    return result

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);args=a.parse_args();rows=[];t=time.perf_counter()
    for seed in SEEDS:
        for b in WIDTHS:
            for f in FAMILIES:
                rows+=evaluate(seed,b,f);print(seed,b,f,flush=True)
    args.out.write_text(json.dumps(dict(protocol='HMCE-B1',wall_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
