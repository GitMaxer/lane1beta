import gc,hashlib
"""
Wave 2: synthetic train-only learned factor coordinates vs raw/dense-supervised
retrieval. Labels are synthetic truth, never read by index except oracle tests.
No native organism, no semantic or real language claim.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B scale_learned_v2.py
"""
import numpy as np, time, resource,json
C=(16,32,8,12,48,16);A=len(C);D=96;K=128;UNK=255
OFF=np.r_[0,np.cumsum(C)];L=int(OFF[-1])
SIZES=(10000,100000,250000);SEEDS=(71,137,293)
def tick():return time.perf_counter_ns()
def ms(t):return (tick()-t)/1e6
def stats(v):
 return {'n':len(v),'p50':float(np.median(v)) if v else None,'p95':float(np.quantile(v,.95)) if v else None}
def emit(d):print(json.dumps(d,sort_keys=True),flush=True)
def guard(start=False):
 with open('/proc/meminfo') as f:av=next(int(x.split()[1]) for x in f if x.startswith('MemAvailable:'))
 if av<(4608000 if start else 1572864) or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>=600*1024:raise RuntimeError('resource guard')
def unit(a):
 return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),np.finfo(np.float32).tiny)
def prototypes(seed):
 r=np.random.default_rng(seed+100003);known=[unit(r.normal(size=(k,D)).astype(np.float32)) for k in C]
 # Validation/test unknown banks disjoint; nuisance context from independent
 # randomly oriented directions; never fit generator prototypes to labels.
 ov=[unit(r.normal(size=(11,D)).astype(np.float32)) for k in C]
 ot=[unit(r.normal(size=(13,D)).astype(np.float32)) for k in C]
 nuisance=unit(r.normal(size=(8,D)).astype(np.float32))
 return known,ov,ot,nuisance
def bucket(c):
 return ((c[:,0].astype(np.int32)*31+c[:,1].astype(np.int32)*17+7)%10)
def codes(n,r,split):
 ranges={'train':(0,6),'cal':(6,8),'test':(8,10)}
 lo,hi=ranges[split];out=np.empty((n,A),np.uint8);pos=0
 while pos<n:
  m=max(1024,min(65536,(n-pos)*5));x=np.column_stack([r.integers(0,k,m,dtype=np.uint8) for k in C])
  b=bucket(x);x=x[(b>=lo)&(b<hi)];q=min(len(x),n-pos);out[pos:pos+q]=x[:q];pos+=q
 return out
# mode: 0 known, 1 absent, 2 truly unseen value, 3 equal mixture of two distinct known values
def observe(c,modes,r,known,unknown,nuisance,noise=.067):
 n=len(c);x=np.zeros((n,D),np.float32)
 for a in range(A):
  v=known[a][c[:,a]]
  absent=modes[:,a]==1;novel=modes[:,a]==2;ambig=modes[:,a]==3
  v[absent]=0
  if novel.any():v[novel]=unknown[a][r.integers(0,len(unknown[a]),novel.sum())]
  if ambig.any():
   other=(c[ambig,a].astype(np.int32)+1+r.integers(0,C[a]-1,ambig.sum()))%C[a]
   v[ambig]=(v[ambig]+known[a][other])*.5
  x+=v
 # Mild compositional interaction and nuisance: both train and test apply
 # same sensory law; pair combinations themselves are disjoint.
 both=(modes[:,0]==0)&(modes[:,1]==0)
 if both.any():x[both]+=.18*np.sqrt(D)*known[0][c[both,0]]*known[1][c[both,1]]
 x+=.30*nuisance[r.integers(0,len(nuisance),n)]
 x+=r.normal(0,noise,size=x.shape).astype(np.float32)
 return x
def modes_random(n,r,cal=False):
 p=(.72,.12,.08,.08) if cal else (.78,.22,0.,0.)
 return r.choice(4,size=(n,A),p=p).astype(np.uint8)
def basis(x):
 return np.concatenate((x,np.ones((len(x),1),np.float32)),axis=1)
def fit(c,x,m):
 # Ridge train-only, one-hot target for known axes; missing => zero vector.
 t=tick();X=basis(x).astype(np.float64);Y=np.zeros((len(x),L),np.float64)
 for a in range(A):
  i=np.flatnonzero(m[:,a]==0);Y[i,OFF[a]+c[i,a]]=1.
 gram=X.T@X;gram.flat[::D+2]+=3.;gram[-1,-1]-=3. # unregularized intercept
 W=np.linalg.solve(gram,X.T@Y).astype(np.float32)
 return W,ms(t)
def scores(x,W):return basis(x)@W
def head(s,a):
 h=s[:,OFF[a]:OFF[a+1]];best=np.argmax(h,axis=1)
 top=h[np.arange(len(h)),best];alt=np.partition(h,-2,axis=1)[:,-2]
 return best.astype(np.uint8),top,top-alt
def calibrate(s,c,m,min_acc=.95,max_unknown=.05):
 # Choose surveillance operating point on validation only. Fixed grid
 # quantiles, require >=20 accepted known to avoid degenerate claims.
 th=np.full((A,2),np.inf,np.float32);receipt=[]
 for a in range(A):
  pred,score,gap=head(s,a);good=m[:,a]==0;unknown=~good;correct=pred==c[:,a]
  grid1=np.unique(np.quantile(score,np.linspace(0,1,25)));grid2=np.unique(np.quantile(gap,np.linspace(0,1,25)))
  optimum=None
  for t1 in grid1:
   mask=score>=t1
   for t2 in grid2:
    keep=mask&(gap>=t2);kg=keep&good;nk=int(kg.sum());nu=int((keep&unknown).sum())
    acc=int((kg&correct).sum())/max(nk,1);far=nu/max(int(unknown.sum()),1)
    if nk>=20 and acc>=min_acc and far<=max_unknown:
     rank=(nk,-nu,acc,-float(t1),-float(t2))
     if optimum is None or rank>optimum[0]:optimum=(rank,float(t1),float(t2),acc,far)
  if optimum:
   th[a]=optimum[1:3];receipt.append({'axis':a,'accepted_known':optimum[0][0],'known':int(good.sum()),'accuracy':optimum[3],'unknown_fa':optimum[4],'threshold':th[a].tolist()})
  else:receipt.append({'axis':a,'status':'all_abstain','known':int(good.sum())})
 return th,receipt
def predict(s,th):
 out=np.full((len(s),A),UNK,np.uint8);confidence=np.empty((len(s),A),np.float16)
 for a in range(A):
  p,t,g=head(s,a);keep=(t>=th[a,0])&(g>=th[a,1]);out[keep,a]=p[keep];confidence[:,a]=g.astype(np.float16)
 return out,confidence
def class_receipt(p,c,m):
 result={}
 for a in range(A):
  rows={}
  for mode in range(4):
   z=m[:,a]==mode;kept=z&(p[:,a]!=UNK);rows[str(mode)]={'n':int(z.sum()),'accepted':int(kept.sum()),'correct':int((kept&(p[:,a]==c[:,a])).sum()) if mode==0 else None}
  result[str(a)]=rows
 return result
def postings(c):
 tables=[]
 for a in range(A):
  idx=np.argsort(c[:,a],kind='stable').astype(np.int32)
  ptr=np.r_[0,np.cumsum(np.bincount(c[:,a],minlength=256))].astype(np.int32)
  tables.append((ptr,idx))
 return tables
def truth(c,pairs):
 valid=np.ones(len(c),bool)
 for a,v in pairs:valid &= c[:,a]==v
 return np.flatnonzero(valid).astype(np.int32)
def lookup(tab,pairs,possible=False):
 if not pairs:raise ValueError('underconstrained empty query')
 pools=[]
 for a,v in pairs:
  ptr,idx=tab[a];p=idx[ptr[v]:ptr[v+1]]
  if possible:
   u=idx[ptr[UNK]:ptr[UNK+1]];p=np.union1d(p,u)
  pools.append(p)
 pools.sort(key=len);z=pools[0]
 for p in pools[1:]:
  if not len(z):break
  j=np.searchsorted(p,z);ok=j<len(p);sel=z[ok];z=sel[p[j[ok]]==sel]
 return z
def top(s,k=K):
 k=min(k,len(s));idx=np.argpartition(s,len(s)-k)[-k:];bd=s[idx].min()
 gt=np.flatnonzero(s>bd);eq=np.flatnonzero(s==bd)[:k-len(gt)];idx=np.r_[gt,eq]
 return idx[np.lexsort((idx,-s[idx]))].astype(np.int32)
def evalset(ids,oracle):
 matched=np.intersect1d(ids,oracle,assume_unique=True)
 return len(matched),len(ids)
def tablebytes(tab):return sum(a.nbytes+b.nbytes for a,b in tab)

# B8 continuous learned geometry and actual packed immutable scale versions.
N=100000;OLDN=80000;ED=64;ID_D=24;QK=128;BLOCK=4096
def id_latent(n,r):return unit(r.normal(size=(n,ID_D)).astype(np.float32))
def mixer(seed):
 r=np.random.default_rng(seed+470001);q,_=np.linalg.qr(r.normal(size=(D,ID_D)));mix=q.T.astype(np.float32)
 gain=np.exp(r.normal(0,.35,D)).astype(np.float32);perm=r.permutation(D);off=r.normal(0,.10,D).astype(np.float32)
 return mix,(gain,perm,off)
def sensor(c,z,m,r,known,unknown,nuisance,mix,drift=None,identity=True,noise=.055):
 x=observe(c,m,r,known,unknown,nuisance,noise=noise)
 if identity:x+=np.float32(1.8)*(z@mix)
 if drift is not None:
  g,p,o=drift;x=np.float32(.78)*x*g+np.float32(.22)*x[:,p]+o
 return x
def fit_embed(x1,x2):
 # Learn continuous sensor coordinates ONLY from observed paired training
 # views. Within-identity residual covariance, ridge whitening, PCA between
 # observed means. No latent vectors or class labels supplied.
 a=x1.astype(np.float64);b=x2.astype(np.float64);means=(a+b)*.5;diff=a-b
 cw=diff.T@diff/(2*len(diff));ridge=.05*np.trace(cw)/D+1e-4;cw.flat[::D+1]+=ridge
 ev,V=np.linalg.eigh(cw);whiten=(V/np.sqrt(np.maximum(ev,1e-8)))@V.T
 center=means.mean(0);z=(means-center)@whiten;cb=z.T@z/len(z);e,U=np.linalg.eigh(cb);basis=U[:,np.argsort(-e)[:ED]]
 return center.astype(np.float32),(whiten@basis).astype(np.float32)
def embed(x,center,W):return unit((x-center)@W)
def gallery_proto(c,z,r,known,unknown,nuisance,mix,drift,center,W):
 m=np.zeros_like(c);x1=sensor(c,z,m,r,known,unknown,nuisance,mix,drift);x2=sensor(c,z,m,r,known,unknown,nuisance,mix,drift)
 obs=(x1+x2)*np.float32(.5);return embed(obs,center,W),obs
def stable_top(s,k=QK):
 k=min(k,len(s));ix=np.argpartition(s,len(s)-k)[-k:];bd=s[ix].min();gt=np.flatnonzero(s>bd);eq=np.flatnonzero(s==bd)[:k-len(gt)];ix=np.r_[gt,eq]
 return ix[np.lexsort((ix,-s[ix]))].astype(np.int32)
def raw_scores(E,Q):
 out=np.empty((len(Q),len(E)),np.float64);q=Q.astype(np.float64)
 for b in range(0,len(E),BLOCK):out[:,b:b+BLOCK]=q@E[b:b+BLOCK].astype(np.float64).T
 return out
def scales(cal,bits,mode):
 if mode=='global':group=ED
 elif mode=='sector':group=8
 elif mode in ('coord','coord_range'):group=1
 else:raise ValueError(mode)
 lo=[];hi=[]
 for j in range(0,ED,group):
  v=cal[:,j:j+group];lo.append(float(v.min() if mode=='coord_range' else np.quantile(v,.005)));hi.append(float(v.max() if mode=='coord_range' else np.quantile(v,.995)))
 lo=np.array(lo,np.float32);hi=np.array(hi,np.float32);scale=np.maximum((hi-lo)/np.float32((1<<bits)-1),np.finfo(np.float32).tiny)
 return dict(lo=lo,scale=scale,group=group,bits=bits)
def expanded(meta):return np.repeat(meta['lo'],meta['group']),np.repeat(meta['scale'],meta['group'])
def pack(c,bits):
 per=8//bits;v=c.reshape(len(c),-1,per).astype(np.uint8);shift=np.arange(per,dtype=np.uint8)*bits
 return np.bitwise_or.reduce(v<<shift[None,None,:],axis=2)
def unpack(p,bits):
 per=8//bits;shift=np.arange(per,dtype=np.uint8)*bits
 return ((p[:,:,None]>>shift[None,None,:])&((1<<bits)-1)).reshape(len(p),ED)
def encode_pack(E,meta):
 t=tick();lo,scale=expanded(meta);bits=meta['bits'];p=np.empty((len(E),ED*bits//8),np.uint8);err=np.empty(len(E),np.float32);clip=0
 for b in range(0,len(E),BLOCK):
  x=E[b:b+BLOCK];u=(x-lo)/scale;clip+=int(((u<0)|(u>((1<<bits)-1))).sum());c=np.clip(np.rint(u),0,(1<<bits)-1).astype(np.uint8);q=pack(c,bits)
  assert np.array_equal(unpack(q,bits),c);rec=lo+unpack(q,bits).astype(np.float32)*scale
  e=np.linalg.norm(x.astype(np.float64)-rec.astype(np.float64),axis=1)
  p[b:b+len(x)]=q;err[b:b+len(x)]=np.nextafter(e.astype(np.float32),np.float32(np.inf))
 return p,err,dict(encode_ms=ms(t),clip=clip,coord_count=len(E)*ED,error=stats(err.tolist()),bytes=p.nbytes+err.nbytes,scale_bytes=meta['lo'].nbytes+meta['scale'].nbytes)
def decode(p,meta):
 lo,scale=expanded(meta);return lo+unpack(p,meta['bits']).astype(np.float32)*scale
def sparse_encode(E,k=16):
 t=tick();idx=np.empty((len(E),k),np.uint8);v=np.empty((len(E),k),np.float16);err=np.empty(len(E),np.float32)
 for b in range(0,len(E),BLOCK):
  x=E[b:b+BLOCK];i=np.argpartition(np.abs(x),-k,axis=1)[:,-k:];i.sort(1);w=np.take_along_axis(x,i,axis=1).astype(np.float16);rec=np.zeros_like(x);np.put_along_axis(rec,i,w.astype(np.float32),axis=1)
  idx[b:b+len(x)]=i;v[b:b+len(x)]=w;err[b:b+len(x)]=np.nextafter(np.linalg.norm(x.astype(np.float64)-rec.astype(np.float64),axis=1).astype(np.float32),np.float32(np.inf))
 return idx,v,err,dict(encode_ms=ms(t),bytes=idx.nbytes+v.nbytes+err.nbytes,error=stats(err.tolist()))
def sparse_decode(i,v):
 z=np.zeros((len(i),ED),np.float32);np.put_along_axis(z,i,v.astype(np.float32),axis=1);return z
def uniqueness(p):
 _,counts=np.unique(p,axis=0,return_counts=True)
 return dict(unique=int(len(counts)),duplicate_rows=int(counts[counts>1].sum()),max_group=int(counts.max()))
def identity_cal(E,Q,labels):
 score=raw_scores(E,Q);top=[stable_top(s,2)for s in score];win=np.array([i[0]for i in top]);best=score[np.arange(len(Q)),win];gap=best-np.array([score[i,j[1]]for i,j in enumerate(top)])
 known=labels>=0;opt=None
 for t in np.unique(np.quantile(best,np.linspace(0,1,25))):
  for g in np.unique(np.quantile(gap,np.linspace(0,1,25))):
   ok=(best>=t)&(gap>=g);correct=int((ok&known&(win==labels)).sum());wrong=int((ok&known&(win!=labels)).sum());fa=int((ok&~known).sum())
   if correct==0 or correct/max(1,correct+wrong)<.95 or fa/max(1,int((~known).sum()))>.01:continue
   rank=(correct,-wrong,-fa,float(t),float(g))
   if opt is None or rank>opt:opt=rank
 if opt is None:return float(np.nextafter(best.max(),np.inf)),1.,dict(status='all_abstain')
 return opt[3],opt[4],dict(status='calibrated',known=int(known.sum()),unknown=int((~known).sum()),correct=opt[0],wrong=-opt[1],unknown_false=-opt[2],score_cut=opt[3],margin_cut=opt[4])
def score_arm(arm,Q):
 out=np.empty((len(Q),N),np.float32);t=tick()
 for base,p,meta in arm['segments']:
  for b in range(0,len(p),BLOCK):
   if arm['kind']=='packed':rec=decode(p[b:b+BLOCK],meta)
   else:rec=sparse_decode(p[b:b+BLOCK],meta[b:b+BLOCK])
   out[:,base+b:base+b+len(rec)]=Q@rec.T
 return out,ms(t)
def empty_metrics():
 return dict(n=0,known=0,correct=0,hit128=0,raw_winner_agree=0,raw_top128_overlap_sum=0.,approx_accept=0,approx_wrong_accept=0,certified=0,certified_gate=0,certified_wrong_accept=0,unknown=0,unknown_accept=0,unknown_certified_accept=0,alias_group=0,semantic_n=0,semantic_cap_sum=0.,semantic_recall_sum=0.,candidate_size=[],max_delta=0.)
def summarize(m):
 m['candidate_size']=stats(m['candidate_size']);m['mean_top128_overlap']=m.pop('raw_top128_overlap_sum')/max(m['n'],1)
 if m['semantic_n']:m['semantic_cap_recall']=m.pop('semantic_cap_sum')/m['semantic_n'];m['semantic_recall']=m.pop('semantic_recall_sum')/m['semantic_n']
 else:m.pop('semantic_cap_sum');m.pop('semantic_recall_sum')
 return m

# B9 transport on independently observed paired anchor acquisitions.
def atlas(seed):
 r=np.random.default_rng(seed+700001);u,_=np.linalg.qr(r.normal(size=(ED,ED)));return u.astype(np.float32)
def ctx_observe(c,z,m,r,known,unknown,nuisance,mix,drift,center,W,R,ctx,identity=True):
 x=sensor(c,z,m,r,known,unknown,nuisance,mix,drift if ctx=='sensor' else None,identity)
 e=embed(x,center,W)
 return unit(e@R) if ctx=='atlas' else e
def ctx_gallery(c,z,r,known,unknown,nuisance,mix,drift,center,W,R,ctx):
 g,x=gallery_proto(c,z,r,known,unknown,nuisance,mix,drift if ctx=='sensor' else None,center,W)
 return unit(g@R) if ctx=='atlas' else g
def fit_transport(X,Y):
 # X and Y independent observations of paired TRAIN anchor IDs. Rotation
 # and regularized affine; rank8 residual relative to rotation, fixed law.
 t=tick(); x=X.astype(np.float64);y=Y.astype(np.float64);u,_,v=np.linalg.svd(x.T@y,full_matrices=False);r=u@v
 xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym;lam=.10
 g=xc.T@xc+lam*np.eye(ED);A=np.linalg.solve(g,xc.T@yc+lam*r);b=ym-xm@A
 uu,ss,vv=np.linalg.svd(A-r,full_matrices=False);U=uu[:,:8]*ss[:8];V=vv[:8];bb=ym-xm@(r+U@V)
 return {'procrustes':(r.astype(np.float32),), 'affine':(A.astype(np.float32),b.astype(np.float32)), 'rank8':(r.astype(np.float32),U.astype(np.float32),V.astype(np.float32),bb.astype(np.float32))},ms(t)
def apply_transport(x,pars,kind):
 if kind=='procrustes':return unit(x@pars[0])
 if kind=='affine':return unit(x@pars[0]+pars[1])
 if kind=='rank8':return unit(x@pars[0]+(x@pars[1])@pars[2]+pars[3])
 raise ValueError(kind)
def fit_gate(best,gap,winner,labels):
 known=labels>=0
 opt=None
 for t in np.unique(np.r_[np.quantile(best,np.linspace(0,1,25)),np.nextafter(best.max(),np.inf)]):
  for g in np.unique(np.r_[0.,np.quantile(gap,np.linspace(0,1,25))]):
   ok=(best>=t)&(gap>=g);correct=int((ok&known&(winner==labels)).sum());wrong=int((ok&known&(winner!=labels)).sum());fa=int((ok&~known).sum())
   if correct==0 or correct/max(1,correct+wrong)<.99 or fa/max(1,int((~known).sum()))>.01:continue
   rank=(correct,-wrong,-fa,float(t),float(g))
   if opt is None or rank>opt:opt=rank
 if opt is None:return (float(np.nextafter(best.max(),np.inf)),1.),dict(status='all_abstain',known=int(known.sum()),unknown=int((~known).sum()))
 return (opt[3],opt[4]),dict(status='calibrated',known=int(known.sum()),unknown=int((~known).sum()),correct=opt[0],wrong=-opt[1],unknown_false=-opt[2],score_cut=opt[3],margin_cut=opt[4])

# B10 certified hierarchical chart index; original embedding/transport code exact B9.
# Two-level learned chart (train-only medians) + actual per-chart geometric envelopes.
# Compressed fine interval + optional exact raw fallback; raw unavailable => abstain on uncertain rank/gate.
B10_BLOCK=16384
def chart_ids(E,cut):
 return ((E[:,:10]>=cut).astype(np.uint16)@((1<<np.arange(10,dtype=np.uint16)))).astype(np.int32)
def up(x):return np.nextafter(np.asarray(x,np.float32),np.float32(np.inf))
def down(x):return np.nextafter(np.asarray(x,np.float32),np.float32(-np.inf))
def envelope(E,ids,groups):
 # All observed raw members contribute; no sampled envelope.
 ctr=np.zeros((groups,ED),np.float32);pmin=np.full(groups,np.inf,np.float32);pmax=np.full(groups,-np.inf,np.float32);perp=np.zeros(groups,np.float32);r=np.zeros(groups,np.float32);count=np.bincount(ids,minlength=groups)
 for j in np.flatnonzero(count):
  ix=np.flatnonzero(ids==j);x=E[ix].astype(np.float64);c=x.mean(0);c/=max(np.linalg.norm(c),1e-30);ctr[j]=c.astype(np.float32)
  # Use represented unit direction in FP64 for bound: exact normalize at query same.
  c=ctr[j].astype(np.float64);c/=np.linalg.norm(c)
  v=x@c;pmin[j]=down(v.min());pmax[j]=up(v.max());perp[j]=up(np.sqrt(np.maximum(0,(x*x).sum(1)-v*v)).max());r[j]=up(np.linalg.norm(x,axis=1).max())
 return ctr,pmin,pmax,perp,r,count.astype(np.int32)
def bounds(env,q):
 ctr,lo,hi,p,r,count=env;c=ctr.astype(np.float64);nz=count>0;c[nz]/=np.linalg.norm(c[nz],axis=1,keepdims=True)
 dot=c@q;norm=np.linalg.norm(q);qp=np.sqrt(np.maximum(0,norm*norm-dot*dot));b=np.full(len(dot),-np.inf);b[nz]=np.minimum(np.where(dot[nz]>=0,dot[nz]*hi[nz],dot[nz]*lo[nz])+qp[nz]*p[nz],norm*r[nz])+1e-10
 return b

def build_segment(E,base,cal,cut):
 t=tick();ids=chart_ids(E,cut);leaf=envelope(E,ids,1024);root=envelope(E,ids&31,32)
 order=np.argsort(ids,kind='stable').astype(np.int32);ptr=np.r_[0,np.cumsum(leaf[-1])].astype(np.int32);prefix=np.empty((len(E),32),np.float32);p=np.empty((len(E),32),np.uint8);err=np.empty(len(E),np.float32);norm=np.empty(len(E),np.float32);meta=scales(cal,8,'coord_range');lo,step=expanded(meta);lo=lo[32:];step=step[32:]
 for b in range(0,len(E),B10_BLOCK):
  ix=order[b:b+B10_BLOCK];x=E[ix];prefix[b:b+len(ix)]=x[:,:32];y=x[:,32:];c=np.clip(np.rint((y-lo)/step),0,255).astype(np.uint8);p[b:b+len(ix)]=c;rec=lo+c.astype(np.float32)*step
  err[b:b+len(ix)]=up(np.linalg.norm(y.astype(np.float64)-rec.astype(np.float64),axis=1));norm[b:b+len(ix)]=up(np.linalg.norm(y.astype(np.float64),axis=1))
 order+=base
 mem=prefix.nbytes+p.nbytes+err.nbytes+norm.nbytes+order.nbytes+ptr.nbytes+sum(x.nbytes for env in (root,leaf) for x in env)+meta['lo'].nbytes+meta['scale'].nbytes
 return dict(prefix=prefix,p=p,err=err,norm=norm,id=order,ptr=ptr,root=root,leaf=leaf,meta=meta,cut=cut,mem=mem,build_ms=ms(t),old_sha=hashlib.sha256(memoryview(p).cast('B')).hexdigest(),prefix_sha=hashlib.sha256(memoryview(prefix).cast('B')).hexdigest())
def decode_score(seg,ix,q,pre,prerad):
 lo,step=expanded(seg['meta']);p=seg['p'];err=seg['err'][ix]
 rec=lo[32:]+p[ix].astype(np.float32)*step[32:];pq=q[32:].astype(np.float32)
 score=pre[ix].astype(np.float64)+(rec@pq).astype(np.float64)
 gamma=(2*64+2)*(2**-24)/(1-(2*64+2)*(2**-24));qn=np.linalg.norm(pq.astype(np.float64));rad=prerad+qn*(err.astype(np.float64)+gamma*(1.00001+err.astype(np.float64)))+1e-10
 return score,rad
def select_top(ids,s,k):
 k=min(k,len(ids));part=np.argpartition(s,len(s)-k)[-k:];bd=s[part].min();gt=np.flatnonzero(s>bd);eq=np.flatnonzero(s==bd);eq=eq[np.argsort(ids[eq])[:k-len(gt)]];i=np.r_[gt,eq];i=i[np.lexsort((ids[i],-s[i]))];return i
def full_raw(E,q,k=2):
 ss=np.empty(len(E),np.float64)
 for b in range(0,len(E),B10_BLOCK):ss[b:b+B10_BLOCK]=E[b:b+B10_BLOCK].astype(np.float64)@q
 ix=select_top(np.arange(len(E),dtype=np.int32),ss,k);return ix,ss[ix],ss
def raw32_screen(E,q,k=2):
 t=tick();q=q.astype(np.float64);v=(E@q.astype(np.float32)).astype(np.float64);gamma=(2*64+2)*(2**-24)/(1-(2*64+2)*(2**-24));rad=gamma*1.00001*np.linalg.norm(q)+1e-10;cut=float(np.partition(v,-k)[-k])-rad;cand=np.flatnonzero(v+rad>=cut);r=E[cand].astype(np.float64)@q;sel=select_top(cand,r,k);return cand[sel],r[sel],ms(t),len(cand)
def ranges(ptr,leaf):
 return np.concatenate([np.arange(ptr[int(j)],ptr[int(j)+1],dtype=np.int32)for j in leaf]) if len(leaf) else np.empty(0,np.int32)
def query_index(segs,q,E=None,k=2,mode='prefix',gate=None):
 t=tick();q=q.astype(np.float64);qnorm=np.linalg.norm(q);gamma=(2*64+2)*(2**-24)/(1-(2*64+2)*(2**-24));prerad=gamma*1.00001*np.linalg.norm(q[:32])+1e-10;nq=np.linalg.norm(q[32:]);pres=[seg['prefix']@q[:32].astype(np.float32) for seg in segs]
 # Seed: deterministic highest center projection leaf, not identity nor raw oracle.
 seedlo=[];seedids=[];bs=[]
 for seg,pre in zip(segs,pres):
  rb=bounds(seg['root'],q);lb=np.minimum(bounds(seg['leaf'],q),rb[np.arange(1024)&31]);bs.append((rb,lb));active=np.flatnonzero(np.isfinite(lb));qid=int(chart_ids(q.astype(np.float32)[None,:],seg['cut'])[0]);neighbors=np.array([qid]+[qid^(1<<j) for j in range(10)]);nearest=active[np.argsort(-(seg['leaf'][0][active].astype(np.float64)@q),kind='stable')[:8]];leaves=np.unique(np.r_[neighbors[np.isfinite(lb[neighbors])],nearest,active[np.argsort(-lb[active],kind='stable')[:4]]])
  i=ranges(seg['ptr'],leaves);x,r=decode_score(seg,i,q,pre,prerad);seedlo.append(x-r);seedids.append(seg['id'][i])
 cut=float(np.partition(np.concatenate(seedlo),-k)[-k])
 ids=[];loall=[];hiall=[];scall=[];counts=[];excluded_upper=-np.inf
 for seg,(rb,lb),pre in zip(segs,bs,pres):
  valid=np.flatnonzero(lb>=cut) if mode!='flat' else np.flatnonzero(np.isfinite(lb))
  no=np.flatnonzero((lb<cut)&np.isfinite(lb)) if mode!='flat' else np.empty(0,int)
  if len(no):excluded_upper=max(excluded_upper,float(lb[no].max()))
  nroot=int(np.sum(rb>=cut));i=np.arange(len(seg['p']),dtype=np.int32) if mode=='flat' else np.flatnonzero(np.repeat(lb>=cut,seg['leaf'][-1])).astype(np.int32);after_chart=len(i)
  if mode=='prefix':
   kept=[]
   for b in range(0,len(i),B10_BLOCK):
    j=i[b:b+B10_BLOCK];upper=pre[j].astype(np.float64)+prerad+nq*seg['norm'][j].astype(np.float64)+1e-10;ok=upper>=cut
    if (~ok).any():excluded_upper=max(excluded_upper,float(upper[~ok].max()))
    kept.append(j[ok])
   i=np.concatenate(kept) if kept else np.empty(0,np.int32)
  counts.append([nroot,len(valid),after_chart,len(i)])
  for b in range(0,len(i),B10_BLOCK):
   j=i[b:b+B10_BLOCK];s,r=decode_score(seg,j,q,pre,prerad);ids.append(seg['id'][j]);loall.append(s-r);hiall.append(s+r);scall.append(s)
 ids=np.concatenate(ids);lo=np.concatenate(loall);hi=np.concatenate(hiall);s=np.concatenate(scall);assert len(ids)>=k
 cut2=float(np.partition(lo,-k)[-k]);ok=hi>=cut2
 if (~ok).any():excluded_upper=max(excluded_upper,float(hi[~ok].max()))
 cand=ids[ok];il=lo[ok];ih=hi[ok];isc=s[ok];ord=select_top(cand,isc,k);ordered=cand[ord];cert=True;other_hi=max(excluded_upper,float(ih[np.arange(len(cand))!=ord[0]].max()) if len(cand)>1 else -np.inf);top1_cert=bool(il[ord[0]]>other_hi)
 # strict all k ordered rank certificates, tie unresolved by interval.
 for j in range(k):
  remaining=np.ones(len(cand),bool);remaining[ord[:j+1]]=False;outside=max(excluded_upper,float(ih[remaining].max()) if remaining.any() else -np.inf)
  cert &= bool(il[ord[j]]>outside)
 # Raw fallback when exact ordered scores or certification unknown. Always evaluating raw candidate set
 # is explicit here because admission is exact score/margin, and we verify exact rank against full oracle.
 if E is not None:
  val=np.empty(len(cand),np.float64)
  for b in range(0,len(cand),B10_BLOCK):val[b:b+B10_BLOCK]=E[cand[b:b+B10_BLOCK]].astype(np.float64)@q
  v=select_top(cand,val,k);w=cand[v];scores=val[v];assert float(scores[-1])+1e-9>=excluded_upper
 else:w=ordered if cert else None;scores=None
 accept=None;safe=False
 if gate is not None:
  sc,gap=gate
  if top1_cert:
   safe=bool(il[ord[0]]>=sc and il[ord[0]]-other_hi>=gap)
  if scores is not None:accept=bool(scores[0]>=sc and scores[0]-scores[1]>=gap)
 return dict(w=w,scores=scores,cand=cand,cert=bool(cert),top1_cert=top1_cert,safe=safe,accept=accept,ms=ms(t),counts=np.sum(counts,axis=0).tolist(),fine=len(ids),fallback=len(cand),rank_no_raw=ordered if cert else None,win_no_raw=int(ordered[0]) if top1_cert else None)
def queries(seed,n,old,CAT,Z,known,ov,ot,nuisance,mix,drift,center,W,R,cal=False):
 r=np.random.default_rng(seed+(88813 if cal else 99109));sets=[];qs=[];labs=[];ctxs=[]
 def put(tag,c,z,ids,where,unknown,novel=False):
  m=np.zeros_like(c)
  if novel:m[:,0]=2
  q=ctx_observe(c,z,m,r,known,unknown,nuisance,mix,drift,center,W,R,where)
  qs.extend(q);sets.extend([tag]*len(c));labs.extend(ids.tolist());ctxs.extend([where!='old']*len(c))
 for where in ('old','sensor'):
  # exact, disjoint IDs; both old/new, aliases separately.
  take=24 if cal else 16
  if cal:is0=np.arange(128,128+take);is1=old+np.arange(128,128+take);alias=np.arange(0,8)
  else:is0=r.integers(2048,old,take);is1=r.integers(old+2048,n,take);alias=np.arange(32,40)
  for tag,ix in [('old_known',is0),('new_known',is1),('near_alias',alias)]:put(tag,CAT[ix],Z[ix],ix,where,ov if cal else ot)
  for tag,novel in [('unknown',False),('unknown_oov',True)]:
   k=24 if cal else 16;c=codes(k,r,'cal'if cal else'test');z=id_latent(k,r);put(tag,c,z,np.full(k,-1),where,ov if cal else ot,novel)
 return np.stack(qs),np.array(labs),np.array(sets),np.array(ctxs)
def one10(seed,n):
 guard(True);old=n*4//5;r=np.random.default_rng(seed+11);known,ov,ot,nuisance=prototypes(seed);mix,drift=mixer(seed);R=atlas(seed)
 tr=codes(10000,r,'train');zt=id_latent(len(tr),r);m=np.zeros_like(tr)
 a=sensor(tr,zt,m,r,known,ov,nuisance,mix);b=sensor(tr,zt,m,r,known,ov,nuisance,mix);center,W=fit_embed(a,b);del a,b
 cal=codes(4096,r,'cal');zc=id_latent(len(cal),r);c0=ctx_gallery(cal,zc,r,known,ov,nuisance,mix,drift,center,W,R,'old')
 c1=ctx_gallery(cal,zc,r,known,ov,nuisance,mix,drift,center,W,R,'sensor')
 # separate independent paired train anchors, not scale calibration or test.
 anc=codes(2048,r,'train');za=id_latent(len(anc),r);xa=ctx_gallery(anc,za,r,known,ov,nuisance,mix,drift,center,W,R,'sensor');ya=ctx_gallery(anc,za,r,known,ov,nuisance,mix,drift,center,W,R,'old');pars,tm=fit_transport(xa,ya)
 train_chart=ctx_gallery(tr[:4096],zt[:4096],r,known,ov,nuisance,mix,drift,center,W,R,'old');cut=np.median(train_chart[:,:10],axis=0).astype(np.float32)
 CAT=codes(n,r,'test');Z=id_latent(n,r)
 # deliberate near aliases from independent acquisitions, exact label collision not hidden at query.
 CAT[1:64:2]=CAT[:64:2];Z[1:64:2]=unit(Z[:64:2]+r.normal(0,.0001,size=Z[:64:2].shape).astype(np.float32))
 E=np.empty((n,ED),np.float32);t=tick()
 # no overlap or hidden raw source: segment generated separately and streamed.
 for st,en,where in [(0,old,'old'),(old,n,'sensor')]:
  for bb in range(st,en,B10_BLOCK):
   ee=min(en,bb+B10_BLOCK);g=ctx_gallery(CAT[bb:ee],Z[bb:ee],r,known,ot,nuisance,mix,drift,center,W,R,where);E[bb:ee]=apply_transport(g,pars['affine'],'affine') if where=='sensor' else g;guard()
 build_gallery_ms=ms(t)
 Qcal,Ycal,Fcal,Scal=queries(seed,n,old,CAT,Z,known,ov,ot,nuisance,mix,drift,center,W,R,True);Qcal[Scal]=apply_transport(Qcal[Scal],pars['affine'],'affine');Qt,Yt,Ft,St=queries(seed,n,old,CAT,Z,known,ov,ot,nuisance,mix,drift,center,W,R,False);Qt[St]=apply_transport(Qt[St],pars['affine'],'affine');del CAT,Z;gc.collect();guard()
 seg0=build_segment(E[:old],0,c0,cut);oldhash=seg0['old_sha'];oldpre=seg0['prefix_sha'];guard()
 seg1=build_segment(E[old:],old,apply_transport(c1,pars['affine'],'affine'),cut);guard();assert hashlib.sha256(memoryview(seg0['p']).cast('B')).hexdigest()==oldhash;assert hashlib.sha256(memoryview(seg0['prefix']).cast('B')).hexdigest()==oldpre
 segs=[seg0,seg1];emit(dict(stage='build',seed=seed,n=n,gallery_ms=build_gallery_ms,anchor_fit_ms=tm,packed_index_B=sum(x['mem']for x in segs)+cut.nbytes+sum(a.nbytes for a in pars['affine'])+center.nbytes+W.nbytes,raw_store_B=E.nbytes,shared_id_B=4*n,segments=[dict(build_ms=x['build_ms'],memory_B=x['mem'],leaf_nonempty=int((x['leaf'][-1]>0).sum()),leaf_max=int(x['leaf'][-1].max())) for x in segs],old_immutable=True,old_sha=oldhash,old_prefix_sha=oldpre,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 # disjoint context calibration, strict gates trained on exact raw search, no tuning heldout.
 Q,Y,F,S=Qcal,Ycal,Fcal,Scal
 wins=[];best=[];gap=[]
 for q in Q:
  w,v,_=full_raw(E,q.astype(np.float64));wins.append(w[0]);best.append(v[0]);gap.append(v[0]-v[1])
 wins=np.array(wins);best=np.array(best);gap=np.array(gap);gates={}
 for ctx in (False,True):
  z=S==ctx;g,rec=fit_gate(best[z],gap[z],wins[z],Y[z]);gates[int(ctx)]=g;emit(dict(stage='cal',seed=seed,n=n,context=int(ctx),receipt=rec))
 Q,Y,F,S=Qt,Yt,Ft,St
 records=[]
 for j,q in enumerate(Q):
  t=tick();w,v,oracle=full_raw(E,q.astype(np.float64));rt=ms(t);ws,vs,st,sn=raw32_screen(E,q);assert np.array_equal(ws,w) and np.allclose(vs,v,rtol=0,atol=1e-12);gate=gates[int(S[j])]
  for mode in ('flat','prefix'):
   res=query_index(segs,q,E,k=2,mode=mode,gate=gate)
   assert np.array_equal(res['w'],w) and np.allclose(res['scores'],v,rtol=0,atol=1e-12)
   assert np.all(np.isin(w,res['cand']))
   if res['top1_cert']:assert int(w[0])==res['win_no_raw']
   if res['cert']:assert np.array_equal(res['rank_no_raw'],w)
   if res['safe']:assert res['accept']
   records.append(dict(j=j,family=str(F[j]),context=int(S[j]),mode=mode,raw_ms=rt,raw32_ms=st,raw32_candidates=sn,ms=res['ms'],root=res['counts'][0],leaf=res['counts'][1],chart=res['counts'][2],fine=res['fine'],fallback=res['fallback'],cert=res['cert'],top1_cert=res['top1_cert'],safe=res['safe'],accept=res['accept'],correct=bool(w[0]==Y[j]),known=bool(Y[j]>=0),margin=float(v[0]-v[1])))
  del oracle
  if j%16==0:guard()
 def ag(rows):
  return dict(n=len(rows),raw_ms=stats([x['raw_ms']for x in rows]),raw32_ms=stats([x['raw32_ms']for x in rows]),raw32_candidates=stats([x['raw32_candidates']for x in rows]),ms=stats([x['ms']for x in rows]),chart=stats([x['chart']for x in rows]),fine=stats([x['fine']for x in rows]),raw_fallback=stats([x['fallback']for x in rows]),cert=sum(x['cert']for x in rows),top1_cert=sum(x['top1_cert']for x in rows),safe=sum(x['safe']for x in rows),accepted=sum(x['accept']for x in rows),correct=sum(x['correct']for x in rows),wrong_accept=sum(x['accept']and not x['correct']for x in rows),known=sum(x['known']for x in rows),exact_top2=len(rows),margin=stats([x['margin']for x in rows]))
 for mode in ('flat','prefix'):
  rows=[x for x in records if x['mode']==mode];emit(dict(stage='result',seed=seed,n=n,mode=mode,all=ag(rows),groups={f'{a}:{b}':ag([x for x in rows if x['family']==a and x['context']==b])for a in sorted(set(F))for b in (0,1)},peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 for j in range(0,len(records),36):emit(dict(stage='raw_query',seed=seed,n=n,rows=records[j:j+36]))
 assert hashlib.sha256(memoryview(seg0['p']).cast('B')).hexdigest()==oldhash;assert hashlib.sha256(memoryview(seg0['prefix']).cast('B')).hexdigest()==oldpre
def main():
 import sys
 emit(dict(scope='B10b mixed precision exact FP32 learned prefix, compressed8 suffix, chart/prefix certificate + exact fallback, independent paired synthetic context, no native',sizes=[100000,1000000],seeds=[1409,1511]))
 if len(sys.argv)>1:one10(int(sys.argv[2]) if len(sys.argv)>2 else 1409,int(sys.argv[1]))
 else:
  one10(1409,100000);gc.collect();one10(1511,1000000)
 emit(dict(terminal='PASS',peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main()
