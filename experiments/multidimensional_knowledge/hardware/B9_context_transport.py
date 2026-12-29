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
def top2_batch(E,Q):
 best=[];gap=[];winner=[]
 for b in range(0,len(Q),16):
  sc=raw_scores(E,Q[b:b+16])
  for row in sc:
   ii=stable_top(row,2);best.append(row[ii[0]]);gap.append(row[ii[0]]-row[ii[1]]);winner.append(ii[0])
 return np.asarray(best),np.asarray(gap),np.asarray(winner)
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
def matrix_queries(seed,ctx,catalog,z,known,ov,ot,nuisance,mix,drift,center,W,R,cal=False):
 r=np.random.default_rng(seed+(810003 if cal else 910009)+(0 if ctx=='atlas'else 719))
 Q=[];source=[];labels=[];families=[];semantic=[]
 def known_group(name,ids,where):
  c=catalog[ids];x=ctx_observe(c,z[ids],np.zeros_like(c),r,known,ov if cal else ot,nuisance,mix,drift,center,W,R,where)
  Q.extend(x);source.extend([where!='old']*len(ids));labels.extend(ids.tolist());families.extend([name]*len(ids));semantic.extend([None]*len(ids))
 def unknown_group(name,n,where,novel):
  c=codes(n,r,'cal'if cal else'test');zz=id_latent(n,r);m=np.zeros_like(c)
  if novel:m[:,0]=2
  x=ctx_observe(c,zz,m,r,known,ov if cal else ot,nuisance,mix,drift,center,W,R,where)
  Q.extend(x);source.extend([where!='old']*n);labels.extend([-1]*n);families.extend([name]*n);semantic.extend([None]*n)
 if cal:
  for where in ('old',ctx):
   known_group('old_cal',np.arange(512,560,dtype=np.int32),where);known_group('new_cal',OLDN+np.arange(512,560,dtype=np.int32),where)
   known_group('alias_cal',np.r_[np.arange(0,16),OLDN+np.arange(0,16)].astype(np.int32),where)
   unknown_group('unknown_cal',64,where,False);unknown_group('oov_cal',64,where,True)
 else:
  oldtest=r.integers(2048,OLDN,64);newtest=r.integers(OLDN+2048,N,64)
  known_group('old_original',oldtest,'old');known_group('old_shift',oldtest,ctx)
  known_group('new_shift',newtest,ctx);known_group('new_original',newtest,'old')
  known_group('alias_old_original',np.arange(64,128,dtype=np.int32),'old')
  known_group('alias_old_shift',np.arange(64,128,dtype=np.int32),ctx)
  known_group('alias_new_shift',OLDN+np.arange(64,128,dtype=np.int32),ctx)
  unknown_group('unknown_original',48,'old',False);unknown_group('unknown_shift',48,ctx,False);unknown_group('oov_shift',48,ctx,True)
  for i in range(64):
   target=int(r.integers(OLDN+2048,N));c=catalog[target:target+1];axes=sorted(r.choice(A,size=1+i%3,replace=False).tolist());m=np.ones_like(c);m[:,axes]=0;where=ctx if i%2 else'old'
   e=ctx_observe(c,z[target:target+1],m,r,known,ot,nuisance,mix,drift,center,W,R,where,identity=False)[0]
   Q.append(e);source.append(where!='old');labels.append(-2);families.append('semantic_shift'if i%2 else'semantic_original');semantic.append(truth(catalog,[(a,int(c[0,a]))for a in axes]))
 return np.stack(Q).astype(np.float32),np.array(source,bool),np.array(labels,np.int32),np.array(families),semantic
def policy_queries(Q,source,kind,pars,reverse):
 out=Q.copy();t=tick()
 if kind in ('procrustes','affine','rank8'):
  out[source]=apply_transport(Q[source],pars[kind],kind)
 elif kind=='reencode':out[~source]=apply_transport(Q[~source],reverse['affine'],'affine')
 return out,ms(t)
def metrics_empty():return dict(n=0,known=0,raw_correct=0,quant_correct=0,raw_fixed_accept=0,raw_fixed_correct_accept=0,raw_fixed_wrong_accept=0,raw_context_accept=0,raw_context_correct_accept=0,raw_context_wrong_accept=0,quant_raw_agree=0,certified=0,cert_fixed_accept=0,cert_fixed_correct_accept=0,cert_fixed_wrong_accept=0,cert_context_accept=0,cert_context_correct_accept=0,cert_context_wrong_accept=0,unknown=0,unknown_raw_fixed=0,unknown_raw_context=0,unknown_cert_fixed=0,unknown_cert_context=0,semantic_n=0,semantic_raw_cap=0.,semantic_quant_cap=0.,candidate_size=[],alias_raw_group=0,alias_quant_group=0)
def eval_policy(E,arm,Q,src,labels,families,semantic,fixed,gates,alias):
 res={k:metrics_empty()for k in set(families)};rawtimes=[];quanttimes=[];maxdelta=0.;obs=0;eps=np.finfo(np.float32).eps/2;gamma=(2*ED+2)*eps/(1-(2*ED+2)*eps);normmax=float(np.linalg.norm(E.astype(np.float64),axis=1).max());err=arm['err'].astype(np.float64);qn=np.linalg.norm(Q.astype(np.float64),axis=1)
 for base in range(0,len(Q),16):
  guard();q=Q[base:base+16];t=tick();rsc=raw_scores(E,q);rawtimes.append(ms(t));s,dt=score_arm(arm,q);quanttimes.append(dt)
  rad=qn[base:base+len(q),None]*(err[None,:]+gamma*(normmax+err[None,:]))+1e-10
  delta=np.abs(s.astype(np.float64)-rsc);assert np.all(delta<=rad+1e-9);maxdelta=max(maxdelta,float(delta.max()));obs+=delta.size
  for j,row in enumerate(s):
   i=base+j;m=res[families[i]];label=int(labels[i]);known=label>=0;unknown=label==-1;m['n']+=1;m['known']+=int(known);m['unknown']+=int(unknown)
   rawrank=stable_top(rsc[j]);qr=stable_top(row);rw=int(rawrank[0]);qw=int(qr[0]);m['raw_correct']+=int(known and rw==label);m['quant_correct']+=int(known and qw==label);m['quant_raw_agree']+=int(rw==qw)
   if label in alias:m['alias_raw_group']+=int(rw in (label,alias[label]));m['alias_quant_group']+=int(qw in (label,alias[label]))
   lo=row.astype(np.float64)-rad[j];hi=row.astype(np.float64)+rad[j];other=hi.copy();other[qw]=-np.inf;maxo=float(other.max());cert=float(lo[qw])>maxo;m['certified']+=int(cert)
   kth=float(np.partition(lo,-QK)[-QK]);cand=np.flatnonzero(hi>=kth);assert np.all(np.isin(rawrank,cand));m['candidate_size'].append(len(cand))
   for name,(sc,gc) in [('fixed',fixed),('context',gates[int(src[i])])]:
    ra=float(rsc[j,rw])>=sc and float(rsc[j,rw]-rsc[j,rawrank[1]])>=gc
    qa=cert and float(lo[qw])>=sc and float(lo[qw])-maxo>=gc
    if label!=-2:
     m['raw_'+name+'_accept']+=int(ra);m['raw_'+name+'_correct_accept']+=int(ra and known and rw==label);m['raw_'+name+'_wrong_accept']+=int(ra and known and rw!=label)
     m['cert_'+name+'_accept']+=int(qa);m['cert_'+name+'_correct_accept']+=int(qa and known and qw==label);m['cert_'+name+'_wrong_accept']+=int(qa and known and qw!=label)
    m['unknown_raw_'+name]+=int(unknown and ra);m['unknown_cert_'+name]+=int(unknown and qa)
   if semantic[i]is not None:
    ref=semantic[i];m['semantic_n']+=1;m['semantic_raw_cap']+=len(np.intersect1d(rawrank,ref))/min(QK,len(ref));m['semantic_quant_cap']+=len(np.intersect1d(qr,ref))/min(QK,len(ref))
 for m in res.values():
  m['candidate_size']=stats(m['candidate_size'])
  if m['semantic_n']:m['semantic_raw_cap']/=m['semantic_n'];m['semantic_quant_cap']/=m['semantic_n']
 return dict(families=res,raw_score_ms=stats(rawtimes),packed_score_ms=stats(quanttimes),score_bound_comparisons=obs,max_actual_abs_delta=maxdelta)
def build_ctx_gallery(catalog,z,rr,known,unknown,nuisance,mix,drift,center,W,R,ctx,start,end):
 y=np.empty((end-start,ED),np.float32);t=tick()
 for b in range(start,end,BLOCK):
  guard();e=min(b+BLOCK,end);y[b-start:e-start]=ctx_gallery(catalog[b:e],z[b:e],rr,known,unknown,nuisance,mix,drift,center,W,R,ctx)
 return y,ms(t)
def one9(seed):
 guard(True);r=np.random.default_rng(seed+13);known,ov,ot,nuisance=prototypes(seed);mix,drift=mixer(seed);R=atlas(seed)
 tr=codes(12000,r,'train');zt=id_latent(len(tr),r);m=np.zeros_like(tr)
 a=sensor(tr,zt,m,r,known,ov,nuisance,mix);b=sensor(tr,zt,m,r,known,ov,nuisance,mix);center,W=fit_embed(a,b);del tr,zt,a,b,m
 rr=np.random.default_rng(seed+100003);catalog=codes(N,rr,'test');z=id_latent(N,rr);alias={}
 for base in (0,OLDN):
  for j in range(base,base+128,2):
   catalog[j+1]=catalog[j];delta=(.002,.02,.1)[(j//2)%3];z[j+1]=unit((z[j]+delta*unit(rr.normal(size=(1,ID_D)).astype(np.float32))[0])[None,:])[0];alias[j]=j+1;alias[j+1]=j
 Eold,old_ms=build_ctx_gallery(catalog,z,rr,known,ot,nuisance,mix,drift,center,W,R,'old',0,OLDN)
 vr=np.random.default_rng(seed+110003);cs=codes(4096,vr,'cal');zz=id_latent(len(cs),vr);cal0=ctx_gallery(cs,zz,vr,known,ov,nuisance,mix,drift,center,W,R,'old')
 m0=scales(cal0,8,'coord_range');p0,e0,c0=encode_pack(Eold,m0);oldsha=hashlib.sha256(memoryview(p0).cast('B')).hexdigest()
 # Canonical fixed admission calibrated on old gallery only, disjoint IDs.
 Qc=np.concatenate((ctx_observe(catalog[512:608],z[512:608],np.zeros_like(catalog[512:608]),vr,known,ov,nuisance,mix,drift,center,W,R,'old'),ctx_observe(codes(128,vr,'cal'),id_latent(128,vr),np.zeros((128,A),np.uint8),vr,known,ov,nuisance,mix,drift,center,W,R,'old')))
 fixed,fixedrec=fit_gate(*top2_batch(Eold,Qc),np.r_[np.arange(512,608),np.full(128,-1)])
 emit(dict(stage='base',seed=seed,old=N-(N-OLDN),old_packed_sha256=oldsha,old_build_ms=old_ms,old_encode=c0,fixed_gate=fixedrec))
 for ctx in ('atlas','sensor'):
  ar=np.random.default_rng(seed+210007+(0 if ctx=='atlas' else 571));ac=codes(2048,ar,'train');az=id_latent(len(ac),ar)
  t=tick();Aold=ctx_gallery(ac,az,ar,known,ov,nuisance,mix,drift,center,W,R,'old');Anew=ctx_gallery(ac,az,ar,known,ov,nuisance,mix,drift,center,W,R,ctx);anchor_ms=ms(t)
  pars,fit_ms=fit_transport(Anew,Aold);reverse,rev_ms=fit_transport(Aold,Anew)
  vc=codes(256,ar,'cal');vz=id_latent(len(vc),ar);Vold=ctx_gallery(vc,vz,ar,known,ov,nuisance,mix,drift,center,W,R,'old');Vnew=ctx_gallery(vc,vz,ar,known,ov,nuisance,mix,drift,center,W,R,ctx)
  alignment={'before_mean_cos':float(np.mean(np.sum(Vold*Vnew,axis=1))), 'after':{k:float(np.mean(np.sum(Vold*apply_transport(Vnew,v,k),axis=1)))for k,v in pars.items()}}
  # Separate scale anchors, never the fit or test query IDs.
  ss=codes(4096,ar,'cal');sz=id_latent(len(ss),ar);scale_local=ctx_gallery(ss,sz,ar,known,ov,nuisance,mix,drift,center,W,R,ctx)
  Enew,build_new=build_ctx_gallery(catalog,z,ar,known,ot,nuisance,mix,drift,center,W,R,ctx,OLDN,N)
  # Costly actual re-acquisition of all old identities in new context.
  # This is not a hidden analytic inverse or old vector reconstruction.
  Eoldlocal,reacq=build_ctx_gallery(catalog,z,ar,known,ot,nuisance,mix,drift,center,W,R,ctx,0,OLDN)
  newlocal_meta=scales(scale_local,8,'coord_range');pl,el,cl=encode_pack(Enew,newlocal_meta);pr,er,cr=encode_pack(Eoldlocal,newlocal_meta)
  changed=int(np.count_nonzero(np.any(pr!=p0,axis=1)))
  Qc,Cs,Cl,Cf,_=matrix_queries(seed,ctx,catalog,z,known,ov,ot,nuisance,mix,drift,center,W,R,True)
  Qt,Ts,Tl,Tf,semantic=matrix_queries(seed,ctx,catalog,z,known,ov,ot,nuisance,mix,drift,center,W,R,False)
  emit(dict(stage='context',seed=seed,context=ctx,anchor_acquire_ms=anchor_ms,fit_ms=fit_ms,reverse_fit_ms=rev_ms,alignment=alignment,new_build_ms=build_new,reacquire_old_ms=reacq,reencode_old=cr,old_changed_packed_rows=changed,validation_queries=len(Qc),test_queries=len(Qt)))
  for kind in ('no_transport','procrustes','affine','rank8','reencode'):
   guard();scale_ms=transform_ms=0.
   if kind=='no_transport':
    ne=Enew;pn,en,meta,enc=pl,el,newlocal_meta,cl;oldE,oldp,olde,oldmeta=Eold,p0,e0,m0;paramB=0
   elif kind=='reencode':
    ne=Enew;pn,en,meta,enc=pl,el,newlocal_meta,cl;oldE,oldp,olde,oldmeta=Eoldlocal,pr,er,newlocal_meta;paramB=sum(x.nbytes for x in reverse['affine'])
   else:
    t=tick();ne=apply_transport(Enew,pars[kind],kind);cs=apply_transport(scale_local,pars[kind],kind);transform_ms=ms(t);t=tick();meta=scales(cs,8,'coord_range');scale_ms=ms(t);pn,en,enc=encode_pack(ne,meta);oldE,oldp,olde,oldmeta=Eold,p0,e0,m0;paramB=sum(x.nbytes for x in pars[kind])
   assert hashlib.sha256(memoryview(p0).cast('B')).hexdigest()==oldsha
   E=np.concatenate((oldE,ne));err=np.r_[olde,en];arm=dict(kind='packed',segments=[(0,oldp,oldmeta),(OLDN,pn,meta)],err=err)
   qc,qcal_ms=policy_queries(Qc,Cs,kind,pars,reverse);qt,qtest_ms=policy_queries(Qt,Ts,kind,pars,reverse)
   t=tick();be,ga,wi=top2_batch(E,qc);gates=[];grecs=[]
   for ix in (0,1):
    m=Cs==bool(ix);cut,rec=fit_gate(be[m],ga[m],wi[m],Cl[m]);gates.append(cut);grecs.append(rec)
   cal_ms=ms(t);res=eval_policy(E,arm,qt,Ts,Tl,Tf,semantic,fixed,gates,alias)
   memory=oldp.nbytes+pn.nbytes+err.nbytes+N*4+oldmeta['lo'].nbytes+oldmeta['scale'].nbytes+(0 if kind=='reencode'else meta['lo'].nbytes+meta['scale'].nbytes)+paramB
   emit(dict(stage='policy',seed=seed,context=ctx,kind=kind,memory_B=memory,transport_param_B=paramB,new_transform_and_scale_input_ms=transform_ms,new_scale_ms=scale_ms,new_encode=enc,qcal_transform_ms=qcal_ms,qtest_transform_ms=qtest_ms,gate_calibration_ms=cal_ms,gates=grecs,old_immutable=kind!='reencode',old_packed_sha256=oldsha if kind!='reencode'else hashlib.sha256(memoryview(pr).cast('B')).hexdigest(),results=res,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
   del E,err,arm,qc,qt,be,ga,wi
  del Enew,Eoldlocal,pl,el,pr,er
  gc.collect()
 emit(dict(stage='seed_done',seed=seed,old_packed_immutable=hashlib.sha256(memoryview(p0).cast('B')).hexdigest()==oldsha,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def main():
 emit(dict(scope='B9 independent paired-anchor synthetic context alignment, immutable old 8-bit min/max codebook; no native',n=N,old=OLDN,seeds=[1103,1301],contexts=['atlas','sensor'],anchor_pairs=2048,anchor_holdout=256))
 for seed in (1103,1301):one9(seed)
 emit(dict(terminal='PASS',peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=='__main__':main()
