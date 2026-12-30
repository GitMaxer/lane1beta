"""Standalone synthetic B5: 1M scale, CPU and T4 resident batched FP32.
No project, private corpus, credentials, or native organism inputs.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(_k,'1')
import argparse,hashlib,traceback,gc,sys,torch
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
MASK=(1<<64)-1
def counter(ids,view,coord,lane,seed):
 ids=np.asarray(ids,dtype=np.uint64)
 if ids.ndim!=1 or int(view)>=256 or int(lane)>=256 or (len(ids) and int(ids.max())>=1<<40):raise ValueError('counter range')
 cc=np.asarray(coord,dtype=np.uint64)
 if cc.ndim==0:cc=cc.reshape(1)
 if len(cc) and int(cc.max())>=256:raise ValueError('coordinate range')
 key=(ids[:,None]<<np.uint64(24))|(np.uint64(view)<<np.uint64(16))|(cc[None,:]<<np.uint64(8))|np.uint64(lane)
 z=key+np.uint64((int(seed)*0x9E3779B97F4A7C15)&MASK)+np.uint64(0x9E3779B97F4A7C15)
 z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
 z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
 return z^(z>>np.uint64(31))
def latent_key(c,m,ids,seed,known,unknown):
 x=np.zeros((len(c),D),np.float32)
 for a in range(A):
  v=known[a][c[:,a]]
  absent=m[:,a]==1;novel=m[:,a]==2;ambig=m[:,a]==3
  v[absent]=0
  if novel.any():v[novel]=unknown[a][(counter(ids[novel],0,a,5,seed)[:,0]%len(unknown[a])).astype(np.int32)]
  if ambig.any():
   other=(c[ambig,a].astype(np.int32)+1+(counter(ids[ambig],0,a,6,seed)[:,0]%(C[a]-1)).astype(np.int32))%C[a]
   v[ambig]=(v[ambig]+known[a][other])*.5
  x+=v
 both=(m[:,0]==0)&(m[:,1]==0)
 if both.any():x[both]+=.18*np.sqrt(D)*known[0][c[both,0]]*known[1][c[both,1]]
 return x
def sensory(latent,ids,view,seed,nuisance,sigma):
 # 52-bit open uniforms, independent lanes per Box-Muller coordinate.
 u=((counter(ids,view,np.arange(D),11,seed)>>np.uint64(12)).astype(np.float64)+.5)*2.**-52
 v=((counter(ids,view,np.arange(D),12,seed)>>np.uint64(12)).astype(np.float64)+.5)*2.**-52
 noise=(np.sqrt(-2*np.log(u))*np.cos(2*np.pi*v)).astype(np.float32)
 ctx=(counter(ids,view,0,13,seed)[:,0]%len(nuisance)).astype(np.int32)
 return latent+.30*nuisance[ctx]+np.float32(sigma)*noise
def exact_scores(x,W):
 # Explicit non-BLAS einsum reduction: verify real per-row equality for
 # permutation/subset, not assume a matmul's GEMV/GEMM kernel identity.
 return np.einsum('bi,ij->bj',basis(x),W,optimize=False,dtype=np.float32)

# Runtime controls and receipts.
ARGS=None;DEADLINE=None;OUT=None
def event(x):
 line=json.dumps(x,sort_keys=True,allow_nan=False);print(line,flush=True)
 if OUT is not None:OUT.write(line+'\n');OUT.flush()
def safety(start=False):
 if time.monotonic()>DEADLINE:raise RuntimeError('wall budget')
 with open('/proc/meminfo') as f:av=next(int(x.split()[1]) for x in f if x.startswith('MemAvailable:'))
 minm=ARGS.min_free_mib if start else ARGS.floor_mib
 if av<minm*1024:raise RuntimeError('host memory reserve')
 if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>=ARGS.rss_cap_mib*1024:raise RuntimeError('host RSS cap')
def nowrss():
 with open('/proc/self/status') as f:return int(next(x.split()[1] for x in f if x.startswith('VmRSS:')))
def digest(a):
 if not a.flags.c_contiguous:raise ValueError('digest requires owned contiguous array')
 return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def synchronize(device):
 if device.type=='cuda':torch.cuda.synchronize(device)
def finite_host(a):
 if not np.isfinite(a).all():raise ValueError('nonfinite host array')
# Exact numerical FP32 ordering + stable ascending ID tie break. No eps.
def score_keys(s,ids):
 if s.dtype!=torch.float32 or s.ndim!=2 or ids.dtype!=torch.int64 or ids.ndim!=1 or s.shape[1]!=len(ids):raise ValueError('score key geometry')
 bits=s.contiguous().view(torch.int32).to(torch.int64).bitwise_and_(0xffffffff)
 bits.masked_fill_(s==0,0) # +0 and -0 equal in numerical score comparison
 neg=(bits&0x80000000)!=0
 rank=torch.where(neg,(~bits)&0xffffffff,bits^0x80000000)
 key=((rank-0x80000000)<<32)|(0xffffffff-ids.reshape(1,-1))
 return key
def np_top(s,k=128):
 ids=np.arange(len(s),dtype=np.int64)
 return np.lexsort((ids,-s))[:min(k,len(s))]
def key_controls(device):
 s=np.asarray([[0.,-0.,.1,.1,-.1,-.1,1e-8,-1e-8],[2.,2.,-3.,-3.,0.,-0.,1.9999999,2.]],np.float32)
 ids=torch.arange(s.shape[1],dtype=torch.int64,device=device);t=torch.from_numpy(s).to(device)
 out=torch.topk(score_keys(t,ids),s.shape[1],dim=1,sorted=True).indices.cpu().numpy()
 expect=np.stack([np_top(row,len(row)) for row in s]);assert np.array_equal(out,expect)
 # Cross-tile equal top scores span the cut; smallest IDs win exactly.
 mat=torch.tensor([[0.,0.],[1.,0.],[1.,0.],[0.,0.],[1.,0.],[1.,0.],[-1.,0.],[0.,0.]],device=device)
 q=torch.tensor([[1.,0.]],device=device);ii,v,_,_=topk_resident(mat,q,3,2)
 assert ii.tolist()==[[1,2]] and v.tolist()==[[1.,1.]]
 event(dict(stage='tie_key_control',device=str(device),rows=len(s),exact_numeric_order=True,signed_zero_equal=True,cross_tile_cut_tie=True,eps_perturbation=False))
def topk_resident(mat,Q,block,k=128):
 # GPU tensor stays resident. Only compact topK values, IDs and signed keys
 # across tiles; deterministic ordering across score ties and tile boundaries.
 device=mat.device;B=len(Q);bestk=torch.empty((B,0),dtype=torch.int64,device=device);bestid=bestk;bestscore=torch.empty((B,0),dtype=torch.float32,device=device)
 synchronize(device);t=tick()
 for base in range(0,len(mat),block):
  safety();row=mat[base:base+block]
  score=Q@row.T;ids=torch.arange(base,base+len(row),device=device,dtype=torch.int64)
  keys=score_keys(score,ids);_,ix=torch.topk(keys,min(k,len(row)),dim=1,sorted=True)
  ck=keys.gather(1,ix);cs=score.gather(1,ix);ci=ix+base
  allk=torch.cat((bestk,ck),dim=1);allv=torch.cat((bestscore,cs),dim=1);alli=torch.cat((bestid,ci),dim=1)
  bestk,j=torch.topk(allk,min(k,allk.shape[1]),dim=1,sorted=True)
  bestscore=allv.gather(1,j);bestid=alli.gather(1,j)
 synchronize(device);compute_ms=ms(t)
 t=tick();ids=bestid.cpu().numpy().copy();values=bestscore.cpu().numpy().copy();synchronize(device);return ids,values,compute_ms,ms(t)
def numeric_reference(mat,Q,block,k=128):
 # Independent higher precision dot and lexsort over each tile, merge exact
 # topK; runs first 8 queries on full catalogue, not selected union only.
 B=len(Q);q=Q.astype(np.float64);bi=[np.empty(0,np.int64) for _ in range(B)];bs=[np.empty(0,np.float64) for _ in range(B)];t=tick()
 for base in range(0,len(mat),block):
  safety();row=mat[base:base+block].astype(np.float64);v=q@row.T
  for i,s in enumerate(v):
   ix=np_top(s,k);ids=np.r_[bi[i],ix+base];values=np.r_[bs[i],s[ix]]
   keep=np.lexsort((ids,-values))[:k];bi[i]=ids[keep];bs[i]=values[keep]
 return np.stack(bi),np.stack(bs),ms(t)
def quality(ids,values,oracle):
 K=ids.shape[1];r={'n':len(ids),'top1_wrong':0,'hit':0,'fp':0,'macro_recall':0.,'cap_recall':0.,'precision':0.,'candidate_count':int(ids.size)}
 for i,(cand,ref) in enumerate(zip(ids,oracle)):
  h=len(np.intersect1d(cand,ref,assume_unique=True));r['top1_wrong']+=int(cand[0] not in ref);r['hit']+=int(h>0);r['fp']+=K-h;r['macro_recall']+=h/len(ref);r['cap_recall']+=h/min(K,len(ref));r['precision']+=h/K
 for k in ('macro_recall','cap_recall','precision'):r[k]/=len(ids)
 margin=values[:,0]-values[:,1];r['margin']=stats(margin.tolist());r['close_margin']={str(x):int((margin<x).sum()) for x in (1e-3,1e-5,1e-7)}
 return r
def ranking_compare(ai,av,bi,bv):
 overlap=[];maxd=0.;wins=0;orders=0
 for a,x,b,y in zip(ai,av,bi,bv):
  wins+=int(a[0]!=b[0]);orders+=int(not np.array_equal(a,b))
  common=np.intersect1d(a,b,assume_unique=True);overlap.append(len(common)/len(a))
  da={int(k):float(v) for k,v in zip(a,x)};db={int(k):float(v) for k,v in zip(b,y)}
  if len(common):maxd=max(maxd,max(abs(da[int(z)]-db[int(z)]) for z in common))
 return dict(n=len(ai),winner_flips=wins,ordered_topk_different=orders,mean_topk_overlap=float(np.mean(overlap)),common_score_max_abs=maxd)
def full_delta(cpu,gpu,qc,qg,block):
 # Correctness-only separate pass. Exact FP64 subtraction of actual FP32
 # scores, no epsilon and no extrapolation. Top2 receipts come from THIS
 # pass, not earlier timed runs (ordinary repeated arithmetic may differ).
 count=0;total=0.;maxd=0.;per=np.zeros(len(qc),np.float64);t=tick()
 B=len(qc);state=[(np.empty((B,0),np.int64),np.empty((B,0),np.float32)) for _ in range(2)]
 for base in range(0,len(cpu),block):
  safety();a=(qc@cpu[base:base+block].T).numpy();b=(qg@gpu[base:base+block].T).cpu().numpy()
  if not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('nonfinite dense scores')
  d=np.abs(a.astype(np.float64)-b.astype(np.float64));count+=d.size;total+=float(d.sum(dtype=np.float64));maxd=max(maxd,float(d.max()));per=np.maximum(per,d.max(axis=1));del d
  for k,mat in enumerate((a,b)):
   # np.argmax chooses first equal numeric score; global tile IDs increasing.
   row=np.arange(B);i=np.argmax(mat,axis=1);v=mat[row,i].copy()
   if mat.shape[1]>1:
    mat[row,i]=-np.inf;j=np.argmax(mat,axis=1);w=mat[row,j].copy()
    ni=np.stack((i+base,j+base),axis=1);nv=np.stack((v,w),axis=1)
   else:ni=(i+base)[:,None];nv=v[:,None]
   oi,ov=state[k];ii=np.concatenate((oi,ni),axis=1);vv=np.concatenate((ov,nv),axis=1)
   order=np.lexsort((ii,-vv),axis=1)[:,:2];state[k]=(np.take_along_axis(ii,order,axis=1),np.take_along_axis(vv,order,axis=1))
 return dict(score_count=count,max_abs=maxd,mean_abs=total/count,correctness_pass_including_transfer_ms=ms(t)),per,state
def paired_near_ties(device):
 # Independent heldout numeric micro-panel, not altered main catalogue.
 # Actual float32 rows constructed from q and orthogonal axes; FP64
 # reference computed from materialized FP32 rows, not desired target gap.
 r=np.random.default_rng(81919);groups={}
 for delta in (0.,1e-8,1e-7,1e-6,1e-4):
  rr=[]
  for i in range(24):
   q=unit(r.normal(size=(1,D)).astype(np.float32))[0]
   u=r.normal(size=D).astype(np.float64);qd=q.astype(np.float64);u-=u.dot(qd)/qd.dot(qd)*qd;u/=np.linalg.norm(u)
   rows=np.empty((64,D),np.float32);rows[0]=.8*q+.6*u
   if delta==0:rows[1]=rows[0] # exact tie, ascending ID must win
   else:
    a=.8-delta;rows[1]=a*q+np.sqrt(1-a*a)*u
   rows[2:]=unit(r.normal(size=(62,D)).astype(np.float32))*.2
   qc=torch.from_numpy(q.reshape(1,-1));cpu=torch.from_numpy(rows);ci,cv,_,_=topk_resident(cpu,qc,16,8)
   ref=rows.astype(np.float64)@q.astype(np.float64);ri=np_top(ref,8)
   if device.type=='cuda':
    gi,gv,_,_=topk_resident(cpu.to(device),qc.to(device),16,8);gw=int(gi[0,0]);gd=float(gv[0,0]-gv[0,1])
   else:gw=None;gd=None
   rr.append(dict(ref=int(ri[0]),cpu=int(ci[0,0]),cuda=gw,ref_gap=float(ref[ri[0]]-ref[ri[1]]),cpu_gap=float(cv[0,0]-cv[0,1]),cuda_gap=gd))
   if delta==0:assert ci[0,0]==0 and (gw is None or gw==0)
  groups[str(delta)]={'n':len(rr),'cpu_vs_ref_flips':sum(x['cpu']!=x['ref'] for x in rr),'cuda_vs_ref_flips':sum(x['cuda']!=x['ref'] for x in rr) if device.type=='cuda' else None,'cpu_cuda_flips':sum(x['cpu']!=x['cuda'] for x in rr) if device.type=='cuda' else None,'ref_gap':stats([x['ref_gap'] for x in rr]),'cpu_gap':stats([x['cpu_gap'] for x in rr]),'cuda_gap':stats([x['cuda_gap'] for x in rr]) if device.type=='cuda' else None}
 return groups
def generate_matrix(kind,catalog,seed,known,ot,nuisance,W,base,need_index):
 dim=D if kind=='raw' else L;n=len(catalog);mat=np.empty((n,dim),np.float32)
 code=np.empty_like(catalog) if need_index else None;conf=np.empty(catalog.shape,np.float16) if need_index else None;t=tick()
 for b in range(0,n,4096):
  safety();c=catalog[b:b+4096];ids=np.arange(b,b+len(c),dtype=np.uint64)
  latent=latent_key(c,np.zeros_like(c),ids,seed,known,ot);x=sensory(latent,ids,1,seed,nuisance,.067)
  if kind=='raw':mat[b:b+len(c)]=unit(x)
  else:mat[b:b+len(c)]=unit(exact_scores(x,W))
  if need_index:code[b:b+len(c)],conf[b:b+len(c)]=predict(exact_scores(x,W),base)
 finite_host(mat)
 return mat,code,conf,ms(t)
def factor_quality(pred,req,tab,oracle):
 counts=[];results=[];t=tick()
 for i in range(len(pred)):
  axes=np.flatnonzero(req[i]);p=[(int(a),int(pred[i,a])) for a in axes if pred[i,a]!=UNK]
  ids=lookup(tab,p) if len(p)==len(axes) else np.empty(0,np.int32);results.append(ids);counts.append(len(ids))
 dt=ms(t);r={'n':len(pred),'accepted':int(np.sum(np.all((~req)|(pred!=UNK),axis=1))),'hit':0,'fp':0,'recall':0.,'precision':0.,'output_candidates':sum(counts),'lookup_ms':dt}
 for ids,ref in zip(results,oracle):
  h=len(np.intersect1d(ids,ref,assume_unique=True));r['hit']+=int(h>0);r['fp']+=len(ids)-h;r['recall']+=h/len(ref);r['precision']+=h/max(len(ids),1)
 r['recall']/=len(pred);r['precision']/=len(pred);return r
def run():
 safety(True);torch.set_num_threads(ARGS.threads);torch.set_num_interop_threads(1)
 # No reduced precision, no autocast, no TF32 (T4 does not implement TF32).
 torch.set_float32_matmul_precision('highest')
 if hasattr(torch.backends.cuda.matmul,'allow_tf32'):torch.backends.cuda.matmul.allow_tf32=False
 if hasattr(torch.backends.cudnn,'allow_tf32'):torch.backends.cudnn.allow_tf32=False
 device=torch.device('cuda:0' if ARGS.device=='cuda' else 'cpu')
 if device.type=='cuda':
  if not torch.cuda.is_available():raise RuntimeError('requested CUDA unavailable')
  name=torch.cuda.get_device_name(device)
  if ARGS.require_t4 and 'T4' not in name:raise RuntimeError('requested T4 not present')
  torch.cuda.set_per_process_memory_fraction(ARGS.cuda_fraction,0)
  free,total=torch.cuda.mem_get_info(device)
  if free<2*1024**3:raise RuntimeError('CUDA free memory reserve')
 else:name='CPU';free=total=None
 event(dict(stage='begin',scope='synthetic only, host-generated exact inputs, no native or private assets',n=ARGS.n,seed=ARGS.seed,device=str(device),device_name=name,torch=torch.__version__,numpy=np.__version__,cuda_free_B=free,cuda_total_B=total,batches=ARGS.batches,block=ARGS.block,repeats=ARGS.repeats,threads=ARGS.threads,score_policy='FP32 numerical score descending, stable ID ascending; canonical signed zero; exact int64 key, no epsilon'))
 key_controls(torch.device('cpu'))
 if device.type=='cuda':key_controls(device)
 seed=ARGS.seed;r=np.random.default_rng(seed+3);known,ov,ot,nuisance=prototypes(seed);tr=codes(24000,r,'train');mtr=modes_random(len(tr),r);W,fit_ms=fit(tr,observe(tr,mtr,r,known,ov,nuisance),mtr);del tr,mtr
 vr=np.random.default_rng(seed+7);c=codes(4000,vr,'cal');m=modes_random(len(c),vr,True);base,cal=calibrate(scores(observe(c,m,vr,known,ov,nuisance),W),c,m)
 rr=np.random.default_rng(seed+1000003);catalog=codes(ARGS.n,rr,'test');NQ=max(ARGS.batches);targets=rr.integers(ARGS.n*4//5,ARGS.n,size=NQ);cq=catalog[targets];req=np.zeros_like(cq,bool);mq=np.ones_like(cq)
 for i in range(NQ):
  aa=rr.choice(A,size=1+i%4,replace=False);req[i,aa]=True;mq[i,aa]=0
 qid=np.arange(NQ,dtype=np.uint64)+10000000;lat=latent_key(cq,mq,qid,seed,known,ot);xq=sensory(lat,qid,1,seed,nuisance,.14)
 single,cf=predict(exact_scores(xq,W),base);qraw=unit(xq);qlearn=exact_scores(xq,W)
 for i in range(NQ):
  for a in range(A):
   if not req[i,a]:qlearn[i,OFF[a]:OFF[a+1]]=0
 qlearn=unit(qlearn);oracle=[truth(catalog,[(a,int(cq[i,a])) for a in np.flatnonzero(req[i])]) for i in range(NQ)]
 assert all(len(ref)>0 for ref in oracle)
 oracleidx=postings(catalog)
 for i,ref in enumerate(oracle):assert np.array_equal(ref,lookup(oracleidx,[(a,int(cq[i,a])) for a in np.flatnonzero(req[i])]))
 del oracleidx
 event(dict(stage='input_binding',catalogue_code_sha256=digest(catalog),model_sha256=digest(W),raw_query_sha256=digest(qraw),learned_query_sha256=digest(qlearn),fit_ms=fit_ms,calibration=cal,oracle_exact_queries=NQ,oracle_cardinality=stats([len(x) for x in oracle])))
 for kind,Q in [('raw',qraw),('learned',qlearn)]:
  safety();mat,code,conf,build_ms=generate_matrix(kind,catalog,seed,known,ot,nuisance,W,base,kind=='raw')
  source_sha=digest(mat);t=tick();cpu=torch.from_numpy(mat);cpuq=torch.from_numpy(Q);cpu_setup_ms=ms(t)
  if kind=='raw':
   t=tick();tab=postings(code);idx_ms=ms(t)
   factor={str(B):[factor_quality(single[:B],req[:B],tab,oracle[:B]) for _ in range(ARGS.repeats)] for B in ARGS.batches}
   # Independent unknown required-axis controls; no strict ground truth
   # label for unknown/ambiguous/missing. Any inferred match unsupported.
   unk={}
   for md in (1,2,3):
    cn=cq[:min(48,NQ)].copy();mn=mq[:len(cn)].copy();rn=req[:len(cn)]
    changed=[int(np.flatnonzero(z)[0]) for z in rn]
    for i,a in enumerate(changed):mn[i,a]=md
    ii=np.arange(len(cn),dtype=np.uint64)+11000000+md*1000
    xx=sensory(latent_key(cn,mn,ii,seed,known,ot),ii,1,seed,nuisance,.14)
    pp,_=predict(exact_scores(xx,W),base)
    full=0;unsupported=0
    for i,row in enumerate(pp):
     aa=np.flatnonzero(rn[i]);p=[(int(a),int(row[a])) for a in aa if row[a]!=UNK]
     if len(p)==len(aa):full+=1;unsupported+=len(lookup(tab,p))
    unk[str(md)]={'n':len(cn),'required_axis_false_accept':sum(int(pp[i,a]!=UNK) for i,a in enumerate(changed)),'full_query_accept':full,'unsupported_candidates':unsupported}
   event(dict(stage='factor_host_baseline',n=len(code),array_B=code.nbytes+conf.nbytes+tablebytes(tab)+W.nbytes+base.nbytes+len(code)*4,code_sha256=digest(code),catalogue_known_axes=int(code.size),accepted=int((code!=UNK).sum()),wrong=int(((code!=UNK)&(code!=catalog)).sum()),index_build_ms=idx_ms,all_results_not_topk=True,oracle_uses_supplied_synthetic_truth=True,query=factor,unknown_controls=unk))
   del tab,code,conf;gc.collect()
  gpu=gpuq=None;transport_sample=None
  t=tick()
  if device.type=='cuda':
   gpu=cpu.to(device,non_blocking=False);synchronize(device);h2d_ms=ms(t)
   t=tick();gpuq=cpuq.to(device,non_blocking=False);synchronize(device);query_h2d_ms=ms(t)
   # Explicit transport admission on deterministic distributed rows, not
   # arithmetic/hash identity. The actual same-dtype host tensor is copied.
   sample=np.unique(np.linspace(0,len(mat)-1,min(128,len(mat)),dtype=np.int64));ix=torch.from_numpy(sample)
   t=tick();assert gpu.dtype==cpu.dtype and tuple(gpu.shape)==tuple(cpu.shape) and torch.equal(gpu.index_select(0,ix.to(device)).cpu(),cpu.index_select(0,ix)) and torch.equal(gpuq.cpu(),cpuq)
   transport_sample=dict(matrix_rows=len(sample),query_rows=len(cpuq),exact_payload=True,ms=ms(t))
  else:h2d_ms=query_h2d_ms=None
  event(dict(stage='matrix_setup',kind=kind,shape=list(mat.shape),array_B=mat.nbytes,host_sha256=source_sha,build_ms=build_ms,cpu_tensor_setup_ms=cpu_setup_ms,h2d_ms=h2d_ms,query_h2d_ms=query_h2d_ms,transport_sample=transport_sample,resident_KiB=nowrss(),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  # Smoke independent topK algorithm against complete small CPU numeric sort.
  sub=min(len(mat),1024);s=cpuq[:min(4,NQ)]@cpu[:sub].T;ai,av,_,_=topk_resident(cpu[:sub],cpuq[:len(s)],min(127,sub),128)
  for i,row in enumerate(s.numpy()):
   # Matmul kernel may choose different reduction for block size; exact
   # tie-key selection independently verified on actual per-block scores.
   # Compare independent block-concatenated score ranking.
   # Use identical final short tile and same B, not GEMV vs batch.
   actual=np.concatenate([(cpuq[:len(s)]@cpu[:sub][j:j+min(127,sub)].T).numpy()[i] for j in range(0,sub,min(127,sub))])
   assert np.array_equal(ai[i],np_top(actual,128))
  # Warm small query, then actual warm resident batched measured passes.
  topk_resident(cpu,cpuq[:1],ARGS.block)
  if gpu is not None:topk_resident(gpu,gpuq[:1],ARGS.block)
  records={};last_cpu=last_gpu=None
  for B in ARGS.batches:
   timing={'cpu':[],'cuda':[]};ci=cv=gi=gv=None
   for rep in range(ARGS.repeats):
    devices=('cuda','cpu') if gpu is not None and rep%2 else (('cpu','cuda') if gpu is not None else ('cpu',))
    for which in devices:
     if which=='cpu':
      ci,cv,dt,d2h=topk_resident(cpu,cpuq[:B],ARGS.block);timing['cpu'].append(dict(warm_score_select_ms=dt,result_host_copy_ms=d2h,total_ms=dt+d2h))
     else:
      gi,gv,dt,d2h=topk_resident(gpu,gpuq[:B],ARGS.block);timing['cuda'].append(dict(warm_score_select_ms=dt,result_d2h_ms=d2h,total_ms=dt+d2h))
   rec=dict(batch=B,timing=timing,cpu_quality=quality(ci,cv,oracle[:B]),cuda_quality=quality(gi,gv,oracle[:B]) if gi is not None else None,ranking=ranking_compare(ci,cv,gi,gv) if gi is not None else None)
   records[str(B)]=rec;last_cpu=(ci,cv);last_gpu=(gi,gv) if gi is not None else None
  ri,rv,ref_ms=numeric_reference(mat,Q[:min(8,NQ)],ARGS.block)
  numeric={'queries':len(ri),'ms':ref_ms,'cpu_vs_float64':ranking_compare(last_cpu[0][:len(ri)],last_cpu[1][:len(ri)],ri,rv),'cuda_vs_float64':ranking_compare(last_gpu[0][:len(ri)],last_gpu[1][:len(ri)],ri,rv) if last_gpu is not None else None}
  delta=None;cert=None
  if gpu is not None:
   delta,per,state=full_delta(cpu,gpu,cpuq,gpuq,ARGS.block)
   ci,cv=state[0];gi,gv=state[1];margin=cv[:,0].astype(np.float64)-cv[:,1].astype(np.float64)
   # Observational certificate from this exact measured correctness pass,
   # not extrapolated to future hardware or unseen queries.
   mask=margin>2*per;assert np.all(ci[mask,0]==gi[mask,0])
   cert=dict(eligible=int(mask.sum()),winner_same=int((ci[mask,0]==gi[mask,0]).sum()),total=len(mask),all_score_pass_winner_flips=int((ci[:,0]!=gi[:,0]).sum()),cpu_warm_vs_compare_winner_flips=int((last_cpu[0][:,0]!=ci[:,0]).sum()),cuda_warm_vs_compare_winner_flips=int((last_gpu[0][:,0]!=gi[:,0]).sum()),rule='CPU margin > 2 * measured per-query max absolute CPU/T4 score delta in same correctness pass')
  event(dict(stage='dense_batched',kind=kind,records=records,numeric_reference=numeric,full_score_delta=delta,observed_winner_certificate=cert,cuda_peak_allocated_B=torch.cuda.max_memory_allocated() if gpu is not None else None,cuda_peak_reserved_B=torch.cuda.max_memory_reserved() if gpu is not None else None,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  del mat,cpu,cpuq,gpu,gpuq;gc.collect()
  if device.type=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
 event(dict(stage='near_tie_micro',groups=paired_near_ties(device),separate_from_catalogue=True))
 safety();event(dict(terminal='COMPLETE_CPU_T4_SCALE' if device.type=='cuda' else 'CPU_SMOKE_COMPLETE_NO_CUDA',peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
def main():
 global ARGS,DEADLINE,OUT
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=1000000);ap.add_argument('--seed',type=int,default=977);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--require-t4',action='store_true');ap.add_argument('--batches',default='1,8,64,256');ap.add_argument('--block',type=int,default=32768);ap.add_argument('--threads',type=int,default=1);ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--budget-s',type=int,default=1800);ap.add_argument('--rss-cap-mib',type=int,default=3500);ap.add_argument('--min-free-mib',type=int,default=4800);ap.add_argument('--floor-mib',type=int,default=1536);ap.add_argument('--cuda-fraction',type=float,default=.6);ap.add_argument('--output',default='-')
 ARGS=ap.parse_args();ARGS.batches=sorted(set(map(int,ARGS.batches.split(','))));DEADLINE=time.monotonic()+ARGS.budget_s
 if not 256<=ARGS.n<2**32-1 or not ARGS.batches or min(ARGS.batches)<1 or max(ARGS.batches)>256 or ARGS.block<128 or ARGS.threads!=1 or ARGS.repeats<1 or not 0<ARGS.cuda_fraction<=.8:raise ValueError('invalid fixed bounds')
 if ARGS.output!='-':OUT=open(ARGS.output,'x')
 try:
  with torch.inference_mode():run()
 except BaseException as e:
  event(dict(terminal='FAILED_CLOSED',error=type(e).__name__,reason=str(e),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  raise
 finally:
  if OUT is not None:OUT.close()
if __name__=='__main__':main()
