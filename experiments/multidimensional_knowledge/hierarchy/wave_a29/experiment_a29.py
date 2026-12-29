"""A29 dual-space measured/synthetic identity and composition; aggregate only."""
import argparse,hashlib,importlib.util,json,resource,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
P=Path(__file__).resolve().parents[1]/'wave_a28'/'experiment_a28.py';assert hashlib.sha256(P.read_bytes()).hexdigest()=='a457bba89f3576f21ab640a83bf80666a843a14cb136f6082e67f2010e39d982';s=importlib.util.spec_from_file_location('measured_a28',P);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)

def measured_split(C,mapping,c):
 rng=np.random.default_rng(461+2*c+7003);uval=int(np.flatnonzero(np.all(mapping==1-mapping[c],axis=1))[0]);tr=[];va=[];te=[]
 for k in range(8):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:4]);va.extend(q[4:6]);te.extend(q[6:])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));B=q[:2];te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,B,te]))==len(C);partial=np.full((2,3),np.nan);return tr,va,B,te,np.full(len(B),c%3)

def synthetic(seed,ent):
 r=np.random.default_rng(seed);mapping=np.array([[a,b,c]for a in range(4)for b in range(4)for c in range(4)]);perm=r.permutation(64);unknown_val=set(perm[:8]);unknown_test=set(perm[8:16]);codes=r.normal(size=(3,4,6));mix=r.normal(size=(3,6,72))/np.sqrt(18);shift=r.normal(size=(8,72))*.22;Xs=[];Ys=[];Cs=[];tr=[];va=[];B=[];te=[];miss=[]
 for c,y in enumerate(mapping):
  role='val'if c in unknown_val else 'test'if c in unknown_test else 'known';n=8 if role=='val'else 12 if role=='test'else 24
  for i in range(n):
   ident=r.normal(size=72)*.75;signal=sum(codes[j,y[j]]@mix[j]for j in range(3));x=signal+ident+shift+r.normal(0,.35,(8,72))
   if ent:x=np.tanh(.6*x)+.2*x+.2*shift*signal
   idx=len(Xs);Xs.append(x);Ys.append(y);Cs.append(c)
   if role=='known':(tr if i<12 else va if i<16 else te).append(idx)
   elif role=='val':va.append(idx)
   else:
    if i<2:B.append(idx);miss.append(c%3)
    else:te.append(idx)
 return np.stack(Xs),np.array(Ys),np.array(Cs),mapping,tuple(np.array(v)for v in (tr,va,B,te,miss))
def prep(X,tr):
 D=X.shape[-1];median=np.nanmedian(X[tr].reshape(-1,D),axis=0);median=np.where(np.isfinite(median),median,0);a=np.where(np.isfinite(X),X,median);mu=a[tr].reshape(-1,D).mean(0);sd=np.maximum(a[tr].reshape(-1,D).std(0),1e-8);return (a-mu)/sd,int(median.nbytes+mu.nbytes+sd.nbytes)
def bases(x,tr):
 D=x.shape[-1];z=x[tr].reshape(-1,D);s=z-z.mean(0);_,U=np.linalg.eigh(s.T@s);P=U[:,-22:];m=x[tr].mean(1);w=(x[tr]-m[:,None,:]).reshape(-1,D);sw=w.T@w/len(w);sb=(m-m.mean(0)).T@(m-m.mean(0))/len(m);S=.8*sw+np.eye(D)*(.2*np.trace(sw)/D+1e-8);_,q=eigh(sb,S);Q=q[:,-22:];return P,Q

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def gallery(ids,seed):
 r=np.random.default_rng(seed);p=r.permutation(ids);return p[:len(p)//2],p[len(p)//2:]
def similarities(F,enrolled,absent):
 g=unit(F[enrolled,0]);a=unit(F[enrolled,1:].reshape(-1,F.shape[-1]));b=unit(F[absent,1:].reshape(-1,F.shape[-1]));return np.r_[a@g.T,b@g.T]
def labels(enrolled,absent,V):return np.r_[np.repeat(np.arange(len(enrolled)),V-1),np.full(len(absent)*(V-1),-1)]
def retrieval_score(s,comp=None,ident=None,w=0.,gate=False):
 if comp is None:p=s.argmax(1);return p,s[np.arange(len(s)),p],np.ones(len(s),bool)
 z=(1-w)*comp+w*ident
 if gate:
  p=ident.argmax(1);k=min(3,comp.shape[1]);top=np.argpartition(comp,-k,axis=1)[:,-k:];ok=np.any(top==p[:,None],1)
 else:p=z.argmax(1);ok=np.ones(len(p),bool)
 return p,z[np.arange(len(z)),p],ok

def calibration(pred,score,eligible,y):
 kn=y>=0;uk=~kn;best=None
 for t in np.r_[-np.inf,np.unique(np.quantile(score,np.linspace(0,1,101))),np.inf]:
  a=eligible&(score>=t);fa=float(np.mean(a[uk]));good=int(np.sum(a&kn&(pred==y)));key=(fa<=.15,good if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t),fa)
 return best

def retrieval_metrics(pred,score,elig,y,cut,alias):
 kn=y>=0;uk=~kn;a=elig&(score>=cut);good=(pred==y)&kn;out=dict(known_n=int(kn.sum()),unknown_n=int(uk.sum()),known_top1=float(np.mean(good[kn])),known_correct_accept=float(np.mean((good&a)[kn])),known_wrong_accept=float(np.mean((a&~good)[kn])),absent_false_match=float(np.mean(a[uk])),alias_n=int(alias.sum()),alias_false_match=float(np.mean(a[alias]))if alias.any()else None,nonalias_false_match=float(np.mean(a[uk&~alias]))if (uk&~alias).any()else None);return out

def retrieval(F,C,va,te,V,seed):
 ve,vu=gallery(va,seed);te0,tu=gallery(te,seed+1);yv=labels(ve,vu,V);yt=labels(te0,tu,V);alias=np.r_[np.zeros(len(te0)*(V-1),bool),np.repeat(np.isin(C[tu],C[te0]),V-1)];vs={k:similarities(v,ve,vu)for k,v in F.items()};ts={k:similarities(v,te0,tu)for k,v in F.items()};out={}
 for name in ('raw','pca22','paired22','comp14','id8','concat22'):
  p,s,e=retrieval_score(vs[name]);_,cut,fa=calibration(p,s,e,yv);q,z,h=retrieval_score(ts[name]);out[name]=retrieval_metrics(q,z,h,yt,cut,alias)|dict(val_FA=fa)
 for name,gg in [('dual_fused',False),('dual_gate',True)]:
  best=None
  for w in (0.,.25,.5,.75,1.):
   p,s,e=retrieval_score(None,vs['comp14'],vs['id8'],w,gg);key,cut,fa=calibration(p,s,e,yv);k=(key,w)
   if best is None or k>best[0]:best=(k,w,cut,fa)
  _,w,cut,fa=best;q,z,h=retrieval_score(None,ts['comp14'],ts['id8'],w,gg);out[name]=retrieval_metrics(q,z,h,yt,cut,alias)|dict(val_FA=fa,identity_weight=w)
 return out

def aug(x):return np.column_stack((x,np.ones(len(x))))
def stat(x,y,k):a=aug(x);return a.T@a,a.T@np.eye(k)[y.astype(int)]
def lda(g,b):
 n=b[-1];mu=b[:-1]/n;cv=(g[:-1,:-1]-b[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;S=.9*cv+np.eye(len(cv))*(.1*np.trace(cv)/len(cv)+1e-8);w=np.linalg.solve(S,mu);return np.vstack((w,-.5*np.sum(mu*w,0)))
def probs(W,x):return [softmax(aug(x)@w,axis=1)for w in W]
def combine(a,b):return [softmax(.75*np.log(np.maximum(p,1e-300))+.25*np.log(np.maximum(q,1e-300)),axis=1)for p,q in zip(a,b)]
def compose(P,mapping):
 bits=np.column_stack([p.argmax(1)for p in P]);eq=np.all(bits[:,None,:]==mapping[None,:,:],axis=2);assert np.all(eq.sum(1)==1);c=eq.argmax(1);conf=np.prod(np.column_stack([p[np.arange(len(p)),bits[:,j]]for j,p in enumerate(P)]),1);return bits,c,conf

def cut(P,Y,C,known,mapping,permit):
 p,c,conf=compose(P,mapping);kn=np.isin(C,known);uk=~kn;elig=np.isin(c,known)&permit;best=None
 for t in np.r_[-np.inf,np.unique(np.quantile(conf,np.linspace(0,1,101))),np.inf]:
  a=elig&(conf>=t);fa=float(np.mean(a[uk]));good=int(np.sum(a&kn&(c==C)));key=(fa<=.15,good if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t),fa)
 return best[1:]
def measure(P,Y,C,known,mapping,permit,t):
 p,c,conf=compose(P,mapping);kn=np.isin(C,known);uk=~kn;a=np.isin(c,known)&permit&(conf>=t);co=p==Y;correct=co.all(1);return dict(known_n=int(kn.sum()),unknown_n=int(uk.sum()),known_axis_acc=float(co[kn].mean()),unknown_axis_acc=float(co[uk].mean()),known_composition=float(correct[kn].mean()),unknown_composition=float(correct[uk].mean()),unknown_correct_n=int(correct[uk].sum()),unknown_partial_correct=float(np.mean((correct&~a)[uk])),unknown_child_fa=float(np.mean(a[uk])),known_child_exact_accept=float(np.mean((correct&a)[kn])),known_child_wrong=float(np.mean((~correct&a)[kn]))),co

def run(X,Y,C,mapping,split,seed):
 tr,va,B,te,missing=split;x,prepbytes=prep(X,tr);P,Q=bases(x,tr);trans={'raw':None,'pca22':P,'paired22':Q,'comp14':P[:,-14:],'id8':Q[:,-8:],'concat22':np.column_stack((P[:,-14:],Q[:,-8:]))};F={k:x if v is None else x@v for k,v in trans.items()};ret=retrieval(F,C,va,te,X.shape[1],seed+4000);known=np.unique(C[tr]);partial=Y[B].astype(float);partial[np.arange(len(B)),missing]=np.nan;states={};models={};K=[len(np.unique(Y[:,j]))for j in range(3)]
 for name,f in F.items():
  z=f.mean(1);mu=z[tr].mean(0);sd=np.maximum(z[tr].std(0),1e-8);z=(z-mu)/sd;t=time.perf_counter();G=[];b=[];W=[]
  for j,k in enumerate(K):g,h=stat(z[tr],Y[tr,j],k);G.append(g);b.append(h);W.append(lda(g,h))
  fit=time.perf_counter()-t;before=probs(W,z[te]);v0=probs(W,z[va]);t=time.perf_counter();delta=0.;untouched=0
  for j,k in enumerate(K):
   m=np.isfinite(partial[:,j]);
   if not m.any():continue
   other=[(g.tobytes(),v.tobytes(),w.tobytes())for i,(g,v,w)in enumerate(zip(G,b,W))if i!=j];a=aug(z[B[m]]);G[j]+=a.T@a;b[j]+=a.T@np.eye(k)[partial[m,j].astype(int)];W[j]=lda(G[j],b[j]);assert other==[(g.tobytes(),v.tobytes(),w.tobytes())for i,(g,v,w)in enumerate(zip(G,b,W))if i!=j];untouched+=1;rg,rb=stat(np.r_[z[tr],z[B[m]]],np.r_[Y[tr,j],partial[m,j]],k);delta=max(delta,float(np.max(np.abs(W[j]-lda(rg,rb)))))
  update=time.perf_counter()-t;assert delta<1e-8;after=probs(W,z[te]);v1=probs(W,z[va]);size=prepbytes+(0 if trans[name]is None else trans[name].nbytes)+mu.nbytes+sd.nbytes+sum(w.nbytes for w in W);states[name]=(before,after,v0,v1,int(size),sum(g.nbytes for g in G)+sum(v.nbytes for v in b),fit,update,delta)
 # Both chart heads reused; no duplicate model training.
 a=states['comp14'];b=states['id8'];common=prepbytes;dualsize=a[4]+b[4]-common;states['dual_product']=(combine(a[0],b[0]),combine(a[1],b[1]),combine(a[2],b[2]),combine(a[3],b[3]),dualsize,a[5]+b[5],a[6]+b[6],a[7]+b[7],max(a[8],b[8]));states['dual_agreement']=(a[0],a[1],a[2],a[3],dualsize,a[5]+b[5],a[6]+b[6],a[7]+b[7],max(a[8],b[8]))
 for name,(before,after,v0,v1,size,st,fit,upd,delta)in states.items():
  if name=='dual_agreement':
   agree=lambda p,q:np.column_stack([x.argmax(1)==y.argmax(1)for x,y in zip(p,q)]).all(1);pv=agree(a[2],b[2]);p0=agree(a[0],b[0]);p1=agree(a[1],b[1])
  else:pv=np.ones(len(va),bool);p0=p1=np.ones(len(te),bool)
  t,fa=cut(v0,Y[va],C[va],known,mapping,pv);r0,c0=measure(before,Y[te],C[te],known,mapping,p0,t);r1,c1=measure(after,Y[te],C[te],known,mapping,p1,t);anchor=c0&np.isin(C[te],known)[:,None];models[name]=dict(before=r0,after=r1,old_anchor=int(anchor.sum()),old_retained=int(np.sum(anchor&c1)),val_unknown_fa=fa,payload=size,stats_bytes=st,fit_s=fit,update_replay_s=upd,replay_delta=delta)
 return dict(counts=[len(tr),len(va),len(B),len(te)],retrieval=ret,models=models)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args();t=time.perf_counter();X,Y,C,mapping,prov=M.source(a.csv);measured=[]
 for c in range(8):r=run(X,Y,C,mapping,measured_split(C,mapping,c),7100+c);measured.append(r)
 print('measured',{k:sum(r['models'][k]['after']['unknown_correct_n']for r in measured)for k in measured[0]['models']},flush=True);syn=[]
 for seed in (607,613):
  for ent in (False,True):X,Y,C,mapping,sp=synthetic(seed,ent);r=run(X,Y,C,mapping,sp,seed);syn.append(dict(seed=seed,entangled=ent,result=r));print(seed,ent,{k:round(v['after']['unknown_composition'],3)for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(measured_source=prov,measured=measured,synthetic=syn,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
