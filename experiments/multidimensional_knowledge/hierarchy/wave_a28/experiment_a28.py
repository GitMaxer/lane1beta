"""A28 measured repeated-source geometry, no domain/biological inference."""
import argparse,hashlib,importlib.util,json,resource,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import softmax
P=Path(__file__).resolve().parents[1]/'wave_a16'/'experiment_a16.py';assert hashlib.sha256(P.read_bytes()).hexdigest()=='42eb9673032b994bb8db884033eb1e5413e77f56672b8a1524c442cf0527e049';spec=importlib.util.spec_from_file_location('measured_a16',P);M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
SHA='86dc3961c391df56c98d86757f779ae04e19229f12d9835ca084d01de22a10e5';D=77

def source(path):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA;d=pd.read_csv(path);assert d.shape==(1080,82);groups=d.MouseID.str.rsplit('_',n=1).str[0];suffix=d.MouseID.str.rsplit('_',n=1).str[1].astype(int);axes=[sorted(d[c].unique())for c in d.columns[-4:-1]];names=sorted(d['class'].unique());rows=[];Y=[];C=[]
 for _,g in d.groupby(groups,sort=True):
  idx=suffix.loc[g.index].to_numpy();assert np.array_equal(np.sort(idx),np.arange(1,16));g=g.iloc[np.argsort(idx)];assert g.iloc[:,-4:].nunique().eq(1).all();a=g.iloc[0,-4:];rows.append(g.iloc[:,1:-4].to_numpy(float));Y.append([axes[j].index(a.iloc[j])for j in range(3)]);C.append(names.index(a.iloc[3]))
 X=np.stack(rows);Y=np.array(Y);C=np.array(C);mapping=np.stack([Y[C==c][0]for c in range(8)]);assert X.shape==(72,15,77)and all(np.all(Y[C==c]==mapping[c])for c in range(8));return X,Y,C,mapping,dict(sha256=SHA,entities=72,views=15,features=77,missing_view_values=int(np.isnan(X).sum()))

def split(C,mapping,c):
 rng=np.random.default_rng(461+2*c+5001);uval=int(np.flatnonzero(np.all(mapping==1-mapping[c],axis=1))[0]);tr=[];va=[];te=[]
 for k in range(8):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:4]);va.extend(q[4:6]);te.extend(q[6:])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));B=q[:2];te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,B,te]))==len(C);return tr,va,B,te,uval

def preprocess(X,tr):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(X[tr].reshape(-1,D),axis=0)
 med=np.where(np.isfinite(med),med,0);a=np.where(np.isfinite(X),X,med);mu=a[tr].reshape(-1,D).mean(0);sd=np.maximum(a[tr].reshape(-1,D).std(0),1e-8);return (a-mu)/sd,int(med.nbytes+mu.nbytes+sd.nbytes)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def rff(x,W,sigma):q=unit(x)@W*sigma;return np.concatenate((np.cos(q),np.sin(q)),axis=-1)/np.sqrt(W.shape[1])

def bases(x,y,tr):
 z=x[tr].reshape(-1,D);s=z-z.mean(0);_,U=np.linalg.eigh(s.T@s);P=U[:,-16:];P19=U[:,-19:];m=x[tr].mean(1);w=(x[tr]-m[:,None,:]).reshape(-1,D);sw=w.T@w/len(w);sb=(m-m.mean(0)).T@(m-m.mean(0))/len(m);S=.8*sw+np.eye(D)*(.2*np.trace(sw)/D+1e-8);_,q=eigh(sb,S);Q=q[:,-16:];Qorth=np.linalg.qr(Q)[0];rr=[]
 for j in range(3):
  z=m[y[tr,j]==1].mean(0)-m[y[tr,j]==0].mean(0);z-=P@(P.T@z);z/=max(np.linalg.norm(z),1e-12);rr.append(z)
 T=np.column_stack([P]+[np.sqrt(.5)*v for v in rr]);return P,P19,Q,Qorth,T,dict(within_trace=float(np.trace(sw)),between_trace=float(np.trace(sb)),between_rank=int(np.linalg.matrix_rank(sb)),within_rank=int(np.linalg.matrix_rank(sw)))

def geometry(raw,encoded,Y):
 n=len(raw);g=unit(raw[:,0]);q=unit(raw[:,1:].reshape(-1,D));h=unit(encoded[:,0]);v=unit(encoded[:,1:].reshape(-1,encoded.shape[-1]));truth=np.repeat(np.arange(n),14);rm=q@g.T;em=v@h.T;idx=np.arange(len(q));r=rm[idx,truth];e=em[idx,truth];near=(r>=.7)&(r<=.9);k=min(5,n);ri=np.argpartition(rm,-k,axis=1)[:,-k:];ei=np.argpartition(em,-k,axis=1)[:,-k:];overlap=np.mean([len(set(a)&set(b))/k for a,b in zip(ri,ei)]);diff=truth[:,None]!=np.arange(n)[None,:];same_axes=(Y[truth,None,:]==Y[None,:,:]).sum(2);contrast=[]
 for j in range(4):
  m=diff&(same_axes==j);contrast.append(dict(same_axes=j,n=int(m.sum()),raw_mean=float(rm[m].mean())if m.any()else None,encoded_mean=float(em[m].mean())if m.any()else None))
 return dict(same_source_n=len(q),same_source_raw_cos=float(r.mean()),same_source_encoded_cos=float(e.mean()),same_source_cos_mae=float(np.mean(np.abs(r-e))),near_n=int(near.sum()),near_raw_mean=float(r[near].mean())if near.any()else None,near_encoded_mean=float(e[near].mean())if near.any()else None,raw_source_top1=float(np.mean(rm.argmax(1)==truth)),encoded_source_top1=float(np.mean(em.argmax(1)==truth)),raw_top5_overlap=float(overlap),cross_source_raw=float(rm[diff].mean()),cross_source_encoded=float(em[diff].mean()),cross_source_contrast=contrast)

def aug(x):return np.column_stack((x,np.ones(len(x))))
def stats(x,y):a=aug(x);return a.T@a,a.T@np.eye(2)[y.astype(int)]
def lda(g,b):
 n=b[-1];assert np.all(n>0);mu=b[:-1]/n;cv=(g[:-1,:-1]-b[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;S=.9*cv+np.eye(len(cv))*(.1*np.trace(cv)/len(cv)+1e-8);w=np.linalg.solve(S,mu);return np.vstack((w,-.5*np.sum(mu*w,0)))
def compose(W,x,idx,mapping):
 p=[softmax(aug(x[:,i])@w,axis=1)[:,1]for i,w in zip(idx,W)];return M.axes_scores(np.column_stack(p),mapping)

def run(X,Y,C,mapping,c):
 tr,va,B,te,uval=split(C,mapping,c);x,prep=preprocess(X,tr);P,P19,Q,Qorth,T,cov=bases(x,Y,tr);rng=np.random.default_rng(11003+c);omega=rng.normal(size=(D,16));enc={'raw':(lambda z:z,0,None),'highfreq':(lambda z:rff(z,omega,12),omega.nbytes,None),'lowfreq':(lambda z:rff(z,omega,1),omega.nbytes,None),'pca16':(lambda z:z@P,P.nbytes,None),'pca19':(lambda z:z@P19,P19.nbytes,None),'paired_whitened':(lambda z:z@Q,Q.nbytes,None),'paired_orthogonal':(lambda z:z@Qorth,Qorth.nbytes,None),'typed_sparse':(lambda z:z@T,T.nbytes,[np.r_[np.arange(16),16+j]for j in range(3)]),'typed_global':(lambda z:z@T,T.nbytes,None)};models={};known=np.unique(C[tr]);missing=c%3;obs=[j for j in range(3)if j!=missing];partial=np.full((2,3),np.nan);partial[:,obs]=Y[np.ix_(B,obs)]
 for name,(f,n,idx)in enc.items():
  t=time.perf_counter();q=f(x);encode=time.perf_counter()-t;geo=geometry(x[te],q[te],Y[te]);z=q.mean(1);mu=z[tr].mean(0);sd=np.maximum(z[tr].std(0),1e-8);z=(z-mu)/sd;indices=[np.arange(z.shape[1])for _ in range(3)]if idx is None else idx;G=[];b=[];W=[];t=time.perf_counter()
  for j,i in enumerate(indices):g,h=stats(z[tr][:,i],Y[tr,j]);G.append(g);b.append(h);W.append(lda(g,h))
  fit=time.perf_counter()-t;v=compose(W,z[va],indices,mapping);cut,fa=M.cut(v,C[va],known);before=compose(W,z[te],indices,mapping);old=M.measure(before,Y[te],C[te],known,cut);a=(before[0]==Y[te])&np.isin(C[te],known)[:,None];missing_w=W[missing].copy();t=time.perf_counter();delta=0.
  for j in obs:
   i=indices[j];zz=aug(z[B][:,i]);G[j]+=zz.T@zz;b[j]+=zz.T@np.eye(2)[partial[:,j].astype(int)];W[j]=lda(G[j],b[j]);rg,rb=stats(np.r_[z[tr][:,i],z[B][:,i]],np.r_[Y[tr,j],partial[:,j]],);delta=max(delta,float(np.max(np.abs(W[j]-lda(rg,rb)))))
  update=time.perf_counter()-t;assert np.array_equal(missing_w,W[missing])and delta<1e-8;after=compose(W,z[te],indices,mapping);new=M.measure(after,Y[te],C[te],known,cut);models[name]=dict(geometry=geo,before=old,after=new,old_anchor=int(a.sum()),old_retained=int(np.sum(a&(after[0]==Y[te]))),replay_delta=delta,missing_exact=True,val_unknown_FA=fa,encode_s=encode,fit_s=fit,update_replay_s=update,payload=int(prep+n+mu.nbytes+sd.nbytes+sum(w.nbytes for w in W)),stats_bytes=sum(g.nbytes for g in G)+sum(v.nbytes for v in b))
 return dict(combo=c,val_combo=uval,counts=[len(tr),len(va),len(B),len(te)],covariance=cov,models=models)
def main():
 p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();X,Y,C,mapping,prov=source(a.csv);rows=[]
 for c in range(8):
  r=run(X,Y,C,mapping,c);rows.append(r);print(c,{k:(round(v['geometry']['encoded_source_top1'],3),v['after']['unknown_axes_correct'])for k,v in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
