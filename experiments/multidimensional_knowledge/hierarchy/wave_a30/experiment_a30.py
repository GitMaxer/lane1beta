"""Private CIFAR100 measured coarse/fine partial knowledge; aggregate only."""
import argparse,hashlib,json,resource,tarfile,time,warnings
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
MD5='03b5dce01913d631647c71ecec9e9cb8'; SHA='58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec'
def features(z):
 x=z.reshape(-1,3,32,32).astype(np.float32)/255
 pool=x.reshape(-1,3,8,4,8,4).mean((3,5)).reshape(len(x),-1)
 grey=x.mean(1);gx=np.abs(np.diff(grey,axis=2,append=grey[:,:,-1:]));gy=np.abs(np.diff(grey,axis=1,append=grey[:,-1:]))
 grad=[g.reshape(-1,4,8,4,8).mean((2,4)).reshape(len(x),-1)for g in (gx,gy)]
 hist=np.stack([(np.floor(x[:,j]*8).clip(0,7)==k).mean((1,2))for j in range(3)for k in range(8)],1)
 return np.column_stack([pool,*grad,hist]).astype(np.float32)
def source(path):
 h=hashlib.sha256();m=hashlib.md5()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b);m.update(b)
 assert h.hexdigest()==SHA and m.hexdigest()==MD5
 rows={}
 with tarfile.open(path,'r|gz')as t:
  for x in t:
   if x.name not in ['cifar-100-binary/train.bin','cifar-100-binary/test.bin']:continue
   tag=x.name.split('/')[-1].split('.')[0];N=50000 if tag=='train'else 10000;assert x.isfile()and x.size==N*3074 and tag not in rows
   f=t.extractfile(x);out=[];ys=[]
   for off in range(0,N,256):
    n=min(256,N-off);a=np.frombuffer(f.read(n*3074),np.uint8).reshape(n,3074);out.append(features(a[:,2:]));ys.append(a[:,:2].copy())
   rows[tag]=(np.concatenate(out),np.concatenate(ys))
 assert set(rows)=={'train','test'};return rows
def split(Y,Z,seed):
 rng=np.random.default_rng(seed);mapping=np.array([np.unique(Y[Y[:,1]==c,0]).item()for c in range(100)]);assert np.array_equal(mapping[Z[:,1]],Z[:,0]);pg=rng.permutation(20);known=pg[:16];vpar=pg[16:18];tpar=pg[18:];kl=[];vl=[];tl=[]
 for p in known:
  leaves=rng.permutation(np.flatnonzero(mapping==p));kl.extend(leaves[:3]);vl.append(leaves[3]);tl.append(leaves[4])
 tr=[];val=[];B=[];te=[]
 for c in range(100):
  a=rng.permutation(np.flatnonzero(Y[:,1]==c));b=rng.permutation(np.flatnonzero(Z[:,1]==c))
  if c in kl:tr.extend(a[:96]);val.extend(a[96:128]);te.extend(b[:64])
  elif c in vl or mapping[c]in vpar:val.extend(a[:32])
  elif c in tl:B.extend(a[:32]);te.extend(b[:64])
  elif mapping[c]in tpar:te.extend(b[:64])
 assert len(set(tr+val+B))==len(tr)+len(val)+len(B)
 return tuple(np.array(z)for z in (tr,val,B,te,sorted(known),sorted(kl),sorted(vl),sorted(tl))),mapping
def basis(X,Y):
 mean=X.mean(0);sd=X.std(0).clip(1e-5);z=(X-mean)/sd;_,V=np.linalg.eigh(z.T@z);V=V[:,::-1];shared=V[:,:32];r=z-(z@shared)@shared.T
 P=np.array([r[Y[:,0]==c].mean(0)for c in np.unique(Y[:,0])]);F=np.array([r[Y[:,1]==c].mean(0)-r[Y[:,0]==Y[Y[:,1]==c,0][0]].mean(0)for c in np.unique(Y[:,1])]);
 def typed(A):
  _,_,vt=np.linalg.svd(A,full_matrices=False);m=min(16,int(np.linalg.matrix_rank(A)));u=vt[:m].T
  # parent centroids have rank at most 15; complete residual basis deterministically.
  q=np.linalg.qr(np.column_stack([shared,u,V[:,32:]]))[0][:,:48];return q
 return mean,sd,V[:,:64],typed(P),typed(F)
def add(x):return np.column_stack([x,np.ones(len(x))])
def stats(x,y,K):
 a=add(x);return a.T@a,a.T@np.eye(K)[y]
def fitld(g,b):
 n=b[-1];assert np.all(n>0);mu=b[:-1]/n;cv=(g[:-1,:-1]-b[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;C=.9*cv+np.eye(len(cv))*(.1*np.trace(cv)/len(cv)+1e-8);w=np.linalg.solve(C,mu);return np.vstack([w,-.5*np.sum(mu*w,0)])
def score(w,x):return softmax(add(x)@w,axis=1)
def logfit(x,y):
 with warnings.catch_warnings(record=True)as ws:
  warnings.simplefilter('always',ConvergenceWarning);m=LogisticRegression(C=1,class_weight='balanced',max_iter=1500,tol=1e-6).fit(x,y)
 return m,sum(issubclass(w.category,ConvergenceWarning)for w in ws)
def cuts(p,f,py,fy,groups,leaves,mapping,conditional=False):
 pi=p.argmax(1);pred=groups[pi];pc=p.max(1);f=f.copy()
 if conditional:
  f[mapping[leaves][None,:]!=pred[:,None]]=0;f/=f.sum(1,keepdims=True)
 fi=f.argmax(1);fc=f.max(1);fo=~np.isin(fy,leaves)&np.isin(py,groups);po=~np.isin(py,groups)
 def cut(v):
  assert len(v)>0;return float(np.nextafter(np.sort(v)[max(0,int(np.ceil(.9*len(v)))-1)],np.inf))
 return cut(pc[po]),cut(fc[fo])
def measure(p,f,py,fy,groups,leaves,mapping,cut,conditional=False):
 parent=groups[p.argmax(1)];pc=p.max(1);f=f.copy()
 if conditional:
  f[mapping[leaves][None,:]!=parent[:,None]]=0;f/=f.sum(1,keepdims=True)
 leaf=leaves[f.argmax(1)];ac=pc>=cut[0];af=ac&(f.max(1)>=cut[1])&(mapping[leaf]==parent);known=np.isin(fy,leaves);unknown=~known&np.isin(py,groups);out=~np.isin(py,groups);pp=parent==py;ff=leaf==fy
 d=dict(n_known=int(known.sum()),n_unknown_leaf=int(unknown.sum()),n_unknown_parent=int(out.sum()),known_parent_correct=int((known&pp).sum()),known_leaf_correct=int((known&ff).sum()),known_parent_accept_correct=int((known&pp&ac).sum()),known_leaf_accept_correct=int((known&ff&af).sum()),known_leaf_accept=int((known&af).sum()),unknown_leaf_parent_correct=int((unknown&pp).sum()),partial_correct=int((unknown&pp&ac&~af).sum()),unknown_leaf_false_accept=int((unknown&af).sum()),unknown_parent_false_accept=int((out&ac).sum()),unknown_parent_leaf_false_accept=int((out&af).sum()))
 return d,leaf,parent
def run(X,Y,T,Z,seed):
 (tr,val,B,te,groups,leaves,vl,tl),mapping=split(Y,Z,seed);tm=time.perf_counter();mean,sd,V,P,F=basis(X[tr].astype(float),Y[tr]);train=(X[tr]-mean)/sd;valid=(X[val]-mean)/sd;new=(X[B]-mean)/sd;test=(T[te]-mean)/sd;geo=time.perf_counter()-tm;yp=np.searchsorted(groups,Y[tr,0]);yf=np.searchsorted(leaves,Y[tr,1]);yb=np.searchsorted(groups,Y[B,0]);assert np.array_equal(groups[yb],Y[B,0]);M=np.eye(len(groups))[np.searchsorted(groups,mapping[leaves])];models={};receipts={};times={};thresholds={}
 def record(name,pv,fv,pt,ft,pt2,ft2,conditional=False):
  cut=cuts(pv,fv,Y[val,0],Y[val,1],groups,leaves,mapping,conditional);thresholds[name]=cut
  a,leaf,parent=measure(pt,ft,Z[te,0],Z[te,1],groups,leaves,mapping,cut,conditional);b,leaf2,parent2=measure(pt2,ft2,Z[te,0],Z[te,1],groups,leaves,mapping,cut,conditional);mask=np.isin(Z[te,1],leaves);old=mask&(leaf==Z[te,1]);b['old_leaf_anchor']=int(old.sum());b['old_leaf_retained']=int((old&(leaf2==Z[te,1])).sum());models[name]={'before':a,'after':b};return a,b
 for name,A,C in [('lda_shared48',V[:,:48],V[:,:48]),('lda_shared64',V,V),('lda_typed48',P,F)]:
  x=train@A;f=train@C;v=valid@A;fv=valid@C;b=new@A;t=test@A;tf=test@C;t0=time.perf_counter();G,g=stats(x,yp,len(groups));H,h=stats(f,yf,len(leaves));wp=fitld(G,g);wf=fitld(H,h);fit=time.perf_counter()-t0;t0=time.perf_counter();dG,dg=stats(b,yb,len(groups));G2=G+dG;g2=g+dg;wp2=fitld(G2,g2);partial=time.perf_counter()-t0
  rb,rc=stats(np.r_[x,b],np.r_[yp,yb],len(groups));rp=fitld(rb,rc);delta=float(np.max(np.abs(wp2-rp)));bad=yb.copy();bad[0]=(bad[0]+1)%len(groups);_,bg=stats(b,bad,len(groups));correct=g+bg+np.outer(add(b[:1])[0],np.eye(len(groups))[yb[0]]-np.eye(len(groups))[bad[0]]);rev=float(np.max(np.abs(fitld(G2,correct)-wp2)));assert max(delta,rev)<1e-8
  pt=score(wp,t);ft=score(wf,tf);pt2=score(wp2,t);f2=score(wf,tf);assert np.array_equal(ft,f2);pv=score(wp,v);fval=score(wf,fv);record(name,pv,fval,pt,ft,pt2,f2);record(name+'_conditional',pv,fval,pt,ft,pt2,f2,True)
  basis_bytes=A.nbytes+(0 if A is C or np.array_equal(A,C)else C.nbytes);receipts[name]=dict(replay_delta=delta,correction_delta=rev,untouched_fine_score_exact=True,stats_bytes=sum(a.nbytes for a in (G,g,H,h)),basis_bytes=basis_bytes,inference_bytes=basis_bytes+mean.nbytes+sd.nbytes+wp.nbytes+wf.nbytes);times[name]=dict(fit=fit,partial=partial)
 # strong flat and direct/coarse classifiers, same shared64 geometry
 x=train@V;v=valid@V;t=test@V;b=new@V;t0=time.perf_counter();ml,w1=logfit(x,yf);mp,w2=logfit(x,yp);fit=time.perf_counter()-t0;t0=time.perf_counter();mp2,w3=logfit(np.r_[x,b],np.r_[yp,yb]);partial=time.perf_counter()-t0;fv=ml.predict_proba(v);ft=ml.predict_proba(t);pv=mp.predict_proba(v);pt=mp.predict_proba(t);pt2=mp2.predict_proba(t);record('flat_logistic',fv@M,fv,ft@M,ft,ft@M,ft);record('direct_logistic',pv,fv,pt,ft,pt2,ft);record('conditional_logistic',pv,fv,pt,ft,pt2,ft,True)
 receipts['logistic']=dict(warnings=int(w1+w2+w3),max_iterations=max(int(m.n_iter_.max())for m in (ml,mp,mp2)),inference_bytes=V.nbytes+mean.nbytes+sd.nbytes+sum(m.coef_.nbytes+m.intercept_.nbytes for m in (ml,mp)),fine_score_exact=True);times['logistic']=dict(fit=fit,partial=partial);return dict(seed=seed,counts=[len(tr),len(val),len(B),len(te)],geometry_seconds=geo,models=models,receipts=receipts,times=times,thresholds=thresholds)
def main():
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();s=source(a.source);X,Y=s['train'];T,Z=s['test'];rows=[]
 for seed in (619,631):
  r=run(X,Y,T,Z,seed);rows.append(r);print(seed,{m:(x['before']['partial_correct'],x['after']['partial_correct'],x['after']['unknown_leaf_false_accept'])for m,x in r['models'].items()},flush=True)
 a.out.write_text(json.dumps(dict(source_sha=SHA,rows=rows,runtime_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
