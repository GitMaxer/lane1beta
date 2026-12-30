"""A17 abstract compositional partial-label transfer, measured source; aggregate-only."""
import argparse,hashlib,io,json,resource,time,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
SHA='813ebb7d00ed9172114b68d27ab3213170d6c220b8b23907dce91e9838cd48ab';CSV='d79afe6494903b988de68d4a8ab133167151a1bb620ba413e5cefd15003d07b3';K=(6,3)

def source(path):
 if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('archive mismatch')
 with zipfile.ZipFile(path) as f:
  assert f.namelist()==['gsalc.csv'] and f.getinfo('gsalc.csv').file_size==5222034;b=f.read('gsalc.csv')
 if hashlib.sha256(b).hexdigest()!=CSV:raise ValueError('CSV source mismatch')
 d=pd.read_csv(io.BytesIO(b),header=None);assert d.shape==(90,9002);Y=np.column_stack([pd.factorize(d.iloc[:,j],sort=True)[0]for j in range(2)]);raw=d.iloc[:,2:].to_numpy(dtype=float);assert np.isfinite(raw).all()and len(np.unique(raw,axis=0))==90;z=raw.reshape(90,10,900);m=np.mean(z,axis=2);std=np.std(z,axis=2);q=np.quantile(z,[.25,.5,.75],axis=2);X=np.concatenate((m,std,q[0],q[1],q[2],np.ptp(z,axis=2)),axis=1);assert X.shape==(90,60);C=Y[:,0]*3+Y[:,1];assert np.array_equal(np.bincount(C),np.full(18,5));return X,Y,C,dict(archive_sha=SHA,csv_sha=CSV,entities=90,raw_features=9000,generic_summary_features=60,axis_cardinality=list(K),samples_per_product=5,exact_duplicate_rows=0)

def split(C,c):
 rng=np.random.default_rng(467+2*c);uval=((c//3+1)%6)*3+(c%3+1)%3;tr=[];va=[];te=[]
 for k in range(18):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:3]);va.append(q[3]);te.append(q[4])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));B=q[:2];te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,B,te]))==len(C);assert not set(C[tr])&{c,uval};return tr,va,B,te,uval

def preprocess(X,tr):
 mu=X[tr].mean(axis=0);std=X[tr].std(axis=0);std=np.where(std>1e-12,std,1);return (X-mu)/std,int(mu.nbytes+std.nbytes)

def compose(probs):
 bits=np.column_stack([p.argmax(axis=1)for p in probs]);child=bits[:,0]*3+bits[:,1];conf=probs[0][np.arange(len(bits)),bits[:,0]]*probs[1][np.arange(len(bits)),bits[:,1]];return bits,child,child,conf

def flat_scores(model,x):
 raw=model.decision_function(x);p=softmax(raw,axis=1);cl=model.classes_;probs=[np.column_stack([p[:,cl//3==k].sum(axis=1)for k in range(6)]),np.column_stack([p[:,cl%3==k].sum(axis=1)for k in range(3)])];bits,comp,_,_=compose(probs);j=p.argmax(axis=1);return bits,comp,cl[j],p[np.arange(len(x)),j]

def calibrate(scores,C,known):
 bits,comp,child,conf=scores;eligible=np.isin(child,known)&(child==comp);kn=np.isin(C,known);uk=~kn;best=None
 for t in np.r_[-np.inf,np.unique(conf),np.inf]:
  a=eligible&(conf>=t);fa=float(np.mean(a[uk]));correct=int(np.sum(a&kn&(child==C)));key=(fa<=.15,correct if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t),fa)
 return best[1:]

def measure(scores,Y,C,known,threshold):
 bits,comp,child,conf=scores;kn=np.isin(C,known);uk=~kn;accept=np.isin(child,known)&(child==comp)&(conf>=threshold);corr=(bits==Y);allcorr=corr.all(axis=1);assert not np.any(accept&~np.isin(child,known));return dict(known_n=int(kn.sum()),unknown_n=int(uk.sum()),known_axis_accuracy=float(corr[kn].mean()),unknown_axis_accuracy=float(corr[uk].mean()),known_axes_correct=int(allcorr[kn].sum()),unknown_axes_correct=int(allcorr[uk].sum()),known_composition_accuracy=float(np.mean(comp[kn]==C[kn])),unknown_composition_accuracy=float(np.mean(comp[uk]==C[uk])),known_child_exact_accepted=float(np.mean((accept&(child==C))[kn])),known_child_wrong=float(np.mean((accept&(child!=C))[kn])),unknown_child_false_accept=float(np.mean(accept[uk])),unknown_partial_correct=float(np.mean((allcorr&~accept)[uk])),unknown_partial_correct_n=int(np.sum((allcorr&~accept)[uk])),per_axis_known_accuracy=corr[kn].mean(axis=0).tolist(),per_axis_unknown_accuracy=corr[uk].mean(axis=0).tolist())

def augment(x):return np.column_stack((x,np.ones(len(x))))
def reg(n):r=np.eye(n);r[-1,-1]=0;return r

def onehot(y,k):return np.eye(k)[y.astype(int)]

def ridge_fit(X,Y):
 a=augment(X);S=a.T@a;G=[S.copy(),S.copy()];b=[a.T@onehot(Y[:,j],K[j])for j in range(2)];W=[np.linalg.solve(G[j]+reg(S.shape[0]),b[j])for j in range(2)];return G,b,W

def ridge_add(G,b,W,X,Y,observed):
 a=augment(X);ng=[z.copy()for z in G];nb=[z.copy()for z in b];nw=[z.copy()for z in W]
 if observed not in (0,1)or np.isfinite(Y[:,1-observed]).any():raise ValueError('unexpected missing-axis metadata')
 ng[observed]+=a.T@a;nb[observed]+=a.T@onehot(Y[:,observed],K[observed]);nw[observed]=np.linalg.solve(ng[observed]+reg(a.shape[1]),nb[observed]);return ng,nb,nw

def ridge_replay(X,Y,B,V,obs):
 _,_,W=ridge_fit(X,Y);a=augment(np.r_[X,B]);v=np.r_[Y[:,obs],V[:,obs]];W[obs]=np.linalg.solve(a.T@a+reg(a.shape[1]),a.T@onehot(v,K[obs]));return W

def revise(G,b,W,x,obs,old,new):
 ng=[z.copy()for z in G];nb=[z.copy()for z in b];nw=[z.copy()for z in W];a=augment(x.reshape(1,-1))[0];nb[obs]+=np.outer(a,onehot(np.array([new]),K[obs])[0]-onehot(np.array([old]),K[obs])[0]);nw[obs]=np.linalg.solve(ng[obs]+reg(a.shape[0]),nb[obs]);return ng,nb,nw

def ridge_scores(W,x):return compose([softmax(augment(x)@w,axis=1)for w in W])
def logistic_scores(ms,x):return compose([m.predict_proba(x)for m in ms])
def logistic_fit(x,y):return LogisticRegression(C=1,class_weight='balanced',max_iter=1000).fit(x,y)
def size_logistic(ms):return sum(m.coef_.nbytes+m.intercept_.nbytes+m.classes_.nbytes for m in ms)

def run(X,Y,C,c):
 tr,va,B,te,uval=split(C,c);x,prep=preprocess(X,tr);known=np.unique(C[tr]);result={};states={};
 for name,m in [('flat_logistic',LogisticRegression(C=1,class_weight='balanced',max_iter=1000)),('flat_rbf',SVC(C=10,gamma='scale',class_weight='balanced',decision_function_shape='ovr'))]:
  t=time.perf_counter();m.fit(x[tr],C[tr]);fit=time.perf_counter()-t;v=flat_scores(m,x[va]);cut,fa=calibrate(v,C[va],known);z=flat_scores(m,x[te]);size=prep+sum(getattr(m,k,np.empty(0)).nbytes for k in ('coef_','intercept_','classes_','support_vectors_','dual_coef_','n_support_','support_'));result[name]=measure(z,Y[te],C[te],known,cut)|dict(val_unknown_fa=fa,fit_s=fit,payload=int(size));states[name]=z
 t=time.perf_counter();ms=[logistic_fit(x[tr],Y[tr,j])for j in range(2)];fit=time.perf_counter()-t;v=logistic_scores(ms,x[va]);lc,fa=calibrate(v,C[va],known);z=logistic_scores(ms,x[te]);result['logistic_before']=measure(z,Y[te],C[te],known,lc)|dict(val_unknown_fa=fa,fit_s=fit,payload=int(prep+size_logistic(ms)));states['logistic_before']=z
 t=time.perf_counter();G,b,W=ridge_fit(x[tr],Y[tr]);fit=time.perf_counter()-t;v=ridge_scores(W,x[va]);cut,fa=calibrate(v,C[va],known);z=ridge_scores(W,x[te]);size=prep+sum(w.nbytes for w in W);stats=sum(w.nbytes for w in G+b);result['ridge_before']=measure(z,Y[te],C[te],known,cut)|dict(val_unknown_fa=fa,fit_s=fit,payload=int(size),learning_stats=int(stats));states['ridge_before']=z
 obs=c%2;missing=1-obs;partial=np.full((2,2),np.nan);partial[:,obs]=Y[B,obs];t=time.perf_counter();ng,nb,nw=ridge_add(G,b,W,x[B],partial,obs);update=time.perf_counter()-t;t=time.perf_counter();rw=ridge_replay(x[tr],Y[tr],x[B],partial,obs);replay=time.perf_counter()-t;diff=max(float(np.max(np.abs(a-b)))for a,b in zip(nw,rw));assert diff<1e-10 and np.array_equal(nw[missing],W[missing])and np.array_equal(ng[missing],G[missing])and np.array_equal(nb[missing],b[missing]);
 # Strong refit exactly the same observed axis labels; unobserved model held unchanged.
 t=time.perf_counter();newms=list(ms);newms[obs]=logistic_fit(np.r_[x[tr],x[B]],np.r_[Y[tr,obs],partial[:,obs].astype(int)]);log_refit=time.perf_counter()-t;assert newms[missing] is ms[missing];z=logistic_scores(newms,x[te]);result['logistic_partial']=measure(z,Y[te],C[te],known,lc)|dict(payload=int(prep+size_logistic(newms)));states['logistic_partial']=z
 wrong=partial.copy();correct=int(partial[0,obs]);bad=(correct+1)%K[obs];wrong[0,obs]=bad;wg,wb,ww=ridge_add(G,b,W,x[B],wrong,obs);t=time.perf_counter();cg,cb,cw=revise(wg,wb,ww,x[B[0]],obs,bad,correct);revision_s=time.perf_counter()-t;rev_diff=max(float(np.max(np.abs(a-b)))for a,b in zip(cw,nw));assert rev_diff<1e-10 and all(np.array_equal(a,b)for a,b in zip(cg,wg))and np.array_equal(cw[missing],W[missing]);assert max(float(np.max(np.abs(a-b)))for a,b in zip(cb,nb))<1e-10
 for key,weights in [('ridge_partial',nw),('ridge_wrong',ww),('ridge_corrected',cw)]:
  z=ridge_scores(weights,x[te]);result[key]=measure(z,Y[te],C[te],known,cut)|dict(payload=int(size),learning_stats=int(stats));states[key]=z
 anchor=(states['ridge_before'][0]==Y[te])&np.isin(C[te],known)[:,None];la=(states['logistic_before'][0]==Y[te])&np.isin(C[te],known)[:,None]
 for key,z in states.items():result[key]['ridge_old_anchor']=int(anchor.sum());result[key]['ridge_old_retained']=int(np.sum(anchor&(z[0]==Y[te])));result[key]['logistic_old_anchor']=int(la.sum());result[key]['logistic_old_retained']=int(np.sum(la&(z[0]==Y[te])))
 return dict(test_combo=c,val_combo=uval,counts=[len(tr),len(va),len(B),len(te)],observed_axis=obs,missing_axis=missing,missing_exact=True,revision_gram_exact=True,replay_max_diff=diff,revision_max_diff=rev_diff,incremental_s=update,full_replay_s=replay,revision_s=revision_s,logistic_refit_s=log_refit,models=result)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();X,Y,C,prov=source(a.archive);rows=[]
 for c in range(18):
  r=run(X,Y,C,c);rows.append(r);print(c,{k:(round(v['known_composition_accuracy'],3),round(v['unknown_composition_accuracy'],3))for k,v in r['models'].items()},flush=True)
 a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
