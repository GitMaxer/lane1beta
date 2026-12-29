"""A16 real, entity-disjoint compositional hierarchy; aggregate outputs only."""
import argparse,hashlib,json,resource,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax,expit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
SHA='86dc3961c391df56c98d86757f779ae04e19229f12d9835ca084d01de22a10e5';D=77

def source(path):
 if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('source pin mismatch')
 d=pd.read_csv(path);assert d.shape==(1080,82)and list(d.columns[-4:])==['Genotype','Treatment','Behavior','class'];groups=d.MouseID.str.rsplit('_',n=1).str[0];assert groups.nunique()==72 and np.all(groups.value_counts().values==15)
 rows=[];labels=[];children=[];axes=[sorted(d[c].unique())for c in d.columns[-4:-1]];names=sorted(d['class'].unique())
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  for _,g in d.groupby(groups,sort=True):
   assert g.iloc[:,-4:].nunique().eq(1).all();a=g.iloc[0,-4:];rows.append(np.nanmedian(g.iloc[:,1:-4].to_numpy(dtype=float),axis=0));labels.append([axes[j].index(a.iloc[j])for j in range(3)]);children.append(names.index(a.iloc[3]))
 X=np.stack(rows);Y=np.array(labels,int);C=np.array(children,int);mapping=np.stack([Y[C==c][0]for c in range(8)]);assert all(np.all(Y[C==c]==mapping[c])for c in range(8))and len(np.unique(mapping,axis=0))==8
 return X,Y,C,mapping,dict(sha256=SHA,raw_rows=len(d),entities=len(X),features=X.shape[1],class_counts=np.bincount(C).tolist(),entity_feature_missing=int(np.isnan(X).sum()))

def split(C,mapping,c):
 rng=np.random.default_rng(461+2*c);uval=int(np.flatnonzero(np.all(mapping==1-mapping[c],axis=1))[0]);tr=[];va=[];te=[]
 for k in range(8):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:4]);va.extend(q[4:6]);te.extend(q[6:])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));B=q[:2];te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,B,te]))==len(C);assert not set(C[tr])&{c,uval};return tr,va,B,te,uval

def preprocess(X,tr):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(X[tr],axis=0)
 med=np.where(np.isfinite(med),med,0);a=np.where(np.isfinite(X),X,med);mu=a[tr].mean(axis=0);std=a[tr].std(axis=0);std=np.where(std>1e-12,std,1);z=(a-mu)/std;return z,int(med.nbytes+mu.nbytes+std.nbytes)

def composition(prob,mapping):
 bits=(prob>=.5).astype(int);eq=np.all(bits[:,None,:]==mapping[None,:,:],axis=2);assert np.all(eq.sum(axis=1)==1);child=np.argmax(eq,axis=1);conf=np.prod(np.where(bits==1,prob,1-prob),axis=1);return bits,child,conf

def flat_scores(model,x,mapping):
 raw=model.decision_function(x);p=softmax(raw,axis=1);bits=p@mapping[model.classes_];coarse,comp,_=composition(bits,mapping);j=p.argmax(axis=1);child=model.classes_[j];conf=p[np.arange(len(x)),j];return coarse,comp,child,conf

def axes_scores(prob,mapping):
 bits,child,conf=composition(prob,mapping);return bits,child,child,conf

def cut(scores,C,known):
 bits,comp,child,conf=scores;eligible=np.isin(child,known)&(child==comp);kn=np.isin(C,known);uk=~kn;best=None
 for t in np.r_[-np.inf,np.unique(conf),np.inf]:
  a=eligible&(conf>=t);fa=float(np.mean(a[uk]));correct=int(np.sum(a&kn&(child==C)));key=(fa<=.15,correct if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t),fa)
 return best[1:]

def measure(scores,Y,C,known,threshold):
 bits,comp,child,conf=scores;kn=np.isin(C,known);uk=~kn;accept=np.isin(child,known)&(child==comp)&(conf>=threshold);corr=(bits==Y);allcorr=corr.all(axis=1);assert not np.any(accept&~np.isin(child,known));return dict(known_n=int(kn.sum()),unknown_n=int(uk.sum()),known_axis_accuracy=float(corr[kn].mean()),unknown_axis_accuracy=float(corr[uk].mean()),known_axes_correct=int(allcorr[kn].sum()),unknown_axes_correct=int(allcorr[uk].sum()),known_composition_accuracy=float(np.mean(comp[kn]==C[kn])),unknown_composition_accuracy=float(np.mean(comp[uk]==C[uk])),known_child_exact_accepted=float(np.mean((accept&(child==C))[kn])),known_child_accept=float(np.mean(accept[kn])),known_child_wrong=float(np.mean((accept&(child!=C))[kn])),unknown_child_false_accept=float(np.mean(accept[uk])),unknown_partial_correct=float(np.mean((allcorr&~accept)[uk])),unknown_partial_correct_n=int(np.sum((allcorr&~accept)[uk])),unknown_wrong_axes=float(np.mean(~allcorr[uk])),per_axis_accuracy=corr.mean(axis=0).tolist())

def augment(x):return np.column_stack((x,np.ones(len(x))))

def ridge_fit(X,Y):
 a=augment(X);reg=np.eye(a.shape[1]);reg[-1,-1]=0;S=a.T@a;G=np.stack([S.copy()for _ in range(3)]);b=np.stack([a.T@(2*Y[:,j]-1)for j in range(3)]);W=np.stack([np.linalg.solve(G[j]+reg,b[j])for j in range(3)]);return G,b,W

def ridge_update(G,b,W,X,Y,observed):
 a=augment(X);ng=G.copy();nb=b.copy();nw=W.copy();reg=np.eye(a.shape[1]);reg[-1,-1]=0
 for j in observed:ng[j]+=a.T@a;nb[j]+=a.T@(2*Y[:,j]-1);nw[j]=np.linalg.solve(ng[j]+reg,nb[j])
 return ng,nb,nw

def ridge_replay(X,Y,B,V,observed):
 G,b,W=ridge_fit(X,Y);reg=np.eye(G.shape[1]);reg[-1,-1]=0
 for j in observed:
  a=augment(np.r_[X,B]);v=np.r_[Y[:,j],V[:,j]];W[j]=np.linalg.solve(a.T@a+reg,a.T@(2*v-1))
 return W

def ridge_scores(W,x,mapping):return axes_scores(expit(augment(x)@W.T),mapping)

def run(X,Y,C,mapping,c):
 tr,va,B,te,uval=split(C,mapping,c);x,prep=preprocess(X,tr);known=np.unique(C[tr]);result={};states={};times={}
 for name,m in [('flat_logistic',LogisticRegression(C=1,class_weight='balanced',max_iter=1000)),('flat_rbf',SVC(C=10,gamma='scale',class_weight='balanced',decision_function_shape='ovr'))]:
  t=time.perf_counter();m.fit(x[tr],C[tr]);fit=time.perf_counter()-t;v=flat_scores(m,x[va],mapping);cutoff,cfa=cut(v,C[va],known);t=time.perf_counter();z=flat_scores(m,x[te],mapping);pred=time.perf_counter()-t
  payload=prep+sum(getattr(m,k,np.empty(0)).nbytes for k in ('coef_','intercept_','classes_','support_vectors_','dual_coef_','n_support_','support_'))
  result[name]=measure(z,Y[te],C[te],known,cutoff)|dict(val_unknown_child_fa=cfa,fit_s=fit,predict_s=pred,payload=int(payload));states[name]=z
 t=time.perf_counter();ms=[LogisticRegression(C=1,class_weight='balanced',max_iter=1000).fit(x[tr],Y[tr,j])for j in range(3)];fit=time.perf_counter()-t;v=axes_scores(np.column_stack([m.predict_proba(x[va])[:,1]for m in ms]),mapping);cutoff,cfa=cut(v,C[va],known);t=time.perf_counter();z=axes_scores(np.column_stack([m.predict_proba(x[te])[:,1]for m in ms]),mapping);pred=time.perf_counter()-t;result['factorized_logistic']=measure(z,Y[te],C[te],known,cutoff)|dict(val_unknown_child_fa=cfa,fit_s=fit,predict_s=pred,payload=int(prep+sum(m.coef_.nbytes+m.intercept_.nbytes+m.classes_.nbytes for m in ms)));states['factorized_logistic']=z
 t=time.perf_counter();G,b,W=ridge_fit(x[tr],Y[tr]);fit=time.perf_counter()-t;v=ridge_scores(W,x[va],mapping);cutoff,cfa=cut(v,C[va],known);t=time.perf_counter();z=ridge_scores(W,x[te],mapping);pred=time.perf_counter()-t;payload=prep+W.nbytes;result['ridge_before']=measure(z,Y[te],C[te],known,cutoff)|dict(val_unknown_child_fa=cfa,fit_s=fit,predict_s=pred,payload=int(payload),learning_stats=int(G.nbytes+b.nbytes));states['ridge_before']=z
 missing=c%3;obs=[j for j in range(3)if j!=missing];partial=np.full((len(B),3),np.nan);partial[:,obs]=Y[np.ix_(B,obs)];t=time.perf_counter();ng,nb,nw=ridge_update(G,b,W,x[B],partial,obs);update=time.perf_counter()-t;t=time.perf_counter();rw=ridge_replay(x[tr],Y[tr],x[B],partial,obs);replay=time.perf_counter()-t;diff=float(np.max(np.abs(nw-rw)));assert np.array_equal(nw[missing],W[missing])and np.array_equal(ng[missing],G[missing])and np.array_equal(nb[missing],b[missing]);assert diff<1e-10
 for key,weights in [('ridge_partial',nw),('ridge_full_extra',ridge_update(G,b,W,x[B],Y[B],range(3))[2])]:
  z=ridge_scores(weights,x[te],mapping);result[key]=measure(z,Y[te],C[te],known,cutoff)|dict(payload=int(payload),learning_stats=int(G.nbytes+b.nbytes));states[key]=z
 anchor=(states['ridge_before'][0]==Y[te])&np.isin(C[te],known)[:,None]
 for key,z in states.items():result[key]['old_axis_anchor']=int(anchor.sum());result[key]['old_axis_retained']=int(np.sum(anchor&(z[0]==Y[te])));
 return dict(test_combo=c,val_combo=uval,counts=[len(tr),len(va),len(B),len(te)],missing_axis=missing,observed_axes=obs,exact_missing_head=True,replay_max_weight_diff=diff,incremental_s=update,full_replay_s=replay,models=result)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();X,Y,C,mapping,prov=source(a.csv);rows=[]
 for c in range(8):
  r=run(X,Y,C,mapping,c);rows.append(r);print(c,{k:(round(v['known_composition_accuracy'],3),round(v['unknown_composition_accuracy'],3),round(v['unknown_partial_correct'],3))for k,v in r['models'].items()},flush=True)
 a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
