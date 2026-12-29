"""A21 measured partial-label balanced LDA qualification; aggregate outputs only."""
import argparse,hashlib,importlib.util,json,resource,time,warnings
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parents[1]
def load(name,sha):
 p=ROOT/f'wave_{name}'/f'experiment_{name}.py';assert hashlib.sha256(p.read_bytes()).hexdigest()==sha;s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
M16=load('a16','42eb9673032b994bb8db884033eb1e5413e77f56672b8a1524c442cf0527e049');M17=load('a17','721ddbde1bc96c8326bb097f83d80a467b01769ae97cefa906cb616e98de6002')
def split(C,mapping,c,dataset,fresh):
 if not fresh:return M16.split(C,mapping,c)if dataset=='a16'else M17.split(C,c)
 if dataset=='a16':seed=461+2*c+1009;uval=int(np.flatnonzero(np.all(mapping==1-mapping[c],axis=1))[0]);nt=4;nv=2
 else:seed=467+2*c+2003;uval=((c//3+1)%6)*3+(c%3+1)%3;nt=3;nv=1
 rng=np.random.default_rng(seed);tr=[];va=[];te=[]
 for k in range(len(mapping)):
  if k in (c,uval):continue
  q=rng.permutation(np.flatnonzero(C==k));tr.extend(q[:nt]);va.extend(q[nt:nt+nv]);te.extend(q[nt+nv:])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero(C==uval)].astype(int);q=rng.permutation(np.flatnonzero(C==c));B=q[:2];te=np.r_[te,q[2:]].astype(int);assert len(set(np.r_[tr,va,B,te]))==len(C);assert not set(C[tr])&{c,uval};return tr,va,B,te,uval
def compose(P,mapping):
 bits=np.column_stack([p.argmax(1)for p in P]);eq=np.all(bits[:,None,:]==mapping[None,:,:],axis=2);assert np.all(eq.sum(1)==1);c=eq.argmax(1);conf=np.prod(np.column_stack([p[np.arange(len(p)),bits[:,j]]for j,p in enumerate(P)]),1);return bits,c,c,conf
def augment(x):return np.column_stack((x,np.ones(len(x))))
def stats(x,y,K):
 a=augment(x);G=[];b=[]
 for j,k in enumerate(K):
  m=np.isfinite(y[:,j]);z=a[m];t=y[m,j].astype(int);G.append(z.T@z);b.append(z.T@np.eye(k)[t])
 return G,b
def lda(G,b):
 W=[]
 for g,v in zip(G,b):
  n=v[-1];assert np.all(n>0);mu=v[:-1]/n;cv=(g[:-1,:-1]-v[:-1]@mu.T)/n.sum();cv=(cv+cv.T)*.5;S=.9*cv+np.eye(len(cv))*(.1*np.trace(cv)/len(cv)+1e-8);w=np.linalg.solve(S,mu);W.append(np.vstack((w,-.5*np.sum(mu*w,0))))
 return W
def lda_add(G,b,x,partial,K):
 ng=[v.copy()for v in G];nb=[v.copy()for v in b];a=augment(x)
 for j,k in enumerate(K):
  m=np.isfinite(partial[:,j]);z=a[m];ng[j]+=z.T@z;nb[j]+=z.T@np.eye(k)[partial[m,j].astype(int)]
 return ng,nb
def lda_scores(W,x,mapping):return compose([softmax(augment(x)@w,axis=1)for w in W],mapping)
def covariance_description(x,y,K):
 out=[]
 for j,k in enumerate(K):
  classes=[x[y[:,j]==c]for c in range(k)];S=[(z-z.mean(0)).T@(z-z.mean(0))/len(z)for z in classes];n=np.array([len(z)for z in classes]);pooled=sum(s*t for s,t in zip(S,n))/n.sum();tr=np.array([np.trace(s)for s in S]);out.append(dict(counts=n.tolist(),trace_ratio=float(tr.max()/max(tr.min(),1e-12)),mean_relative_frobenius=float(np.mean([np.linalg.norm(s-pooled)/max(np.linalg.norm(pooled),1e-12)for s in S])),pooled_rank=int(np.linalg.matrix_rank(pooled))))
 return out
def logfit(x,y):
 with warnings.catch_warnings(record=True)as ws:
  warnings.simplefilter('always',ConvergenceWarning);m=LogisticRegression(C=1,class_weight='balanced',max_iter=10000,tol=1e-8).fit(x,y)
 return m,sum(issubclass(w.category,ConvergenceWarning)for w in ws)
def logscore(ms,x,mapping):return compose([m.predict_proba(x)for m in ms],mapping)
def run(X,Y,C,mapping,c,dataset,fresh):
 M=M16 if dataset=='a16'else M17;tr,va,B,te,uval=split(C,mapping,c,dataset,fresh);x,prep=M.preprocess(X,tr);known=np.unique(C[tr]);K=[int(Y[:,j].max()+1)for j in range(Y.shape[1])];observed=[j for j in range(3)if j!=c%3]if dataset=='a16'else [c%2];missing=[j for j in range(len(K))if j not in observed];partial=np.full((2,len(K)),np.nan);partial[:,observed]=Y[np.ix_(B,observed)];states={};models={};times={};cut=M.cut if dataset=='a16'else M.calibrate
 def record(name,z,t):states[name]=z;models[name]=M.measure(z,Y[te],C[te],known,t)
 t=time.perf_counter();G,b=stats(x[tr],Y[tr],K);W=lda(G,b);times['lda_initial_s']=time.perf_counter()-t;v=lda_scores(W,x[va],mapping);lc,lfa=cut(v,C[va],known);record('lda_before',lda_scores(W,x[te],mapping),lc)
 t=time.perf_counter();ng,nb=lda_add(G,b,x[B],partial,K);nw=lda(ng,nb);times['lda_partial_s']=time.perf_counter()-t;assert all(np.array_equal(ng[j],G[j])and np.array_equal(nb[j],b[j])and np.array_equal(nw[j],W[j])for j in missing);t=time.perf_counter();rg,rb=stats(np.r_[x[tr],x[B]],np.r_[Y[tr],partial],K);rw=lda(rg,rb);times['lda_replay_s']=time.perf_counter()-t;diff=max(float(np.max(np.abs(a-b)))for a,b in zip(nw,rw));assert diff<1e-9;record('lda_partial',lda_scores(nw,x[te],mapping),lc)
 j=observed[0];bad=partial.copy();true=int(bad[0,j]);wrong=(true+1)%K[j];bad[0,j]=wrong;wg,wb=lda_add(G,b,x[B],bad,K);ww=lda(wg,wb);record('lda_wrong',lda_scores(ww,x[te],mapping),lc);cg=[z.copy()for z in wg];cb=[z.copy()for z in wb];a=augment(x[B[:1]])[0];cb[j]+=np.outer(a,np.eye(K[j])[true]-np.eye(K[j])[wrong]);cw=lda(cg,cb);rev=max(float(np.max(np.abs(a-b)))for a,b in zip(cw,nw));assert rev<1e-9 and all(np.array_equal(a,b)for a,b in zip(cg,wg));record('lda_corrected',lda_scores(cw,x[te],mapping),lc)
 t=time.perf_counter();ms=[];warn=0
 for j in range(len(K)):m,w=logfit(x[tr],Y[tr,j]);ms.append(m);warn+=w
 times['log_initial_s']=time.perf_counter()-t;v=logscore(ms,x[va],mapping);tc,fa=cut(v,C[va],known);record('log_before',logscore(ms,x[te],mapping),tc);t=time.perf_counter();newms=list(ms)
 for j in observed:m,w=logfit(np.r_[x[tr],x[B]],np.r_[Y[tr,j],partial[:,j].astype(int)]);newms[j]=m;warn+=w
 times['log_partial_s']=time.perf_counter()-t;assert all(newms[j]is ms[j]for j in missing);record('log_partial',logscore(newms,x[te],mapping),tc)
 if dataset=='a16':
  g,b0,w=M16.ridge_fit(x[tr],Y[tr]);v=M16.ridge_scores(w,x[va],mapping);rc,_=cut(v,C[va],known);record('ridge_before',M16.ridge_scores(w,x[te],mapping),rc);_,_,u=M16.ridge_update(g,b0,w,x[B],partial,observed);record('ridge_partial',M16.ridge_scores(u,x[te],mapping),rc)
 else:
  g,b0,w=M17.ridge_fit(x[tr],Y[tr]);v=M17.ridge_scores(w,x[va]);rc,_=cut(v,C[va],known);record('ridge_before',M17.ridge_scores(w,x[te]),rc);_,_,u=M17.ridge_add(g,b0,w,x[B],partial,observed[0]);record('ridge_partial',M17.ridge_scores(u,x[te]),rc)
 for name,z in states.items():
  prefix=name.split('_')[0];anchor=(states[prefix+'_before'][0]==Y[te])&np.isin(C[te],known)[:,None];models[name]['old_anchor']=int(anchor.sum());models[name]['old_retained']=int(np.sum(anchor&(z[0]==Y[te])))
 return dict(combo=c,val_combo=uval,counts=[len(tr),len(va),len(B),len(te)],observed=observed,missing=missing,missing_exact=True,revision_gram_exact=True,replay_max_weight_delta=diff,revision_max_weight_delta=rev,logistic_warning_count=warn,logistic_max_iterations=max(int(m.n_iter_.max())for m in ms+newms),covariance=covariance_description(x[tr],Y[tr],K),times=times,lda_stats_bytes=sum(v.nbytes for v in G+b),lda_payload=prep+sum(v.nbytes for v in W),models=models)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);a=ap.parse_args();t=time.perf_counter();rows=[]
 for name in ('a16','a17'):
  if name=='a16':X,Y,C,mapping,prov=M16.source(ROOT/'wave_a16'/'mice.csv')
  else:X,Y,C,prov=M17.source(ROOT/'wave_a17'/'gsalc.zip');mapping=np.array([[a,b]for a in range(6)for b in range(3)])
  for fresh in (False,True):
   z=[run(X,Y,C,mapping,c,name,fresh)for c in range(len(mapping))];rows.append(dict(dataset=name,fresh=fresh,source=prov,rows=z));print(name,fresh,{m:sum(r['models'][m]['unknown_axes_correct']for r in z)for m in z[0]['models']},flush=True)
 a.out.write_text(json.dumps(dict(panels=rows,runtime_s=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
