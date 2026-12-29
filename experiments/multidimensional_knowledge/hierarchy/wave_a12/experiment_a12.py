"""A12 hierarchical partial topic acceptance, no query-label routing."""
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'wave_a10'))
from experiment_a10 import source,choice,D
SEEDS=(389,397,401);CAP=2*1024*1024

def split(y,s,names,seed):
 rng=np.random.default_rng(seed);groupnames=sorted({n.split('.')[0] for n in names});parent=np.array([groupnames.index(n.split('.')[0]) for n in names]);groups=np.unique(parent);multi=[int(g) for g in groups if np.sum(parent==g)>1];single=[int(g) for g in groups if np.sum(parent==g)==1];ugt=int(rng.permutation(multi)[0]);ugv=int(rng.permutation(single)[0]);old=[];rare=[];ulv=[];ult=[]
 for g in groups:
  if g in (ugt,ugv):continue
  cl=rng.permutation(np.flatnonzero(parent==g));
  if len(cl)>1:
   ulv.append(int(cl[0]));ult.append(int(cl[1]));rare.append(int(cl[2]));old.extend(map(int,cl[3:]))
  else:old.extend(map(int,cl))
 known=sorted(old+rare);tr=[];va=[]
 for c in known:
  ids=rng.permutation(np.flatnonzero((s=='train')&(y==c)));n=300 if c in old else 64
  if len(ids)<n+20:raise ValueError('insufficient source rows')
  tr.extend(ids[:n]);va.extend(ids[n:n+150])
 tr=np.array(tr);va=np.r_[va,np.flatnonzero((s=='train')&(np.isin(y,ulv)|(parent[y]==ugv)))].astype(int);te=np.flatnonzero((s=='test')&(np.isin(y,known+ult)|(parent[y]==ugt)))
 assert len(set(np.r_[tr,va,te]))==len(tr)+len(va)+len(te);assert not set(ulv)&set(ult);assert ugt!=ugv
 return tr,va,te,old,rare,known,ulv,ult,ugv,ugt,parent,groupnames

def group_from_flat(z,leaf,parent):
 gr=np.unique(parent[leaf]);return np.stack([z[:,parent[leaf]==g].max(axis=1) for g in gr],axis=1),gr

def thresholds(margins):return np.r_[-np.inf,np.unique(np.quantile(margins,np.linspace(0,1,101))),np.inf]

def coarse_cut(pred,m,ygroup,known_group):
 kn=np.isin(ygroup,known_group);uk=~kn;best=None
 for t in thresholds(m):
  a=m>=t;fa=float(np.mean(a[uk]));correct=float(np.mean((a&(pred==ygroup))[kn]));key=(fa<=.15,correct if fa<=.15 else -fa,-fa,float(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]

def leaf_cut(pred,m,y,known,ul,groupaccept,agree):
 kn=np.isin(y,known);unk=np.isin(y,ul);coarseunk=~(kn|unk);best=None
 for t in thresholds(m):
  a=(m>=t)&groupaccept&agree;fa1=float(np.mean(a[unk]));fa2=float(np.mean(a[coarseunk]));correct=float(np.mean((a&(pred==y))[kn]));key=(max(fa1,fa2)<=.15,correct if max(fa1,fa2)<=.15 else -max(fa1,fa2),-fa1-fa2,float(t))
  if best is None or key>best[0]:best=(key,float(t))
 return best[1]

def conditional(x,y,old,known):
 xo=x[np.isin(y,old)];yo=y[np.isin(y,old)];sq=np.asarray(xo.power(2).sum(axis=0)).ravel();between=np.zeros(x.shape[1])
 for c in old:
  z=xo[yo==c];m=np.asarray(z.mean(axis=0)).ravel();between+=z.shape[0]*m*m
 var=np.maximum((sq-between)/xo.shape[0],0);w=1/np.sqrt(var+.5*np.mean(var)+1e-8);p=normalize(np.stack([np.asarray(x[y==c].mean(axis=0)).ravel() for c in known])*w,axis=1);return p,w

def choose_conditional(z,cl,parent,predgroup):
 pred=np.empty(len(z),dtype=int);confidence=np.empty(len(z))
 for g in np.unique(predgroup):
  rows=np.flatnonzero(predgroup==g);cols=np.flatnonzero(parent[cl]==g);v=z[np.ix_(rows,cols)];order=np.argsort(v,axis=1);win=order[:,-1];best=v[np.arange(len(rows)),win];gap=best-v[np.arange(len(rows)),order[:,-2]] if len(cols)>1 else np.zeros(len(rows));pred[rows]=cl[cols[win]];confidence[rows]=.5*(np.maximum(best,0)+np.maximum(gap,0))
 return pred,confidence

def evaluate(gp,ga,lp,la,y,parent,known,rare,old,unknown_leaf):
 kn=np.isin(y,known);ul=np.isin(y,unknown_leaf);uc=~(kn|ul);kg=~uc;yg=parent[y];p=np.where(la,lp,-1);q=np.where(ga,gp,-1);oldmask=np.isin(y,old)
 assert np.all(~la|ga) and np.all(parent[lp[la]]==gp[la])
 return dict(leaf_f1=float(f1_score(y,p,labels=known,average='macro',zero_division=0)),rare_f1=float(f1_score(y,p,labels=rare,average='macro',zero_division=0)),old_f1=float(f1_score(y,p,labels=old,average='macro',zero_division=0)),leaf_coverage=float(np.mean(la[kn])),coarse_coverage=float(np.mean(ga[kg])),coarse_correct=float(np.mean((q==yg)[kg])),coarse_wrong=float(np.mean((ga&(gp!=yg))[kg])),known_leaf_coarse_only_correct=float(np.mean((ga&~la&(gp==yg))[kn])),unknown_leaf_partial_correct=float(np.mean((ga&~la&(gp==yg))[ul])),unknown_leaf_coarse_correct=float(np.mean((ga&(gp==yg))[ul])),unknown_leaf_false_accept=float(np.mean(la[ul])),unknown_coarse_false_accept=float(np.mean(ga[uc])),unknown_coarse_leaf_false_accept=float(np.mean(la[uc])),total_group_coverage=float(np.mean(ga)),total_leaf_coverage=float(np.mean(la)),old_correct_accepted=int(np.sum(oldmask&la&(lp==y))))

def run(h,y,s,names,seed):
 tr,va,te,old,rare,known,ulv,ult,ugv,ugt,parent,gn=split(y,s,names,seed);known_g=np.unique(parent[known]);yy=y[tr];yv=y[va];yt=y[te];g_yv=parent[yv];idf=TfidfTransformer().fit(h[tr]);x=idf.transform(h);cl=np.array(known);base=idf.idf_.nbytes;cache={};result={};states={}
 for key,model,labels in [('logistic',LogisticRegression(C=10,class_weight='balanced',max_iter=300),yy),('svm',LinearSVC(C=1,class_weight='balanced',max_iter=3000),yy),('coarse',LogisticRegression(C=10,class_weight='balanced',max_iter=300),parent[yy])]:
  t=time.perf_counter();model.fit(x[tr],labels);fit=time.perf_counter()-t;v=model.decision_function(x[va]);t=time.perf_counter();z=model.decision_function(x[te]);pred=time.perf_counter()-t;size=model.coef_.nbytes+model.intercept_.nbytes+model.classes_.nbytes;cache[key]=(v,z,model.classes_,size,fit,pred)
 t=time.perf_counter();p,w=conditional(x[tr],yy,old,known);pfit=time.perf_counter()-t;pv=np.asarray(normalize(x[va].multiply(w))@p.T);t=time.perf_counter();pz=np.asarray(normalize(x[te].multiply(w))@p.T);ppred=time.perf_counter()-t
 for name in ('flat_logistic','flat_svm','direct_logistic','direct_conditional'):
  leaf='svm' if name=='flat_svm' else 'logistic';v,z,leafcl,lsize,lfit,lpred=cache[leaf];t=time.perf_counter()
  if name.startswith('flat'):
   gv,gcl=group_from_flat(v,leafcl,parent);gz,_=group_from_flat(z,leafcl,parent);size=lsize;fit=lfit;predict=lpred
  else:
   gv,gz,gcl,csize,cfit,cpred=cache['coarse'];size=csize+(p.nbytes+w.nbytes+cl.nbytes if name=='direct_conditional' else lsize);fit=cfit+(pfit if name=='direct_conditional' else lfit);predict=cpred+(ppred if name=='direct_conditional' else lpred)
  gp,gm=choice(gv,gcl);gq,gnext=choice(gz,gcl);gcut=coarse_cut(gp,gm,g_yv,known_g);gaccept=gm>=gcut;ga=gnext>=gcut
  if name=='direct_conditional':lp,lm=choose_conditional(pv,cl,parent,gp);lq,ln=choose_conditional(pz,cl,parent,gq)
  else:lp,lm=choice(v,leafcl);lq,ln=choice(z,leafcl)
  lcut=leaf_cut(lp,lm,yv,known,ulv,gaccept,parent[lp]==gp);la=(ln>=lcut)&ga&(parent[lq]==gq)
  result[name]=evaluate(gq,ga,lq,la,yt,parent,known,rare,old,ult)|dict(payload=int(base+size),fit_s=float(fit),predict_component_s=float(predict));states[name]=(lq,la)
 anchor=(states['flat_logistic'][0]==yt)&states['flat_logistic'][1]&np.isin(yt,old)
 for name,(p,a) in states.items():result[name]['old_flat_retained']=int(np.sum(anchor&a&(p==yt)));result[name]['old_flat_anchor']=int(anchor.sum());assert result[name]['payload']<=CAP
 return dict(seed=seed,old=[names[i] for i in old],rare=[names[i] for i in rare],unknown_leaf_val=[names[i] for i in ulv],unknown_leaf_test=[names[i] for i in ult],unknown_coarse_val=gn[ugv],unknown_coarse_test=gn[ugt],counts=[len(tr),len(va),len(te)],models=result)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();docs,y,s,names,prov=source(a.archive);h=HashingVectorizer(n_features=D,ngram_range=(1,2),alternate_sign=False,norm=None,stop_words='english',dtype=np.float64).transform(docs);del docs;rows=[]
 for seed in SEEDS:
  r=run(h,y,s,names,seed);rows.append(r);print(seed,{k:(round(v['leaf_f1'],4),round(v['unknown_leaf_partial_correct'],4),round(v['unknown_coarse_false_accept'],4)) for k,v in r['models'].items()},flush=True)
 a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
