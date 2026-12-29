"""A11 dose curve; aggregate public text only, A10 exact source/utilities."""
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'wave_a10'))
from experiment_a10 import source,choice,calibrate,evaluate,hybrid_cut,D
SEEDS=(373,379,383); DOSES=(4,16,32,64); CAP=8*1024*1024; RANK=128

def split(y,s,seed):
 rng=np.random.default_rng(seed);cl=rng.permutation(20);old=sorted(cl[:12]);rare=sorted(cl[12:15]);known=sorted(old+rare);uv=cl[15:17];ut=cl[17:];tr=[];rt=[];v=[]
 for c in known:
  rows=rng.permutation(np.flatnonzero((s=='train')&(y==c)));n=300 if c in old else 64
  if len(rows)<n+20:raise ValueError('insufficient source rows')
  (tr if c in old else rt).extend(rows[:n] if c in old else [rows[:n]])
  v.extend(rows[n:n+150])
 tr=np.array(tr);rt=np.stack(rt);va=np.r_[v,np.flatnonzero((s=='train')&np.isin(y,uv))].astype(int);te=np.flatnonzero((s=='test')&np.isin(y,known+list(ut)))
 assert len(set(np.r_[tr,rt.ravel(),va,te]))==len(tr)+rt.size+len(va)+len(te)
 return tr,rt,va,te,old,rare,known,list(uv),list(ut)

def proto(x,y,old,known):
 # Pooled within-old-class diagonal residual, trained only on old rows.
 xo=x[np.isin(y,old)];yo=y[np.isin(y,old)];d=x.shape[1]
 square=xo.power(2) if sparse.issparse(xo) else xo*xo
 sq=np.asarray(square.sum(axis=0)).ravel();between=np.zeros(d)
 for c in old:
  r=xo[yo==c];m=np.asarray(r.mean(axis=0)).ravel();between+=r.shape[0]*m*m
 var=np.maximum((sq-between)/xo.shape[0],0);w=1/np.sqrt(var+.5*np.mean(var)+1e-8)
 m=np.stack([np.asarray(x[y==c].mean(axis=0)).ravel() for c in known]);return normalize(m,axis=1),normalize(m*w,axis=1),w

def group_prior(p,known,old,rare,names,dose):
 z=p.copy();n=0
 for c in rare:
  peers=[known.index(o) for o in old if names[o].split('.')[0]==names[c].split('.')[0]]
  if peers:
   i=known.index(c);alpha=4/(dose+4);z[i]=(1-alpha)*z[i]+alpha*np.mean(z[peers],axis=0);n+=1
 return normalize(z,axis=1),n

def score_proto(x,p,w):
 v=normalize(x.multiply(w) if sparse.issparse(x) else x*w,axis=1)
 return np.asarray(v@p.T)

def record(v,z,cl,vv,tt,known,old,rare,parent,payload,fit,predict,cal_known=None):
 p,m=choice(v,cl);cut=calibrate(p,m,vv,known if cal_known is None else cal_known);q,n=choice(z,cl);a=n>=cut;state=(p,m,m>=cut,q,n,a)
 return evaluate(q,a,q,tt,known,old,rare,parent)|dict(payload=int(payload),fit_s=float(fit),predict_s=float(predict),threshold=None if not np.isfinite(cut) else float(cut)),state

def linear(name,xtrain,yt,xv,xt,vv,tt,known,old,rare,parent,base_bytes,base_fit,base_predict,cal_known=None):
 model=LogisticRegression(C=10,class_weight='balanced',max_iter=300) if name=='logistic' else LinearSVC(C=1,class_weight='balanced',max_iter=3000)
 t=time.perf_counter();model.fit(xtrain,yt);fit=time.perf_counter()-t;v=model.decision_function(xv);t=time.perf_counter();z=model.decision_function(xt);predict=time.perf_counter()-t
 payload=base_bytes+model.coef_.nbytes+model.intercept_.nbytes+model.classes_.nbytes
 return record(v,z,model.classes_,vv,tt,known,old,rare,parent,payload,fit+base_fit,predict+base_predict,cal_known)

def lsa(x,ids,va,te,seed):
 t=time.perf_counter();svd=TruncatedSVD(n_components=RANK,n_iter=5,random_state=seed).fit(x[ids]);train=normalize(svd.transform(x[ids]));v=normalize(svd.transform(x[va]));fit=time.perf_counter()-t;t=time.perf_counter();z=normalize(svd.transform(x[te]));pred=time.perf_counter()-t
 return train,v,z,svd.components_.nbytes,fit,pred

def run(h,y,s,names,seed):
 tr,rt,va,te,old,rare,known,uv,ut=split(y,s,seed);parent=np.array([n.split('.')[0] for n in names]);vv=y[va];tt=y[te];cl=np.array(known);idf=TfidfTransformer().fit(h[tr]);x=idf.transform(h);base=idf.idf_.nbytes
 _,priorlex=linear('logistic',x[tr],y[tr],x[va],x[te],vv,tt,known,old,rare,parent,base,0,0,old)
 a,b,c,bs,bfit,bpred=lsa(x,tr,va,te,seed);_,priorlsa=linear('logistic',a,y[tr],b,c,vv,tt,known,old,rare,parent,base+bs,bfit,bpred,old)
 anchors={}
 for mode,state in [('lex',priorlex),('lsa',priorlsa)]:
  _,_,_,p,_,q=state;anchors[mode]=q&(p==tt)&np.isin(tt,old)
 rows=[]
 for dose in DOSES:
  ids=np.r_[tr,rt[:,:dose].ravel()];yt=y[ids];a,b,c,bs,bfit,bpred=lsa(x,ids,va,te,seed);modelrows={};states={};prior_count=0
  for mode,train,v,z,size,fit,predict in [('lex',x[ids],x[va],x[te],base,0,0),('lsa',a,b,c,base+bs,bfit,bpred)]:
   for name in ('logistic','svm'):
    key=f'{mode}_{name}';modelrows[key],states[key]=linear(name,train,yt,v,z,vv,tt,known,old,rare,parent,size,fit,predict)
   start=time.perf_counter();cent,cond,w=proto(train,yt,old,known);pfit=time.perf_counter()-start;heads=[('centroid',cent,np.ones(train.shape[1])),('conditional',cond,w)]
   if mode=='lsa':
    p,prior_count=group_prior(cond,known,old,rare,names,dose);heads.append(('group_prior',p,w))
   for name,p,scale in heads:
    key=f'{mode}_{name}';qv=score_proto(v,p,scale);t=time.perf_counter();qz=score_proto(z,p,scale);runtime=time.perf_counter()-t
    modelrows[key],states[key]=record(qv,qz,cl,vv,tt,known,old,rare,parent,size+p.nbytes+scale.nbytes+cl.nbytes,fit+pfit,predict+runtime)
   key=f'{mode}_hybrid';bv,_,ba,bp,_,bt=states[f'{mode}_logistic'];pv,pm,_,pt,tm,_=states[f'{mode}_conditional'];cut,tpc,fpc,fa=hybrid_cut(ba,pm,pv,vv,rare,known);add=(~bt)&np.isin(pt,rare)&(tm>=cut);hp=np.where(add,pt,bp);ha=bt|add
   assert np.array_equal(hp[bt],bp[bt]);modelrows[key]=evaluate(hp,ha,bp,tt,known,old,rare,parent)|dict(payload=modelrows[f'{mode}_logistic']['payload']+cond.nbytes+w.nbytes+cl.nbytes,fit_s=modelrows[f'{mode}_logistic']['fit_s']+pfit,predict_s=modelrows[f'{mode}_logistic']['predict_s']+modelrows[f'{mode}_conditional']['predict_s']-predict,enabled=bool(np.isfinite(cut)),val_true=tpc,val_false=fpc,val_unknown_fa=fa,test_true=int(np.sum(add&(hp==tt))),test_wrong_known=int(np.sum(add&np.isin(tt,known)&(hp!=tt))),test_unknown=int(np.sum(add&~np.isin(tt,known))))
   states[key]=(bv,np.zeros_like(bv),ba,hp,np.zeros_like(hp),ha)
  for key,(_,_,_,p,_,accepted) in states.items():
   anchor=anchors[key.split('_')[0]];modelrows[key]['old_retained']=int(np.sum(anchor&accepted&(p==tt)));modelrows[key]['old_before_correct']=int(anchor.sum())
  assert all(r['payload']<=CAP for r in modelrows.values());rows.append(dict(dose=dose,models=modelrows,group_prior_eligible=prior_count))
  print(seed,dose,{k:(round(v['rare_f1'],4),round(v['known_f1'],4),round(v['unknown_fa'],4)) for k,v in modelrows.items()},flush=True)
 return dict(seed=seed,old=[names[i] for i in old],rare=[names[i] for i in rare],unknown_cal=[names[i] for i in uv],unknown_test=[names[i] for i in ut],counts=[len(tr),len(va),len(te)],doses=rows)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();docs,y,s,names,prov=source(a.archive);h=HashingVectorizer(n_features=D,ngram_range=(1,2),alternate_sign=False,norm=None,stop_words='english',dtype=np.float64).transform(docs);del docs;print('SOURCE',prov,flush=True);rows=[run(h,y,s,names,k) for k in SEEDS];a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
