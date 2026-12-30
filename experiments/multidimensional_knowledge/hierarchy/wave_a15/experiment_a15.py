"""A15 research-only Reuters cross-axis prediction, aggregate-only output."""
import argparse,collections,hashlib,html,json,re,resource,tarfile,time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
AXES=('TOPICS','PLACES','PEOPLE','ORGS','EXCHANGES','COMPANIES');LIMIT=(24,24,12,12,12,0);SEEDS=(443,449,457);D=4096;CAP=12*1024*1024
SHA='3bae43c9b14e387f76a61b6d82bf98a4fb5d3ef99ef7e7075ff2ccbcf59f9d30';REDACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:https?://|www\.)\S+')

def source(path):
 if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('source pin mismatch')
 groups={};counts=collections.Counter();empty=0;total=0
 with tarfile.open(path,'r:gz')as f:
  for member in f:
   if not re.fullmatch(r'reut2-\d{3}\.sgm',member.name):continue
   if not member.isfile()or member.size>3_000_000:raise ValueError('unexpected public corpus entry')
   text=f.extractfile(member).read().decode('latin1')
   for attrs,doc in re.findall(r'<REUTERS\b([^>]*)>(.*?)</REUTERS>',text,re.S):
    total+=1;a=dict(re.findall(r'(\w+)="([^"]*)"',attrs));split=a['LEWISSPLIT'];topic=a['TOPICS'];counts[(split,topic)]+=1
    if topic!='YES'or split not in ('TRAIN','TEST'):continue
    fields=re.findall(r'<(?:TITLE|BODY)>(.*?)</(?:TITLE|BODY)>',doc,re.S);raw=html.unescape(' '.join(fields));raw=REDACT.sub(' ',raw.lower());raw=' '.join(re.sub(r'<[^>]*>',' ',raw).split());canonical=re.sub(r'[^\w]+',' ',raw).strip()
    if not canonical:empty+=1;continue
    labels=[]
    for ax in AXES:
     m=re.search(fr'<{ax}>(.*?)</{ax}>',doc,re.S);labels.append(frozenset(re.findall(r'<D>(.*?)</D>',m.group(1),re.S))if m else frozenset())
    k=hashlib.sha256(canonical.encode()).digest();groups.setdefault(k,[]).append((split,raw,tuple(labels)))
 assert total==21578 and counts[('TRAIN','YES')]==9603 and counts[('TEST','YES')]==3299
 rows=[];cross=conflict=duplicates=0
 for g in groups.values():
  if len({r[0]for r in g})>1:cross+=len(g);continue
  if len({r[2]for r in g})>1:conflict+=len(g);continue
  rows.append(g[0]);duplicates+=len(g)-1
 names=[sorted({c for r in rows for c in r[2][i]})for i in range(len(AXES))];labs=[np.array([[c in r[2][i]for c in cs]for r in rows],bool).reshape(len(rows),len(cs))for i,cs in enumerate(names)];assert labs[-1].shape[1]==0
 prov=dict(sha256=SHA,total=total,official_train=9603,official_test=3299,retained=len(rows),empty=empty,cross_date_removed=cross,conflict_removed=conflict,duplicates_removed=duplicates,axis_label_counts=[int(a.shape[1])for a in labs],sklearn=sklearn.__version__,numpy=np.__version__)
 assert (len(rows),empty,cross,conflict,duplicates)==(12581,68,12,108,133)
 return [r[1]for r in rows],np.array([r[0]for r in rows]),labs,prov

def split(s,labs,seed):
 rng=np.random.default_rng(seed);pool=np.flatnonzero(s=='TRAIN');test0=np.flatnonzero(s=='TEST');unknown=[]
 for Y in labs:
  a=Y[pool];cnt=a.sum(axis=0);exclusive=a[a.sum(axis=1)==1].sum(axis=0);top=set(np.argsort(-cnt,kind='stable')[:2]);eligible=[int(c)for c in np.flatnonzero((cnt>=8)&(exclusive>0))if c not in top];perm=rng.permutation(eligible).tolist();uv=sorted(perm,key=lambda c:-exclusive[c])[:3];remaining=[int(c)for c in np.flatnonzero(cnt>=5)if c not in top and c not in uv];ut=rng.permutation(remaining)[:2].astype(int).tolist();unknown.append((uv,ut))
 def mask(ids,which):
  m=np.zeros(len(ids),bool)
  for Y,(uv,ut)in zip(labs,unknown):
   cs=uv if which=='val'else ut
   if cs:m|=Y[np.ix_(ids,cs)].any(axis=1)
  return m
 clean=pool[~mask(pool,'test')];reserved=clean[mask(clean,'val')];candidates=rng.permutation(clean[~mask(clean,'val')]);n=int(.75*len(candidates));train1=candidates[:n];va=np.r_[reserved,candidates[n:]];te=test0[~mask(test0,'val')]
 rare=[];remove=set()
 for Y in labs:
  cnt=Y[train1].sum(axis=0);top=set(np.argsort(-cnt,kind='stable')[:2]);eligible=[int(c)for c in np.flatnonzero(cnt>=8)if c not in top];preferred=[c for c in eligible if cnt[c]<=80];eligible=preferred or eligible;c=int(rng.choice(eligible))if eligible else None;rare.append(c)
  if c is not None:remove.update(map(int,rng.permutation(train1[Y[train1,c]])[8:]))
 tr=np.array([i for i in train1 if int(i)not in remove],int);known=[];rare_ok=[]
 for j,(Y,c,lim)in enumerate(zip(labs,rare,LIMIT)):
  cnt=Y[tr].sum(axis=0);rc=c if c is not None and cnt[c]==8 else None;rare_ok.append(rc);rank=[int(k)for k in np.argsort(-cnt,kind='stable')if cnt[k]>=6 and k!=c];cols=([rc]if rc is not None else [])+rank[:lim-(rc is not None)];known.append(np.array(sorted(cols),int));assert not set(cols)&set(unknown[j][0]+unknown[j][1])
 assert len(set(np.r_[tr,va,te]))==len(tr)+len(va)+len(te);assert not mask(tr,'val').any()and not mask(tr,'test').any()and not mask(va,'test').any()and not mask(te,'val').any()
 return tr,va,te,known,rare_ok,unknown,dict(train=len(tr),cal=len(va),test=len(te),reserved_unknown_val=len(reserved),rare_attempted=sum(c is not None for c in rare))

def svm_scores(x,Y,targets):
 out=[np.empty((a.shape[0],Y.shape[1]))for a in targets];size=0;constant=0
 for c in range(Y.shape[1]):
  y=Y[:,c]
  if not y.any()or y.all():
   constant+=1;size+=8
   for a in out:a[:,c]=20. if y.all()else -20.
   continue
  m=LinearSVC(C=1,class_weight='balanced',max_iter=3000);m.fit(x,y);size+=m.coef_.nbytes+m.intercept_.nbytes+m.classes_.nbytes
  for a,t in zip(out,targets):a[:,c]=m.decision_function(t)
 return out,size,constant

def context_basis(oof,other,seed,learned):
 if other.size==0:return np.empty(0),np.empty(0),np.empty((0,0))
 c=oof[:,other];mu=c.mean(axis=0);std=np.maximum(c.std(axis=0),1e-8);z=(c-mu)/std;k=min(8,z.shape[1]);
 if learned:_,_,vt=np.linalg.svd(z,full_matrices=False);basis=vt[:k].T
 else:basis=np.linalg.qr(np.random.default_rng(seed).normal(size=(z.shape[1],k)),mode='reduced')[0]
 return mu,std,basis

def stack(oof,v,t,Y,axis_ids,seed):
 models={k:(np.empty_like(v),np.empty_like(t),0)for k in ('base_calibrated','cross_axis','random_context')}
 for ax in np.unique(axis_ids):
  own=np.flatnonzero(axis_ids==ax);other=np.flatnonzero(axis_ids!=ax);assert not np.intersect1d(own,other).size
  for mode in models:
   if mode=='base_calibrated':mu,std,basis=np.empty(0),np.empty(0),np.empty((0,0));co,cv,ct=[np.empty((len(x),0))for x in (oof,v,t)]
   else:
    mu,std,basis=context_basis(oof,other,seed+int(ax),mode=='cross_axis');co,cv,ct=[((x[:,other]-mu)/std)@basis for x in (oof,v,t)]
   outv,outt,size=models[mode];size+=mu.nbytes+std.nbytes+basis.nbytes
   for j in own:
    base_mu=float(oof[:,j].mean());base_std=max(float(oof[:,j].std()),1e-8);features=[np.column_stack(((x[:,j]-base_mu)/base_std,c))for x,c in zip((oof,v,t),(co,cv,ct))];m=LogisticRegression(C=1,class_weight='balanced',max_iter=300);m.fit(features[0],Y[:,j]);outv[:,j]=m.decision_function(features[1]);outt[:,j]=m.decision_function(features[2]);size+=m.coef_.nbytes+m.intercept_.nbytes+m.classes_.nbytes+16
   models[mode]=(outv,outt,size)
 return models

def calibrate(v,Y,unknown_masks,supported):
 unknown=np.any(unknown_masks,axis=1)if unknown_masks.shape[1]else np.zeros(len(Y),bool);unknown_only=unknown&~Y.any(axis=1);exclusive=unknown_only&(unknown_masks.sum(axis=1)==1);counts=[int(np.sum(exclusive&unknown_masks[:,j]))for j in range(unknown_masks.shape[1])];n=int(unknown_only.sum());eligible=n>=20 and sum(c>=5 for c in counts)>=2
 meta=dict(unknown_only_n=n,exclusive_class_n=counts,supported=bool(eligible),val_maxfa=None)
 if not v.size or (supported and not eligible):return np.inf,meta
 grids=np.r_[-np.inf,np.unique(np.quantile(v,np.linspace(0,1,101))),np.inf];best=None
 observed=[unknown_only&unknown_masks[:,j]for j in range(unknown_masks.shape[1])if np.any(unknown_only&unknown_masks[:,j])]
 for t in grids:
  a=v>=t;f=max((float(np.mean(a.any(axis=1)[m]))for m in observed),default=0.);tp=int(np.sum(a&Y));score=2*tp/max(int(a.sum()+Y.sum()),1);key=(not supported or f<=.15,score if not supported or f<=.15 else -f,-f,float(t))
  if best is None or key>best[0]:best=(key,float(t),f)
 meta['val_maxfa']=best[2]if observed else None;return best[1],meta

def metric(p,Y,unknown,rare):
 kn=Y.any(axis=1);u=unknown&~kn;mix=unknown&kn;tp=int(np.sum(p&Y));return dict(micro_f1=2*tp/max(int(p.sum()+Y.sum()),1),rare_f1=float(f1_score(Y[:,rare],p[:,rare],zero_division=0))if rare is not None else None,unknown_only_n=int(u.sum()),unknown_only_fa=float(np.mean(p.any(axis=1)[u]))if u.any()else None,mixed_n=int(mix.sum()),mixed_recall=float(np.sum((p&Y)[mix])/max(int(Y[mix].sum()),1))if mix.any()else None)

def run(h,s,labs,seed):
 tr,va,te,known,rare,unknown,sp=split(s,labs,seed);idf=TfidfTransformer().fit(h[tr]);x=idf.transform(h);Y=np.column_stack([a[np.ix_(tr,c)]for a,c in zip(labs,known)]);Yv=np.column_stack([a[np.ix_(va,c)]for a,c in zip(labs,known)]);Yt=np.column_stack([a[np.ix_(te,c)]for a,c in zip(labs,known)]);axis_ids=np.repeat(np.arange(len(AXES)),[len(c)for c in known]);rng=np.random.default_rng(seed+1000);fold=np.empty(len(tr),int);fold[rng.permutation(len(tr))]=np.arange(len(tr))%3;oof=np.empty_like(Y,dtype=float);constant=0;t0=time.perf_counter()
 for k in range(3):
  ix=fold!=k;jx=fold==k;(z,),_,nm=svm_scores(x[tr[ix]],Y[ix],[x[tr[jx]]]);oof[jx]=z;constant+=nm
 (v,t),n,nm=svm_scores(x[tr],Y,[x[va],x[te]]);assert nm==0;fit_s=time.perf_counter()-t0;t0=time.perf_counter();models=stack(oof,v,t,Y,axis_ids,seed);stack_s=time.perf_counter()-t0;models['flat_svm']=(v,t,0);allout={};alltruth=[Yt[:,axis_ids==j]for j in range(len(AXES))];trueaxes=np.column_stack([a.any(axis=1)for a in alltruth]);multi=trueaxes.sum(axis=1)>=2
 for panel in ('known_only','supported_unknown'):
  panelout={};preds={}
  for mode,(vv,tt,size)in models.items():
   pred=np.zeros_like(Yt);out=[]
   for j,(L,cs,rc,(uv,ut))in enumerate(zip(labs,known,rare,unknown)):
    ix=axis_ids==j;ri=int(np.where(cs==rc)[0][0])if rc is not None else None;cut,meta=calibrate(vv[:,ix],Yv[:,ix],L[np.ix_(va,uv)],panel=='supported_unknown');pred[:,ix]=tt[:,ix]>=cut;out.append(dict(axis=AXES[j],known_labels=len(cs),rare_support=8 if rc is not None else None,calibration=meta,threshold=None if not np.isfinite(cut)else cut,metrics=metric(pred[:,ix],Yt[:,ix],L[np.ix_(te,ut)].any(axis=1),ri)))
   corr_axes=np.column_stack([(pred[:,axis_ids==j]&Yt[:,axis_ids==j]).any(axis=1)for j in range(len(AXES))]);payload=int(n+size+idf.idf_.nbytes+axis_ids.nbytes);assert payload<=CAP
   panelout[mode]=dict(axes=out,micro_f1=float(f1_score(Yt,pred,average='micro',zero_division=0)),macro_f1=float(f1_score(Yt,pred,average='macro',zero_division=0)),multi_axis_two=float(np.mean(corr_axes[multi].sum(axis=1)>=2)),multi_axis_n=int(multi.sum()),false_extra=float(np.mean(np.sum(pred&~Yt,axis=1))),any_known_correct=float(np.mean((pred&Yt).any(axis=1)[Yt.any(axis=1)])),payload=payload);preds[mode]=pred
  rare_cols=np.zeros(Y.shape[1],bool)
  for j,rc in enumerate(rare):
   if rc is not None:rare_cols[np.flatnonzero(axis_ids==j)[np.where(known[j]==rc)[0][0]]]=True
  anchor=preds['base_calibrated']&Yt&~rare_cols
  for mode,p in preds.items():panelout[mode]['old_anchor_total']=int(anchor.sum());panelout[mode]['old_retained']=int(np.sum(anchor&p))
  allout[panel]=panelout
 return dict(seed=seed,split=sp,panels=allout,svm_fit_score_s=fit_s,stack_fit_score_s=stack_s,constant_oof_heads=constant)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();docs,s,labs,prov=source(a.archive);h=HashingVectorizer(n_features=D,ngram_range=(1,2),alternate_sign=False,norm=None,stop_words='english',dtype=np.float64).transform(docs);del docs;print('SOURCE',prov,flush=True);rows=[]
 for seed in SEEDS:
  r=run(h,s,labs,seed);rows.append(r);print(seed,r['split'],{p:{m:round(v['micro_f1'],4)for m,v in r['panels'][p].items()}for p in r['panels']},flush=True)
 a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
