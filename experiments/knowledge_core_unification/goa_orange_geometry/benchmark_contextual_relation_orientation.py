"""Fresh SemEval directed relation-in-context composition with separate uncertainty CAL."""
import argparse,json,time,hashlib,warnings
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
import sklearn
from .contextual_relation_orientation import *
from .benchmark_local_contrastive_revision import timing
SEEDS=(470101,470103,470107,470109,470113,470127)
REGS=(.01,.1,1.)
def arr(rows,labels):
    return np.array([labels.index(r.label)for r in rows],int),np.array([r.pair for r in rows])
def digest(rows):
    a=np.asarray([r.id for r in rows],'<i8')
    return hashlib.sha256(a.tobytes()).hexdigest()
def sparse_bytes(x):return x.data.nbytes+x.indices.nbytes+x.indptr.nbytes
class SparseBank:
    def __init__(self,rows,role):
        self.role=role;self.v=DictVectorizer(sparse=True);self.t=TfidfTransformer(sublinear_tf=True,norm='l2')
        X=self.v.fit_transform([role_features(r,role)for r in rows]);self.keep=np.flatnonzero(np.asarray((X>0).sum(axis=0)).ravel()>=2)
        self.fit=self.t.fit_transform(X[:,self.keep]);self.model=None
    def transform(self,rows):return self.t.transform(self.v.transform([role_features(r,self.role)for r in rows])[:,self.keep])
    def score(self,X,nlabels,model=None):
        m=self.model if model is None else model
        z=np.full((X.shape[0],nlabels),-1e6);z[:,m.classes_]=m.decision_function(X);return z
    def bytes(self):
        # Vocabulary retained even if feature column removed; logical key,index, IDF, keep index plus weights.
        return sum(len(k.encode())+8 for k in self.v.vocabulary_)+self.keep.nbytes+self.t.idf_.nbytes+self.model.coef_.nbytes+self.model.intercept_.nbytes
    def choose(self,y,cal,ycal,labels):
        opts=[]
        # Initial dense-LBFGS sparse optimizer proved too expensive before any
        # held panel. Use strong sparse primal/dual SVM and SAGA logistic,
        # selected only on independent model CAL. No data/gate change.
        for kind in ('svm','saga'):
            for c in (.5,2.,8.):
                model=LinearSVC(C=c,dual='auto',max_iter=4000,tol=1e-4,random_state=1)if kind=='svm'else LogisticRegression(C=c,solver='saga',max_iter=100,tol=1e-3,random_state=1)
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',category=ConvergenceWarning)
                    ms,_=timing(lambda:model.fit(self.fit,y),1)
                s=self.score(cal,len(labels),model);q=metrics(s,ycal,labels)
                it=int(np.max(model.n_iter_));limit=4000 if kind=='svm'else 100
                opts.append((q['macro_f1'],c,model,ms,it,kind,it<limit))
        _,c,self.model,ms,it,kind,conv=max(opts,key=lambda x:(x[0],-x[1]));return dict(C=c,solver=kind,ms=ms,iter=it,converged=conv,fit_bytes=sparse_bytes(self.fit),vocab=len(self.v.vocabulary_),kept=len(self.keep),bytes=self.bytes(),all_cal=[dict(C=o[1],f1=o[0],steps=o[4],solver=o[5],converged=o[6])for o in opts])
def dense_array(rows,mode):
    return np.stack([dense(r,mode)for r in rows])
def select_gate(base,d,y,labels,qs):
    opts=[]
    for th in qs:
        for a in (0.,.25,.5,1.):
            s,g=gated(base,d,float(th),a);z=metrics(s,y,labels)
            opts.append(dict(f1=z['macro_f1'],accuracy=z['accuracy'],threshold=float(th),alpha=a,admitted=int(g.sum())))
    return max(opts,key=lambda r:(r['f1'],r['accuracy'],-r['admitted'],-r['alpha']))
def fit_dense(X,B,y,g,cal,C,ycal,labels,qs=None):
    opts=[];n=len(labels)
    for reg in REGS:
        ms,(t,info)=timing(lambda:fit_logit(X,B,y,g,reg,n),1)
        z=residual(cal,t,n)
        if qs is None:
            v=metrics(C+z,ycal,labels);sel=dict(f1=v['macro_f1'],accuracy=v['accuracy'])
        else:sel=select_gate(C,z,ycal,labels,qs)
        opts.append((sel,reg,t,info,ms))
    sel,reg,t,info,ms=max(opts,key=lambda q:(q[0]['f1'],q[0]['accuracy'],-q[1]))
    ms2,(t,info2)=timing(lambda:fit_logit(X,B,y,g,reg,n,initial=t,maxiter=300),1)
    if qs is not None:sel=select_gate(C,residual(cal,t,n),ycal,labels,qs)
    return t,dict(reg=reg,choice=sel,fit_ms=ms+ms2,fit_info=info2,bytes=t.nbytes,all_cal=[dict(reg=q[1],**q[0])for q in opts])
def panel(train,test,labels,seed):
    bank,credit,cal,unc,held=partition(train,test,seed);parts=(bank,credit,cal,unc,held);names=('bank','credit','cal','unc','held')
    y={};g={}
    for n,r in zip(names,parts):y[n],g[n]=arr(r,labels)
    n=len(labels)
    # All model and gate choices use bank/credit/model CAL only.
    sparse={};mix={};model_infos={}
    for name,rows,yy,role in [('bank_role',bank,y['bank'],True),('bank_unordered',bank,y['bank'],False),('full_role',bank+credit,np.r_[y['bank'],y['credit']],True)]:
        ms,b=timing(lambda:SparseBank(rows,role),1);Xc=b.transform(cal);info=b.choose(yy,Xc,y['cal'],labels);sparse[name]=b;model_infos[name]=dict(info,setup_ms=ms);print('sparse-ready',seed,name,info['solver'],info['C'],flush=True)
    for name,b in sparse.items():
        mix[name]={}
        for sp,rows in zip(names[:3],parts[:3]):
            ms,X=timing(lambda:b.transform(rows),1);ms2,s=timing(lambda:b.score(X,n),3)
            mix[name][sp]=s;model_infos[name][sp+'_sparse_bytes']=sparse_bytes(X);model_infos[name][sp+'_score_ms']=ms+ms2
    basis={};db={}
    for mode in ('geometry','flat','rolehash'):
        basis[mode]={};db[mode]={}
        for sp,rows in zip(names[:3],parts[:3]):
            ms,a=timing(lambda:dense_array(rows,mode),1);basis[mode][sp]=a;db[mode][sp]=dict(ms=ms,bytes=a.nbytes)
    B=mix['bank_role'];m=margins(B['credit']);qs=np.quantile(m,[.1,.25,.5]);low=m<=qs[-1];yy=y['credit'][low];gg=g['credit'][low];sh=permute_labels(yy,seed+61)
    unsupported=np.setdiff1d(np.arange(n),np.unique(np.r_[y['bank'],y['credit']]))
    def direct_base(size):
        z=np.zeros((size,n));z[:,unsupported]=-1e6;return z
    models={};recs={}
    for mode in ('geometry','flat','rolehash'):
        for kind in (('actual','sham')if mode=='geometry'else('actual',)):
            t,info=fit_dense(basis[mode]['credit'][low],B['credit'][low],yy if kind=='actual'else sh,gg,basis[mode]['cal'],B['cal'],y['cal'],labels,qs)
            name=mode+'_'+kind;models[name]=(mode,t,info['choice']);recs[name]=info
        # Direct compact model without sparse baseline, same features/coefficients.
        X=np.concatenate((basis[mode]['bank'],basis[mode]['credit']));Y=np.r_[y['bank'],y['credit']];G=np.r_[g['bank'],g['credit']]
        t,info=fit_dense(X,direct_base(len(X)),Y,G,basis[mode]['cal'],direct_base(len(cal)),y['cal'],labels)
        name=mode+'_direct';models[name]=(mode,t,None);recs[name]=info
    cs={k:v['cal']for k,v in mix.items()}
    for name,(mode,t,sel)in models.items():
        z=residual(basis[mode]['cal'],t,n);cs[name]=z+direct_base(len(z)) if sel is None else gated(B['cal'],z,sel['threshold'],sel['alpha'])[0]
    for k in cs:recs.setdefault(k,{}).update(cal=metrics(cs[k],y['cal'],labels))
    primary='geometry_actual';ctrl=max(('flat_actual','rolehash_actual','geometry_sham'),key=lambda k:recs[k]['cal']['macro_f1'])
    strong=max(('bank_role','bank_unordered','full_role','geometry_direct','flat_direct','rolehash_direct'),key=lambda k:recs[k]['cal']['macro_f1'])
    # Official held and independent uncertainty CAL accessed after selection.
    for name,b in sparse.items():
        for sp,rows in zip(names[3:],parts[3:]):
            ms,X=timing(lambda:b.transform(rows),1);ms2,s=timing(lambda:b.score(X,n),3)
            mix[name][sp]=s;model_infos[name][sp+'_sparse_bytes']=sparse_bytes(X);model_infos[name][sp+'_score_ms']=ms+ms2
    swap=[r.swapped()for r in held];sy,_=arr(swap,labels)
    for name,b in sparse.items():
        X=b.transform(swap);mix[name]['swap']=b.score(X,n)
    for mode in basis:
        for sp,rows in [('unc',unc),('held',held),('swap',swap)]:
            ms,a=timing(lambda:dense_array(rows,mode),1);basis[mode][sp]=a;db[mode][sp]=dict(ms=ms,bytes=a.nbytes)
    scores={name:dict(v)for name,v in mix.items()};gates={name:{}for name in scores}
    for name,(mode,t,sel)in models.items():
        scores[name]={};gates[name]={}
        for sp in (*names,'swap'):
            z=residual(basis[mode][sp],t,n)
            if sel is None:scores[name][sp]=z+direct_base(len(z));gates[name][sp]=np.ones(len(z),bool)
            else:scores[name][sp],gates[name][sp]=gated(B[sp],z,sel['threshold'],sel['alpha'])
        if sel is None:recs[name]['held_prepared_score_ms']=timing(lambda:residual(basis[mode]['held'],t,n),5)[0]
        else:recs[name]['held_prepared_score_ms']=timing(lambda:gated(B['held'],residual(basis[mode]['held'],t,n),sel['threshold'],sel['alpha']),5)[0]
    heads={t for r in bank+credit for t in (r.e1[-1],r.e2[-1])}
    bothnew=np.array([r.e1[-1]not in heads and r.e2[-1]not in heads for r in held]);bothseen=np.array([r.e1[-1]in heads and r.e2[-1]in heads for r in held])
    swap_idx=np.array([labels.index(RelationRow(0,(),('a',),(),('b',),(),k).swapped().label)for k in labels])
    actual_dir=np.array([r.label!='Other'for r in held])
    for name,z in scores.items():
        rec=recs[name];rec.update(known_bank=metrics(z['bank'],y['bank'],labels),known_credit=metrics(z['credit'],y['credit'],labels),held=metrics(z['held'],y['held'],labels),
            held_both_novel=metrics(z['held'][bothnew],y['held'][bothnew],labels)if bothnew.any()else None,
            held_both_seen=metrics(z['held'][bothseen],y['held'][bothseen],labels)if bothseen.any()else None,
            held_mixed=metrics(z['held'][~bothnew&~bothseen],y['held'][~bothnew&~bothseen],labels)if np.any(~bothnew&~bothseen)else None)
        pred=np.argmax(z['held'],axis=1);spred=np.argmax(z['swap'],axis=1)
        rec['swap']=dict(metrics=metrics(z['swap'],sy,labels),equivariance_all=float(np.mean(spred==swap_idx[pred])),equivariance_directed=float(np.mean(spred[actual_dir]==swap_idx[pred[actual_dir]])))
        u=conformal_fit(z['unc'],y['unc'],g['unc']);rec['uncertainty']=dict(fit=u,held=conformal_eval(z['held'],y['held'],g['held'],u['threshold']),unc=conformal_eval(z['unc'],y['unc'],g['unc'],u['threshold']))
        if name in models:rec.update(held_admitted=int(gates[name]['held'].sum()),held_outside_logits=int(np.sum(~gates[name]['held'])*n),cal_admitted=int(gates[name]['cal'].sum()))
        else:rec.update(model_info=model_infos[name])
    def check(c,sp):
        a,b=recs[primary][sp],recs[c][sp];f=a['macro_f1']-b['macro_f1'];acc=a['accuracy']-b['accuracy'];wins=sum(a['per_label'][k]['f1']>b['per_label'][k]['f1']for k in labels if k!='Other')
        return dict(f1_gain=f,accuracy_gain=acc,label_wins=wins,pass_gate=bool(f>=.01 and acc>=.01 and wins>=12))
    checks={k:{s:check(k,s)for s in ('cal','held')}for k in (ctrl,strong)}
    hist=lambda a:np.bincount(a,minlength=n)/len(a)
    return dict(seed=seed,unsupported_fullfit=[labels[i]for i in unsupported],counts=[len(r)for r in parts],groups=[len(np.unique(g[k]))for k in names],digests=[digest(r)for r in parts],
         both_novel=int(bothnew.sum()),both_seen=int(bothseen.sum()),low_credit=int(low.sum()),sham_mismatch=int(np.sum(sh!=yy)),thresholds=qs.tolist(),
         label_shift_tv=float(.5*np.abs(hist(y['cal'])-hist(y['held'])).sum()),primary=primary,control=ctrl,strong=strong,checks=checks,joint=bool(all(q['pass_gate']for a in checks.values()for q in a.values())),arms=recs,dense_resources=db)
def run(path,out):
    train,test=load(path);labels=sorted({r.label for r in train});rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if any(r['seed']==seed for r in rows):continue
        t=time.perf_counter();r=panel(train,test,labels,seed);r['wall_seconds']=time.perf_counter()-t;rows.append(r)
        out.write_text(json.dumps(dict(archive=ARCHIVE,train=TRAIN,test=TEST,key=KEY,sklearn=sklearn.__version__,labels=labels,panels=rows),separators=(',',':'),allow_nan=False))
        print(seed,r['counts'],r['checks'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--semeval',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.semeval,a.out)
