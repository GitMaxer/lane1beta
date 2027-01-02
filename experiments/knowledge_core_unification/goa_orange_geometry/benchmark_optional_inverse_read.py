"""Fresh strong canonical sparse base, CAL-qualified optional inverse read."""
import argparse,json,time,warnings
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from .contextual_relation_orientation import *
from .typed_inverse_role_action import inverse_permutation,support_mask,typed_predict
from .optional_inverse_read import support_closed,pre_gate,blend_admitted,random_mask
from .benchmark_contextual_relation_orientation import SparseBank,arr,digest,sparse_bytes
from .benchmark_local_contrastive_revision import timing
SEEDS=(490101,490103,490107,490109,490113,490127)
def sparse_choose(bank,X,y,Xc,yc,labels):
    opts=[];n=len(labels)
    for c in (.5,2.,8.):
        m=LinearSVC(C=c,dual='auto',max_iter=4000,tol=1e-4,random_state=1)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',category=ConvergenceWarning)
            ms,_=timing(lambda:m.fit(X,y),1)
        z=bank.score(Xc,n,m);q=metrics(z,yc,labels);opts.append((q['macro_f1'],c,m,ms,int(np.max(m.n_iter_))))
    _,c,m,ms,it=max(opts,key=lambda x:(x[0],-x[1]));bank.model=m
    return m,dict(C=c,converged=it<4000,ms=ms,bytes=bank.bytes(),class_count=len(m.classes_))
def read(bank,model,rows,mask,support):
    ids=np.flatnonzero(mask);n=len(support)
    if not len(ids):return np.empty((0,n)),dict(rows=0,label_scores=0,transform_ms=0.,score_ms=0.,sparse_bytes=0,logit_bytes=0)
    ms,X=timing(lambda:bank.transform([rows[i].swapped()for i in ids]),1)
    ms2,z=timing(lambda:support_mask(bank.score(X,n,model),support),3)
    return z,dict(rows=len(ids),label_scores=len(ids)*n,transform_ms=ms,score_ms=ms2,sparse_bytes=sparse_bytes(X),logit_bytes=z.nbytes)
def eval_scores(z,base,y,rows,labels,p,support,mixed,readmask,cost,novel=None):
    a,b=typed_predict(z,p,support);q=np.zeros_like(z);q[np.arange(len(z)),b]=1.
    if z[~mixed].tobytes()!=base[~mixed].tobytes():raise AssertionError("unread or discarded row changed")
    m=metrics(z,y,labels);sw=metrics(q,p[y],labels)
    # Typed score permutation and stable canonical label action, no second
    # natural query observation or invented swapped annotation.
    zz=z[:,p].copy()
    if not np.array_equal(zz[:,p],z):raise AssertionError("inverse score action")
    return dict(natural=m,swap_action=sw,canonical_action_exact=len(z),outside_logits=int(np.sum(~mixed)*len(labels)),reads=int(readmask.sum()),mixed=int(mixed.sum()),cost=cost,
        novel=metrics(z[novel],y[novel],labels)if novel is not None and novel.any()else None)
def simple_features(rows):return np.stack([hashed(role_features(r,True),128)for r in rows])
def panel(train,test,labels,seed):
    bankrows,credit,cal,extra,held=partition(train,test,seed);fit=bankrows+credit;n=len(labels);p=inverse_permutation(labels)
    y,g=arr(fit,labels);by,bg=arr(bankrows,labels);cy,cg=arr(cal,labels);ey,eg=arr(extra,labels);hy,hg=arr(held,labels);qy,qg=arr(credit,labels)
    support=np.isin(np.arange(n),np.unique(y));bsupport=np.isin(np.arange(n),np.unique(by));closed=support_closed(support,p)
    start=time.perf_counter();bank=SparseBank(fit+[r.swapped()for r in fit],True);setup=(time.perf_counter()-start)*1e3
    Xc=bank.transform(cal);full,fullinfo=sparse_choose(bank,bank.fit[:len(fit)],y,Xc,cy,labels)
    bankmodel,bankinfo=sparse_choose(bank,bank.fit[:len(bankrows)],by,Xc,cy,labels)
    basec=support_mask(bank.score(Xc,n,full),support)
    qi=support_mask(bank.score(bank.fit[len(bankrows):len(fit)],n,bankmodel),bsupport)
    # Independent model CAL qualifies optional extra reading; source support must
    # be inverse-closed; always-sym audit still records counterfactual cost.
    invcal,calread=read(bank,full,cal,np.ones(len(cal),bool),support)
    qs=np.quantile(margins(basec),[.1,.25,.5]);basecm=metrics(basec,cy,labels);opts=[]
    if closed:
        for th in qs:
            for a in (.125,.25,.5):
                m=pre_gate(basec,float(th),a,closed)
                for mode in ('all','stronger_disagree','agree'):
                    z,mix=blend_admitted(basec,m,invcal[m],p,support,a,mode);q=metrics(z,cy,labels)
                    groups=len(set(cg[m]));sg=metrics(z[m],cy[m],labels)['macro_f1']-metrics(basec[m],cy[m],labels)['macro_f1']if m.any()else 0.
                    opts.append(dict(threshold=float(th),alpha=a,mode=mode,macro_f1=q['macro_f1'],accuracy=q['accuracy'],reads=int(m.sum()),mixed=int(mix.sum()),groups=groups,
                        gain=q['macro_f1']-basecm['macro_f1'],subgroup_gain=sg,qualified=bool(groups>=20 and q['macro_f1']-basecm['macro_f1']>=.005 and q['accuracy']>=basecm['accuracy'] and sg>=.01)))
    good=[v for v in opts if v['qualified']]
    chosen=max(good,key=lambda v:(v['macro_f1'],v['accuracy'],-v['reads'],-v['alpha']))if good else dict(threshold=-1.,alpha=0.,mode='all',qualified=False,reason='no_calibration_utility'if closed else'inverse_support_not_closed')
    # Simple equal-structure lexical fallback trained on credit, disjoint bank
    # labels in its base predictions; full base used at CAL/HELD.
    qc=(margins(qi)<=np.quantile(margins(qi),.5))&bsupport[qy];Q=simple_features([r for r,k in zip(credit,qc)if k]);C=simple_features(cal)
    simple_opts=[]
    for reg in (.01,.1,1.):
        ms,(t,info)=timing(lambda:fit_logit(Q,qi[qc],qy[qc],qg[qc],reg,n),1)
        d=residual(C,t,n)
        for th in qs:
            for a in (0.,.25,.5,1.):
                z,mx=gated(basec,d,float(th),a);q=metrics(z,cy,labels);simple_opts.append((q['macro_f1'],q['accuracy'],-int(mx.sum()),reg,float(th),a,t,info,ms))
    pick=max(simple_opts,key=lambda v:(v[0],v[1],v[2],-v[5]));_,_,_,reg,th,alpha,t,info,ms=pick
    simple=dict(reg=reg,threshold=th,alpha=alpha,bytes=t.nbytes,fit_info=info,fit_ms=ms,credit_rows=int(qc.sum()),unsupported_credit=int(np.sum(~bsupport[qy])))
    rec={};choices={}
    heads={t for r in fit for t in (r.e1[-1],r.e2[-1])}
    for sp,rows,yy,base,preinv in [('cal',cal,cy,basec,invcal),('extra',extra,ey,None,None),('held',held,hy,None,None)]:
        novel=np.array([r.e1[-1]not in heads and r.e2[-1]not in heads for r in rows])
        if base is None:
            bms,X=timing(lambda:bank.transform(rows),1);sms,base=timing(lambda:support_mask(bank.score(X,n,full),support),3)
        else:bms=0.;sms=0.
        rec[sp]=dict(base_cost=dict(transform_ms=bms,score_ms=sms),arms={})
        null=np.zeros(len(rows),bool);z=base.copy();rec[sp]['arms']['base']=eval_scores(z,base,yy,rows,labels,p,support,null,null,dict(rows=0,label_scores=0),novel)
        # Each held arm actually issues only the selected inverse subset read.
        gm=pre_gate(base,chosen['threshold'],chosen['alpha'],closed)
        fq=pre_gate(base,float(qs[1]),.25,closed)
        rngseed=seed+{'cal':1,'extra':2,'held':3}[sp]*991
        for name,m,a,mode in [('selected',gm,chosen['alpha'],chosen['mode']),('random_selected',random_mask(len(rows),int(gm.sum()),rngseed),chosen['alpha'],chosen['mode']),
                             ('fixed_quarter',fq,.25,'all'),('random_quarter',random_mask(len(rows),int(fq.sum()),rngseed+17),.25,'all')]:
            if preinv is None:b,cost=read(bank,full,rows,m,support)
            else:b=preinv[m];cost=dict(rows=int(m.sum()),label_scores=int(m.sum())*n,calibration_precomputed=True)
            z,mix=blend_admitted(base,m,b,p,support,a,mode);rec[sp]['arms'][name]=eval_scores(z,base,yy,rows,labels,p,support,mix,m,cost,novel)
        allm=np.ones(len(rows),bool)
        if preinv is None:b,cost=read(bank,full,rows,allm,support)
        else:b=preinv;cost=dict(rows=len(rows),label_scores=len(rows)*n,calibration_precomputed=True)
        a,b2=0.5*(base+b[:,p]),b[:,p]
        z=support_mask(a,support);rec[sp]['arms']['always_sym']=eval_scores(z,base,yy,rows,labels,p,support,allm,allm,cost,novel)
        # Raw OOD inverse marker scoring diagnostic, not canonical action.
        raw=support_mask(b,support[p]);pred=np.argmax(base,axis=1);rec[sp]['raw_inverse']=dict(metrics=metrics(raw,p[yy],labels),prediction_equiv=int(np.sum(np.argmax(raw,axis=1)==p[pred])))
        # Simple source hash residual only computes extra lexical features for
        # low-margin rows that are actually admitted; no extra inverse score.
        sm=pre_gate(base,th,alpha,True);z=base.copy();s_ms=0.;dms=0.;fb=0
        if sm.any():
            s_ms,F=timing(lambda:simple_features([r for r,k in zip(rows,sm)if k]),1);dms,d=timing(lambda:residual(F,t,n),3);z[sm]+=alpha*d;z=support_mask(z,support);fb=F.nbytes
        rec[sp]['arms']['simple']=eval_scores(z,base,yy,rows,labels,p,support,sm,np.zeros(len(rows),bool),dict(rows=0,label_scores=0,feature_rows=int(sm.sum()),feature_ms=s_ms,score_ms=dms,feature_bytes=fb),novel)
    calread['actual_class_scores']=calread['rows']*len(full.classes_)
    for block in rec.values():
        for a in block['arms'].values():a['cost']['actual_class_scores']=a['cost']['rows']*len(full.classes_)
    strong=max(('base','always_sym','random_selected','fixed_quarter','random_quarter','simple'),key=lambda k:rec['cal']['arms'][k]['natural']['macro_f1'])
    def gate(k,sp):
        a,b=rec[sp]['arms']['selected']['natural'],rec[sp]['arms'][k]['natural'];v=a['macro_f1']-b['macro_f1'];acc=a['accuracy']-b['accuracy'];return dict(f1_gain=v,accuracy_gain=acc,pass_gate=bool(v>=.01 and acc>=.01))
    checks={k:{s:gate(k,s)for s in ('cal','extra','held')}for k in ('base',strong)}
    return dict(seed=seed,counts=[len(r)for r in (fit,cal,extra,held)],digests=[digest(r)for r in (fit,cal,extra,held)],unsupported=[labels[i]for i in np.flatnonzero(~support)],support_closed=closed,
        chosen=chosen,all_cal=opts,calibration_inverse_read=calread,thresholds=qs.tolist(),simple=simple,strong=strong,checks=checks,joint=bool(chosen['qualified']and all(v['held']['pass_gate']for v in checks.values())),
        records=rec,base_model=fullinfo,bank_training_model=bankinfo,setup_ms=setup,fit_union_sparse_bytes=sparse_bytes(bank.fit))
def run(path,out):
    train,test=load(path);labels=sorted({r.label for r in train});rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if any(r['seed']==seed for r in rows):continue
        t=time.perf_counter();r=panel(train,test,labels,seed);r['wall_seconds']=time.perf_counter()-t;rows.append(r)
        out.write_text(json.dumps(dict(archive=ARCHIVE,train=TRAIN,test=TEST,key=KEY,labels=labels,panels=rows),separators=(',',':'),allow_nan=False))
        print(seed,r['support_closed'],r['chosen'],r['checks'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--semeval',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.semeval,p.out)
