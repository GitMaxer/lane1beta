"""Fresh natural FIT/CAL with derived role action, untouched official held & artificial swap."""
import argparse,json,time,warnings
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from .contextual_relation_orientation import *
from .typed_inverse_role_action import *
from .benchmark_contextual_relation_orientation import SparseBank,arr,digest,sparse_bytes
from .benchmark_local_contrastive_revision import timing
SEEDS=(480101,480103,480107,480109,480113,480127)
REGS=(.01,.1,1.)
def arrays(rows,mode):
    if mode=='tied_geometry':return np.stack([dense(r,'geometry')for r in rows])
    if mode=='tied_flat':return np.stack([flat_odd(r)for r in rows])
    if mode=='compact_geometry':return np.stack([fold(dense(r,'geometry'))for r in rows])
    if mode=='compact_rolehash':return np.stack([fold(dense(r,'rolehash'))for r in rows])
    raise ValueError("known action feature")
def evaluate(a,b,y,sy,p,labels,support,novel=None):
    # Raw orientation scores are explicitly supported according to marker order.
    a=support_mask(a,support);b=support_mask(b,support[p])
    ap=np.argmax(a,axis=1);bp=np.argmax(b,axis=1)
    eq=np.all(b==a[:,p],axis=1);tie=(a==np.max(a,axis=1)[:,None]).sum(axis=1)>1
    # Stable canonical label choice followed by typed inverse action handles
    # tied scores without an order-dependent independent argmax on the swap.
    ay,by=typed_predict(a,p,support);action=None
    if eq.all():
        q=np.zeros_like(b);q[np.arange(len(q)),by]=1.;action=metrics(q,sy,labels)
    return dict(natural=metrics(a,y,labels),swap=metrics(b,sy,labels),novel=metrics(a[novel],y[novel],labels)if novel is not None and novel.any()else None,
        exact_logits=int(eq.sum()),bitwise_logits=int(np.sum(np.all(np.ascontiguousarray(b,dtype=np.float64).view(np.uint64)==np.ascontiguousarray(a[:,p],dtype=np.float64).view(np.uint64),axis=1))),max_logit_diff=float(np.max(abs(b-a[:,p]))),pred_equiv=int(np.sum(bp==p[ap])),n=len(a),
        natural_ties=int(tie.sum()),independent_argmax_tie_mismatch=int(np.sum(eq&(bp!=p[ap]))),canonical_action_pred_equiv=int(eq.sum()),canonical_action_swap=action)
def sparse_models(fit,cal,unc,held,labels,support):
    sw=[r.swapped()for r in fit];cf=fit+sw;y,g=arr(fit,labels);ys,gs=arr(sw,labels);cy,_=arr(cal,labels)
    start=time.perf_counter();bank=SparseBank(cf,True);setup=(time.perf_counter()-start)*1e3
    xcal=bank.transform(cal);xcs=bank.transform([r.swapped()for r in cal]);xu=bank.transform(unc);xus=bank.transform([r.swapped()for r in unc]);ht,xh=timing(lambda:bank.transform(held),1);hst,xhs=timing(lambda:bank.transform([r.swapped()for r in held]),1)
    n=len(labels);p=inverse_permutation(labels);rec={};mods={}
    for mode in ('natural','augmented'):
        X=bank.fit[:len(fit)] if mode=='natural'else bank.fit
        Y=y if mode=='natural'else np.r_[y,ys]
        w=np.ones(len(Y))if mode=='natural'else np.full(len(Y),.5)
        opts=[]
        for c in (.5,2.,8.):
            m=LinearSVC(C=c,dual='auto',max_iter=4000,tol=1e-4,random_state=1)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=ConvergenceWarning)
                ms,_=timing(lambda:m.fit(X,Y,sample_weight=w),1)
            a=bank.score(xcal,n,m);s=support_mask(a,support);q=metrics(s,cy,labels)
            opts.append((q['macro_f1'],c,m,ms,int(np.max(m.n_iter_))))
        _,c,m,ms,it=max(opts,key=lambda x:(x[0],-x[1]));mods[mode]=m
        # Core sparse classifier memory, same vectorizer/IDF in both arms.
        bank.model=m;rec[mode]=dict(C=c,fit_ms=ms,converged=it<4000,bytes=bank.bytes(),class_count=len(m.classes_),
            all_cal=[dict(C=o[1],f1=o[0],steps=o[4])for o in opts],fit_rows=len(Y),derived_rows=0 if mode=='natural'else len(fit),source_weight=float(w.sum()))
    scores={}
    for name,m in mods.items():
        scores[name]={}
        for sp,A,B in [('cal',xcal,xcs),('unc',xu,xus),('held',xh,xhs)]:
            ms,(a,b)=timing(lambda:(bank.score(A,n,m),bank.score(B,n,m)),5)
            ms1,_=timing(lambda:bank.score(A,n,m),5)
            scores[name][sp]=(a,b);rec[name][sp+'_two_pass_ms']=ms;rec[name][sp+'_one_pass_ms']=ms1
    return scores,rec,dict(setup_ms=setup,fit_union_sparse_bytes=sparse_bytes(bank.fit),held_sparse_bytes=sparse_bytes(xh),held_swap_sparse_bytes=sparse_bytes(xhs),held_transform_ms=ht,held_swap_transform_ms=hst,vocab=len(bank.v.vocabulary_),kept=len(bank.keep))
def panel(train,test,labels,seed):
    bank,credit,cal,unc,held=partition(train,test,seed);fit=bank+credit
    y,g=arr(fit,labels);cy,cg=arr(cal,labels);uy,ug=arr(unc,labels);hy,hg=arr(held,labels);csy,_=arr([r.swapped()for r in cal],labels);usy,_=arr([r.swapped()for r in unc],labels);hsy,_=arr([r.swapped()for r in held],labels)
    p=inverse_permutation(labels);support=np.isin(np.arange(len(labels)),np.unique(y));n=len(labels)
    if not np.array_equal(csy,p[cy])or not np.array_equal(hsy,p[hy]):raise AssertionError("typed direction mapping")
    heads={t for r in fit for t in (r.e1[-1],r.e2[-1])};novel=np.array([r.e1[-1]not in heads and r.e2[-1]not in heads for r in held])
    scores,sparseinfo,sparseres=sparse_models(fit,cal,unc,held,labels,support)
    rec={}
    for mode,z in scores.items():
        for path in ('raw','canonical','symmetrize'):
            r=dict(bytes=sparseinfo[mode]['bytes'],core=sparseinfo[mode])
            for sp,yy,sy in [('cal',cy,csy),('unc',uy,usy),('held',hy,hsy)]:
                a,b=z[sp]
                if path!='raw':a,b=typed_pair(a,b,p,support,path)
                r[sp]=evaluate(a,b,yy,sy,p,labels,support,novel if sp=='held'else None)
            rec['sparse_'+mode+'_'+path]=r
    # Dense feature preparation, natural source and derived swap explicitly.
    dense_res={}
    for mode in ('tied_geometry','tied_flat','compact_geometry','compact_rolehash'):
        X=arrays(fit,mode);Xs=arrays([r.swapped()for r in fit],mode);C=arrays(cal,mode);Cs=arrays([r.swapped()for r in cal],mode)
        # Model choices all before held features are encoded.
        options={}
        if mode.startswith('tied'):
            opts=[]
            for reg in REGS:
                ms,(t,info)=timing(lambda:fit_tied(X,y,g,p,support,reg),1)
                a=support_mask(tied_logits(C,t,p),support);q=metrics(a,cy,labels);opts.append((q['macro_f1'],reg,t,info,ms))
            _,reg,t,info,ms=max(opts,key=lambda a:(a[0],a[1]));ms2,(t,info2)=timing(lambda:fit_tied(X,y,g,p,support,reg,initial=t,maxiter=300),1)
            options['natural']=(t,dict(reg=reg,fit_ms=ms+ms2,fit_info=info2,bytes=t.nbytes,fit_feature_bytes=X.nbytes,action_loss_parity=action_loss_parity(X,t,y,p,support),feature_swap_error=float(np.max(abs(Xs-np.c_[X[:,:D],-X[:,D:]])))))
        else:
            for kind in ('natural','augmented'):
                A=X if kind=='natural'else np.r_[X,Xs];Y=y if kind=='natural'else np.r_[y,p[y]];G=g if kind=='natural'else np.r_[g,g]
                B=np.zeros((len(A),n));B[:len(X),~support]=-1e6
                if kind=='augmented':B[len(X):,~support[p]]=-1e6
                opts=[]
                for reg in REGS:
                    ms,(t,info)=timing(lambda:fit_logit(A,B,Y,G,reg,n),1)
                    a=support_mask(residual(C,t,n),support);q=metrics(a,cy,labels);opts.append((q['macro_f1'],reg,t,info,ms))
                _,reg,t,info,ms=max(opts,key=lambda a:(a[0],a[1]));ms2,(t,info2)=timing(lambda:fit_logit(A,B,Y,G,reg,n,initial=t,maxiter=300),1)
                options[kind]=(t,dict(reg=reg,fit_ms=ms+ms2,fit_info=info2,bytes=t.nbytes,fit_feature_bytes=A.nbytes))
        # HELD features after model selection.
        U=arrays(unc,mode);Us=arrays([r.swapped()for r in unc],mode);hms,H=timing(lambda:arrays(held,mode),1);hsms,Hs=timing(lambda:arrays([r.swapped()for r in held],mode),1);dense_res[mode]=dict(held_feature_bytes=H.nbytes,held_swap_feature_bytes=Hs.nbytes,held_feature_ms=hms,held_swap_feature_ms=hsms)
        for kind,(t,info)in options.items():
            f=(lambda a:tied_logits(a,t,p))if mode.startswith('tied')else(lambda a:residual(a,t,n))
            for path in ('raw','canonical','symmetrize'):
                r=dict(info)
                for sp,A,B,yy,sy in [('cal',C,Cs,cy,csy),('unc',U,Us,uy,usy),('held',H,Hs,hy,hsy)]:
                    a,b=f(A),f(B)
                    if path!='raw':a,b=typed_pair(a,b,p,support,path)
                    r[sp]=evaluate(a,b,yy,sy,p,labels,support,novel if sp=='held'else None)
                r['held_prepared_one_ms']=timing(lambda:f(H),5)[0];r['held_prepared_two_ms']=timing(lambda:(f(H),f(Hs)),5)[0]
                rec[mode+'_'+kind+'_'+path]=r
    primary='tied_geometry_natural_raw'
    equal=max([k for k in rec if k.startswith(('tied_flat','compact_geometry','compact_rolehash'))],key=lambda k:(rec[k]['cal']['natural']['macro_f1'],-rec[k]['bytes']))
    strong=max([k for k in rec if k.startswith('sparse_')and not k.endswith('_raw')],key=lambda k:rec[k]['cal']['natural']['macro_f1'])
    def gate(ctrl,sp):
        a,b=rec[primary][sp]['natural'],rec[ctrl][sp]['natural'];v=a['macro_f1']-b['macro_f1'];acc=a['accuracy']-b['accuracy'];return dict(f1_gain=v,accuracy_gain=acc,pass_gate=bool(v>=.01 and acc>=.01))
    checks={k:{s:gate(k,s)for s in ('cal','held')}for k in (equal,strong)}
    heads={t for r in fit for t in (r.e1[-1],r.e2[-1])};novel=np.array([r.e1[-1]not in heads and r.e2[-1]not in heads for r in held])
    # Held novel subgroup for strong sparse canonical; no new model selection.
    sn=strong.split('_')[1];path=strong.split('_')[2];a,b=scores[sn]['held'];a,b=typed_pair(a,b,p,support,path)
    return dict(seed=seed,counts=[len(r)for r in (fit,cal,unc,held)],digests=[digest(r)for r in (fit,cal,unc,held)],unsupported=[labels[i]for i in np.flatnonzero(~support)],fit_derived=len(fit),
        primary=primary,equal=equal,strong=strong,checks=checks,joint=bool(all(q['pass_gate']for a in checks.values()for q in a.values())and rec[primary]['held']['canonical_action_pred_equiv']==len(held)),
        held_novel=int(novel.sum()),strong_novel=metrics(a[novel],hy[novel],labels)if novel.any()else None,arms=rec,sparse_resources=sparseres,dense_resources=dense_res)
def run(path,out,only_seed=None):
    train,test=load(path);labels=sorted({r.label for r in train});rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if only_seed is not None and seed!=only_seed:continue
        if any(r['seed']==seed for r in rows):continue
        t=time.perf_counter();r=panel(train,test,labels,seed);r['wall_seconds']=time.perf_counter()-t;rows.append(r)
        out.write_text(json.dumps(dict(archive=ARCHIVE,train=TRAIN,test=TEST,key=KEY,labels=labels,panels=rows),separators=(',',':'),allow_nan=False))
        print(seed,r['checks'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--semeval',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--seed',type=int);p=a.parse_args();run(p.semeval,p.out,p.seed)
