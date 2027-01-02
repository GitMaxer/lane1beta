"""Frozen actual SemEval sparse typed classifier, strict certified winner."""
import argparse,json,time,zlib,hashlib
from pathlib import Path
import numpy as np
from .contextual_relation_orientation import load,partition,metrics,ARCHIVE,TRAIN,TEST,KEY
from .benchmark_contextual_relation_orientation import SparseBank,arr,digest,sparse_bytes
from .benchmark_optional_inverse_read import sparse_choose
from .typed_inverse_role_action import inverse_permutation,typed_predict,support_mask
from .benchmark_local_contrastive_revision import timing
from .compact_sparse_read import compress,score,fingerprint
SEEDS=(520101,520103,520107,520109,520113,520127)
CONFIGS=tuple((f'{m}_{b}',m,b)for m in ('int4','int8')for b in (128,512,2048))+(('float32_512','float32',512),)
def canonical_x(X):
    if X.has_canonical_format:return X
    X=X.copy();X.sum_duplicates();X.sort_indices();return X
def exact_scores(bank,X,m,n):return bank.score(X,n,m)
def check(bank,m,X,y,labels,base,p,support,cm,base_bytes,common,reps=3):
    n=len(labels);ms,a=timing(lambda:score(cm,X),reps)
    c=np.asarray(m.classes_,int);ref=base[:,c];lo=a.lower[:,c];hi=a.upper[:,c]
    escape=(ref<lo)|(ref>hi)
    exact=np.argmax(base,axis=1);raw=np.argmax(a.logits,axis=1)
    if np.any(escape)or np.any(a.certified&(a.winner!=exact)):raise AssertionError('false bound or certificate')
    if not np.array_equal(a.winner,raw):raise AssertionError('unsupported winner')
    unresolved=~a.certified;ids=np.flatnonzero(unresolved)
    winner=a.winner.copy();fallback_ms=0.
    if len(ids):
        fallback_ms,fb=timing(lambda:exact_scores(bank,X[ids],m,n),reps)
        winner[ids]=np.argmax(fb,axis=1)
    assert np.array_equal(winner,exact)
    # Canonical old role action: transport winner, intervals and class support,
    # no second query, no independent argmax tie decision in swapped order.
    zswap=a.logits[:,p].copy();lswap=a.lower[:,p].copy();uswap=a.upper[:,p].copy();sw=p[winner]
    assert np.array_equal(zswap[:,p],a.logits) and np.array_equal(lswap[:,p],a.lower) and np.array_equal(uswap[:,p],a.upper)
    assert np.array_equal(sw,typed_predict(base,p,support)[1])
    U=uswap[:,p[c]].copy();r=np.arange(len(X.indptr)-1);idx=np.argmax(a.logits[:,c],axis=1);U[r,idx]=-np.inf
    invcert=lswap[r,p[a.winner]]>np.max(U,axis=1)
    assert np.array_equal(invcert,a.certified)
    pred_logits=np.zeros_like(base);pred_logits[np.arange(len(y)),winner]=1
    return dict(rows=len(y),actual_class_scores=len(y)*len(c),certified=int(a.certified.sum()),coverage=float(a.certified.mean()),wrong_certified=int(np.sum(a.certified&(a.winner!=exact))),interval_checks=int(ref.size),interval_escapes=int(escape.sum()),max_abs_logit_error=float(np.max(abs(a.logits[:,c]-ref))),
        max_bound_width=float(np.max(hi-lo)),mean_bound_width=float(np.mean(hi-lo)),raw_winner_parity=int(np.sum(raw==exact)),fallback_rows=len(ids),fallback_actual_class_scores=len(ids)*len(c),fallback_ms=fallback_ms,score_ms=ms,total_score_with_fallback_ms=ms+fallback_ms,
        exact_policy_parity=int(np.sum(winner==exact)),canonical_inverse_exact=len(y),canonical_inverse_cert_exact=int(np.sum(invcert==a.certified)),natural_metrics=metrics(pred_logits,y,labels),
        compact_weight_bytes=cm.bytes,common_vocab_idf_bytes=common,compact_total_bytes=common+cm.bytes,baseline_total_bytes=base_bytes,all_resident_fallback_bytes=base_bytes+cm.bytes,
        working_upper_bytes=a.workspace_upper,returned_bytes=sum(v.nbytes for v in (a.logits,a.lower,a.upper,a.winner,a.certified)),csr_bytes=sparse_bytes(X))
def panel(train,test,labels,seed):
    bankrows,credit,cal,prec,held=partition(train,test,seed);fit=bankrows+credit;n=len(labels);p=inverse_permutation(labels)
    y,_=arr(fit,labels);cy,_=arr(cal,labels);py,pg=arr(prec,labels);hy,hg=arr(held,labels)
    start=time.perf_counter();bank=SparseBank(fit+[r.swapped()for r in fit],True);setup_ms=(time.perf_counter()-start)*1e3
    Xc=bank.transform(cal);m,info=sparse_choose(bank,bank.fit[:len(fit)],y,Xc,cy,labels)
    support=np.isin(np.arange(n),np.unique(y));assert np.array_equal(np.flatnonzero(support),m.classes_)
    base_bytes=bank.bytes();common=base_bytes-m.coef_.nbytes-m.intercept_.nbytes;refdigest=fingerprint(m.coef_,m.intercept_,m.classes_)
    # Freeze exact classifier and separate precision CAL from model choice.
    Xp=bank.transform(prec);Xh=bank.transform(held)
    Xp0,Xh0=Xp,Xh;Xp=canonical_x(Xp);Xh=canonical_x(Xh)
    pp=exact_scores(bank,Xp,m,n);hp=exact_scores(bank,Xh,m,n)
    origp=exact_scores(bank,Xp0,m,n);origh=exact_scores(bank,Xh0,m,n)
    assert np.array_equal(pp.argmax(1),origp.argmax(1)) and np.array_equal(hp.argmax(1),origh.argmax(1))
    basep,baseh=(timing(lambda:exact_scores(bank,X,m,n),5)[0]for X in (Xp,Xh))
    configs={};calresults={}
    for name,mode,b in CONFIGS:
        ms,cm=timing(lambda:compress(m.coef_,m.intercept_,m.classes_,n,mode,b),1);assert cm.source_digest==refdigest
        configs[name]=cm;calresults[name]=dict(check(bank,m,Xp,py,labels,pp,p,support,cm,base_bytes,common,2),compression_ms=ms)
    qualified=[k for k,v in calresults.items()if v['coverage']>=.995 and v['wrong_certified']==0 and v['interval_escapes']==0]
    choice=min(qualified,key=lambda k:(calresults[k]['compact_total_bytes'],calresults[k]['total_score_with_fallback_ms'],k))if qualified else None
    heldresults={}
    for k in sorted(set(('int4_512','int8_512','float32_512'))|({choice}if choice else set())):
        heldresults[k]=check(bank,m,Xh,hy,labels,hp,p,support,configs[k],base_bytes,common,3)
    # Exact cold compression is storage comparator, no claim zero resident
    # decoding cost. Weight+bias archived; common vocabulary/account unchanged.
    payload=m.coef_.tobytes()+m.intercept_.tobytes()
    ms,z=timing(lambda:zlib.compress(payload,level=3),1)
    dm,decoded=timing(lambda:zlib.decompress(z),3);assert decoded==payload
    w=np.frombuffer(decoded,dtype=np.float64,count=m.coef_.size).reshape(m.coef_.shape)
    b=np.frombuffer(decoded,dtype=np.float64,offset=m.coef_.nbytes)
    ex=Xh@w.T+b
    assert np.array_equal(ex,hp[:,m.classes_])
    selected=heldresults.get(choice)
    result=dict(seed=seed,groups=[len(set(r.pair for r in a))for a in (fit,cal,prec,held)],counts=[len(a)for a in (fit,cal,prec,held)],digests=[digest(a)for a in (fit,cal,prec,held)],unsupported=[labels[i]for i in np.flatnonzero(~support)],model=info,source_digest=refdigest,setup_ms=setup_ms,
        feature_count=m.coef_.shape[1],class_count=len(m.classes_),coef_bytes=m.coef_.nbytes,common_vocab_idf_bytes=common,baseline_total_bytes=base_bytes,base_precision_ms=basep,base_held_ms=baseh,base_precision_metrics=metrics(pp,py,labels),base_held_metrics=metrics(hp,hy,labels),
        sorted_csr_logit_max_difference=float(max(np.max(abs(pp-origp)),np.max(abs(hp-origh)))),precision_cal=calresults,chosen=choice,held=heldresults,
        exact_cold=dict(compressed_weight_bias_bytes=len(z),total_archive_bytes=common+len(z),compression_ms=ms,decompression_ms=dm,decoded_bytes=len(decoded),exact_score_parity=True),
        gate=bool(selected is not None and selected['coverage']>=.995 and selected['compact_total_bytes']<=.8*base_bytes and selected['wrong_certified']==0))
    return result
def run(path,out):
    train,test=load(path);labels=sorted({r.label for r in train});rows=[] if not out.exists() else json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if any(r['seed']==seed for r in rows):continue
        t=time.perf_counter();r=panel(train,test,labels,seed);r['wall_seconds']=time.perf_counter()-t;rows.append(r)
        out.write_text(json.dumps(dict(archive=ARCHIVE,train=TRAIN,test=TEST,key=KEY,labels=labels,panels=rows),separators=(',',':'),allow_nan=False))
        print(seed,r['chosen'],r['gate'],r['held'].get(r['chosen'],{}).get('coverage'),r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--semeval',type=Path,required=True);a.add_argument('--out',type=Path,required=True);q=a.parse_args();run(q.semeval,q.out)
