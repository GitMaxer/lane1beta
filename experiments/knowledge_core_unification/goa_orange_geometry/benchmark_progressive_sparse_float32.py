"""Frozen GEO52 progressive sparse FP32 and exact zero-column control."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_fast_sparse_float32 import *
from .progressive_sparse_float32 import pack_progressive,read
def eval_prog(M,bank,m,X,y,labels,base,p,support,opt,base_bytes,common):
    C=m.classes_;ref=base[:,C];exact=base.argmax(1);ms,q=timing(lambda:read(M,X),5);a=q.output
    esc=(ref<a.lower[:,C])|(ref>a.upper[:,C]);assert not esc.any() and not np.any(a.certified&(a.winner!=exact))
    # Separately audit each issued stage interval (not just final replacement).
    first=score32(M.fast,X)
    assert np.array_equal(first.certified,q.initial_certified)
    es=(ref<first.lower[:,C])|(ref>first.upper[:,C]);assert not es.any()
    ids=np.flatnonzero(~a.certified);winner=a.winner.copy();fbms=0.
    if len(ids):
        fbms,z=timing(lambda:X[ids]@opt+m.intercept_,3);winner[ids]=C[z.argmax(1)]
    assert np.array_equal(winner,exact)
    sl=a.lower[:,p].copy();su=a.upper[:,p].copy();assert np.array_equal(p[winner],typed_predict(base,p,support)[1])
    U=su[:,p[C]].copy();r=np.arange(len(y));wi=a.logits[:,C].argmax(1);U[r,wi]=-np.inf
    invcert=sl[r,p[a.winner]]>U.max(1);assert np.array_equal(invcert,a.certified)
    return dict(rows=len(y),initial_certified=int(q.initial_certified.sum()),certified=int(a.certified.sum()),coverage=float(a.certified.mean()),interval_checks=ref.size+q.refinement_interval_checks,interval_escapes=int(esc.sum()+es.sum()),wrong_certified=int(np.sum(a.certified&(a.winner!=exact))),
        raw_winner_parity=int(np.sum(a.winner==exact)),exact_policy_parity=int(np.sum(winner==exact)),canonical_inverse_exact=len(y),canonical_inverse_cert_exact=int(np.sum(invcert==a.certified)),
        progressive_ms=ms,refined_rows=q.refined_rows,refinement_scores=q.refinement_interval_checks,refinement_csr_bytes=q.refinement_csr_bytes,refinement_workspace_upper=q.refinement_workspace_upper,
        fallback_rows=len(ids),fallback_actual_class_scores=len(ids)*len(C),fallback_ms=fbms,total_score_with_fallback_ms=ms+fbms,
        compact_weight_bytes=M.bytes,common_vocab_idf_bytes=common,compact_total_bytes=common+M.bytes,baseline_total_bytes=base_bytes,all_resident_fallback_bytes=base_bytes+M.bytes,working_upper_bytes=a.workspace_upper,returned_bytes=sum(v.nbytes for v in (a.logits,a.lower,a.upper,a.winner,a.certified)),shared_weights=bool(np.shares_memory(M.fast.packed,M.refinement().packed)))
def exact_prune(w):
    kept=np.flatnonzero(np.any(w!=0,axis=0)).astype(np.int32);return kept,np.ascontiguousarray(w[:,kept].T)
def panel_progressive(train,test,labels,prior):
    seed=prior['seed'];bankrows,credit,cal,prec,held=partition(train,test,seed);fit=bankrows+credit;n=len(labels);p=inverse_permutation(labels)
    y,_=arr(fit,labels);cy,_=arr(cal,labels)
    assert [digest(a)for a in (fit,cal,prec,held)]==prior['digests']
    bank=SparseBank(fit+[r.swapped()for r in fit],True);Xc=bank.transform(cal);m,info=sparse_choose(bank,bank.fit[:len(fit)],y,Xc,cy,labels)
    key=fingerprint(m.coef_,m.intercept_,m.classes_);assert key==prior['source_digest'] and info['C']==prior['model']['C']
    base_bytes=bank.bytes();common=base_bytes-m.coef_.nbytes-m.intercept_.nbytes
    ms,M=timing(lambda:pack_progressive(m.coef_,m.intercept_,m.classes_,n),1);assert M.fast.source_digest==key
    os,opt=timing(lambda:np.ascontiguousarray(m.coef_.T),1)
    ps,(kept,W)=timing(lambda:exact_prune(m.coef_),1);assert W.shape==(len(kept),len(m.classes_))
    prune_bytes=common+W.nbytes+kept.nbytes+m.intercept_.nbytes+m.classes_.nbytes+32+24
    support=np.isin(np.arange(n),np.unique(y));out={}
    for sp,rows in [('precision',prec),('held',held)]:
        yy,_=arr(rows,labels);X=canonical_x(bank.transform(rows));base=bank.score(X,n,m)
        bm,_=timing(lambda:X@opt+m.intercept_,5)
        fm,_=timing(lambda:score32(M.fast,X),5)
        ts,P=timing(lambda:canonical_x(X[:,kept]),5)
        ss,z=timing(lambda:P@W+m.intercept_,5);assert np.array_equal(z,base[:,m.classes_])
        out[sp]=dict(eval_prog(M,bank,m,X,yy,labels,base,p,support,opt,base_bytes,common),exact_optimized_ms=bm,fast32_only_ms=fm,exact_zero_prune=dict(slice_ms=ts,score_ms=ss,total_ms=ts+ss,csr_bytes=sparse_bytes(P),total_logical_bytes=prune_bytes,exact_value_parity=z.size))
    return dict(seed=seed,digest=key,pipeline_digest=pipeline_digest(bank),pack_ms=ms,optimized_reference_pack_ms=os,zero_prune_pack_ms=ps,zero_features=m.coef_.shape[1]-len(kept),feature_count=m.coef_.shape[1],zero_prune_weight_bytes=W.nbytes,zero_prune_feature_map_bytes=kept.nbytes,zero_prune_total_bytes=prune_bytes,scores=out,gate=bool(all(q['coverage']>=.995 and q['compact_total_bytes']<=.8*base_bytes for q in out.values())))
def run(path,prior,out):
    saved=json.loads(prior.read_text());train,test=load(path);labels=saved['labels'];rows=[] if not out.exists() else json.loads(out.read_text())['panels']
    for p in saved['panels']:
        if any(r['seed']==p['seed']for r in rows):continue
        start=time.perf_counter();r=panel_progressive(train,test,labels,p);r['wall_seconds']=time.perf_counter()-start;rows.append(r)
        out.write_text(json.dumps(dict(pins=[ARCHIVE,TRAIN,TEST,KEY],panels=rows),separators=(',',':'),allow_nan=False))
        q=r['scores']['held'];print(p['seed'],q['coverage'],q['refined_rows'],q['progressive_ms'],q['exact_optimized_ms'],r['zero_features'],q['exact_zero_prune']['total_ms'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--semeval',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);q=a.parse_args();run(q.semeval,q.result,q.out)
