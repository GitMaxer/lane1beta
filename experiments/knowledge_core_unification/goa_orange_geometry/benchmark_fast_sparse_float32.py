"""Frozen GEO52 fast numerical audit, no model/split selection change."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .benchmark_compact_sparse_read import *
from .fast_sparse_float32 import pack,score32
def pipeline_digest(bank):
    h=hashlib.sha256()
    for k,i in sorted(bank.v.vocabulary_.items(),key=lambda z:z[1]):
        h.update(k.encode()+b'\0'+int(i).to_bytes(8,'little'))
    h.update(np.asarray(bank.keep,dtype='<i8').tobytes());h.update(np.asarray(bank.t.idf_,dtype='<f8').tobytes())
    return h.hexdigest()
def fast_eval(M,bank,m,X,y,labels,base,p,support,optimized,base_bytes,common):
    n=len(labels);bs,_=timing(lambda:bank.score(X,n,m),5);ofs,ex=timing(lambda:X@optimized+m.intercept_,5);C=m.classes_
    assert np.array_equal(ex,base[:,C])
    ms,a=timing(lambda:score32(M,X),5)
    ref=base[:,C];lo=a.lower[:,C];hi=a.upper[:,C];esc=(ref<lo)|(ref>hi);exact=base.argmax(1)
    assert not esc.any() and not np.any(a.certified&(a.winner!=exact))
    ids=np.flatnonzero(~a.certified);winner=a.winner.copy();fbms=0.
    if len(ids):
        fbms,z=timing(lambda:X[ids]@optimized+m.intercept_,3)
        winner[ids]=C[z.argmax(1)]
    assert np.array_equal(winner,exact)
    swapped_l=a.lower[:,p].copy();swapped_u=a.upper[:,p].copy();sw=p[winner]
    assert np.array_equal(sw,typed_predict(base,p,support)[1])
    U=swapped_u[:,p[C]].copy();r=np.arange(len(y));wi=a.logits[:,C].argmax(1);U[r,wi]=-np.inf
    invcert=swapped_l[r,p[a.winner]]>U.max(1);assert np.array_equal(invcert,a.certified)
    return dict(rows=len(y),actual_class_scores=ref.size,interval_checks=ref.size,interval_escapes=int(esc.sum()),certified=int(a.certified.sum()),coverage=float(a.certified.mean()),wrong_certified=int(np.sum(a.certified&(a.winner!=exact))),
        raw_winner_parity=int(np.sum(a.winner==exact)),exact_policy_parity=int(np.sum(winner==exact)),canonical_inverse_exact=len(y),canonical_inverse_cert_exact=int(np.sum(invcert==a.certified)),max_abs_logit_error=float(np.max(abs(a.logits[:,C]-ref))),max_bound_width=float(np.max(hi-lo)),mean_bound_width=float(np.mean(hi-lo)),
        exact_stock_ms=bs,exact_optimized_ms=ofs,fast32_ms=ms,fallback_rows=len(ids),fallback_actual_class_scores=len(ids)*len(C),fallback_ms=fbms,total_score_with_fallback_ms=ms+fbms,
        compact_weight_bytes=M.bytes,common_vocab_idf_bytes=common,compact_total_bytes=common+M.bytes,baseline_total_bytes=base_bytes,all_resident_fallback_bytes=base_bytes+M.bytes,csr_bytes=sparse_bytes(X),working_upper_bytes=a.workspace_upper,possible_operand_copy_bytes=M.packed.nbytes,returned_bytes=sum(v.nbytes for v in (a.logits,a.lower,a.upper,a.winner,a.certified)))
def panel_fast(train,test,labels,prior):
    seed=prior['seed'];bankrows,credit,cal,prec,held=partition(train,test,seed);fit=bankrows+credit;n=len(labels);p=inverse_permutation(labels)
    y,_=arr(fit,labels);cy,_=arr(cal,labels)
    assert [digest(a)for a in (fit,cal,prec,held)]==prior['digests']
    bank=SparseBank(fit+[r.swapped()for r in fit],True);Xc=bank.transform(cal);m,info=sparse_choose(bank,bank.fit[:len(fit)],y,Xc,cy,labels)
    key=fingerprint(m.coef_,m.intercept_,m.classes_);assert key==prior['source_digest'] and info['C']==prior['model']['C']
    base_bytes=bank.bytes();common=base_bytes-m.coef_.nbytes-m.intercept_.nbytes
    ms,M=timing(lambda:pack(m.coef_,m.intercept_,m.classes_,n),1);assert M.source_digest==key
    os,optimized=timing(lambda:np.ascontiguousarray(m.coef_.T),1);assert optimized.nbytes==m.coef_.nbytes
    support=np.isin(np.arange(n),np.unique(y));out={}
    for sp,rows in [('precision',prec),('held',held)]:
        yy,_=arr(rows,labels);t,X=timing(lambda:canonical_x(bank.transform(rows)),1)
        base=bank.score(X,n,m)
        out[sp]=dict(fast_eval(M,bank,m,X,yy,labels,base,p,support,optimized,base_bytes,common),feature_transform_ms=t)
    return dict(seed=seed,digest=key,pipeline_digest=pipeline_digest(bank),pack_ms=ms,optimized_reference_pack_ms=os,optimized_reference_bytes=optimized.nbytes,model_C=info['C'],scores=out,gate=bool(all(q['coverage']>=.995 and q['compact_total_bytes']<=.8*base_bytes for q in out.values())))
def run(path,prior,out):
    saved=json.loads(prior.read_text());train,test=load(path);labels=saved['labels'];rows=[] if not out.exists() else json.loads(out.read_text())['panels']
    for p in saved['panels']:
        if any(r['seed']==p['seed']for r in rows):continue
        start=time.perf_counter();r=panel_fast(train,test,labels,p);r['wall_seconds']=time.perf_counter()-start;rows.append(r)
        out.write_text(json.dumps(dict(pins=[ARCHIVE,TRAIN,TEST,KEY],panels=rows),separators=(',',':'),allow_nan=False))
        q=r['scores']['held'];print(p['seed'],q['coverage'],q['fast32_ms'],q['exact_optimized_ms'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--semeval',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);q=a.parse_args();run(q.semeval,q.result,q.out)
