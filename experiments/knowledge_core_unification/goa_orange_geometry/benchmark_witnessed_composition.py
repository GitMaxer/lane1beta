"""Public authored CLUTRR finite-rule scope and source revocation audit."""
import argparse,collections,hashlib,json,time
from dataclasses import replace
from pathlib import Path
import numpy as np
from .supplied_relation_composition import load,split_patterns,fit_local,tensor,fit_sequence,sequence_prob,chart_set,PINS
from .benchmark_supplied_relation_composition import pattern_metrics,group_digest
from .witnessed_composition import *
SEEDS=(510101,510103,510107,510109,510113,510127)
def source_witnesses(rows):return [Witness(r.sid,tuple(r.proof))for r in rows]
def canonical_ridge(path,book,fit,allowed):
    inv=book.inverse;rev=tuple(inv[x]for x in path[::-1]);flip=rev<path
    p=sequence_prob(rev if flip else path,len(inv),fit)
    if flip:p=p[list(inv)]
    if rev==path:p=.5*(p+p[list(inv)])
    out=np.zeros(len(inv));ids=sorted(allowed);out[ids]=p[ids]
    return out/max(out.sum(),1e-300)
def winner(p,allowed):
    if not allowed:return None,0.
    m=max(float(p[i])for i in allowed);top=[i for i in allowed if p[i]==m]
    return (top[0]if len(top)==1 else None,m)
def ambiguous_eval(rows,lookup,ridge,book):
    d=collections.defaultdict(list)
    for r in rows:
        a=lookup[r.path]
        if len(a.outcomes)>1:d[r.path].append(r.target)
    out={}
    for path,labels in d.items():
        a=lookup[path];G=winner(a.probabilities,a.outcomes);C=winner(a.counts,a.outcomes);S=winner(canonical_ridge(path,book,ridge,a.outcomes),a.outcomes)
        out[path]={'confidence':G[1],'acc':[float(np.mean([w[0]==v for v in labels]))for w in (G,C,S)],'rows':len(labels),'winner':G[0],'target_counts':dict(collections.Counter(labels))}
    return out
def calibration(a):
    choices=[]
    for t in sorted({v['confidence']for v in a.values()}):
        q=[v for v in a.values()if v['confidence']>=t and v['winner']is not None]
        if len(q)<5:continue
        means=np.mean([v['acc']for v in q],axis=0)
        if means[0]>=.95 and np.all(means[0]-means[1:]>=.02):choices.append((len(q),means[0],-t))
    return -max(choices)[2] if choices else None
def check_inverse(path,result,book,T=None):
    v=chart(tuple(book.inverse[i]for i in path[::-1]),book,T)
    return (v.outcomes==frozenset(book.inverse[i]for i in result.outcomes) and v.counts==tuple(result.counts[i]for i in book.inverse)
            and v.probabilities==tuple(result.probabilities[i]for i in book.inverse) and v.dependencies==result.dependencies)
def exact_audit(old,new,paths,baseline):
    delta=changed_orbits(old,new);retained=affected=loss=0;bad=0;inv=0
    for p in paths:
        a=baseline[p];b=chart(p,new)
        if not (a.dependencies&delta):
            retained+=1
            if (a.outcomes,a.dependencies,a.counts,a.probabilities)!=(b.outcomes,b.dependencies,b.counts,b.probabilities):bad+=1
        else:affected+=1
        if not b.outcomes<=a.outcomes:raise AssertionError('unsupported new output after deletion')
        loss+=a.outcomes!=b.outcomes
        inv+=check_inverse(p,b,new)
    if bad or inv!=len(paths):raise AssertionError(('locality/inverse',bad,inv,len(paths)))
    return dict(changed_orbits=len(delta),retained=retained,affected=affected,changed_sets=loss,inverse_exact=inv)
def serialize_ambiguities(a):
    return [{'path':p,**v}for p,v in sorted(a.items())]
def panel(sch,rows,long,seed):
    fit,cal,short=split_patterns(rows,seed);sp={'cal':cal,'short':short,'long':long};R=len(sch.types)
    groups=[{r.path for r in s}for s in (fit,cal,short,long)]
    if any(groups[i]&groups[j]for i in range(len(groups))for j in range(i)):raise AssertionError('combination overlap')
    book=ledger(source_witnesses(fit),sch.inverse);trip=tuple(sorted({t for w in book.witnesses for t in w.triples}));assert not book.conflicts
    start=time.perf_counter();v,m=fit_local(trip,R,6,'product',.01,seed,maxiter=300);v,m=fit_local(trip,R,6,'product',.01,seed,initial=v,maxiter=300);T=tensor(v,R,6,'product');ridge=fit_sequence(fit,R,.01)
    fit_seconds=time.perf_counter()-start
    paths=sorted(set().union(*groups[1:]));start=time.perf_counter()
    base={p:chart(p,book)for p in paths};symbolic_ms=(time.perf_counter()-start)*1000;start=time.perf_counter()
    geo={p:chart(p,book,T)for p in paths};rank_ms=(time.perf_counter()-start)*1000
    for p in paths:
        assert base[p].outcomes==geo[p].outcomes==chart_set(p,book.support)
        assert check_inverse(p,base[p],book) and check_inverse(p,geo[p],book,T)
    amb={k:ambiguous_eval(z,geo,ridge,book)for k,z in sp.items()};threshold=calibration(amb['cal']);policy=RankPolicy(book.digest,threshold)
    metrics={}
    for k,z in sp.items():
        s=[base[r.path].outcomes for r in z];q=[choose(geo[r.path],policy,book)for r in z]
        assert all(b<=a for a,b in zip(s,q))
        metrics[k]={'symbolic':pattern_metrics(z,s,sch),'selected':pattern_metrics(z,q,sch),'ambiguities':serialize_ambiguities(amb[k])}
    # Leave-one direct observed canonical rule orbit out by removing whole
    # source witnesses, not deleting only the convenient individual triple.
    revisions=[];conflicts=[];begin=time.perf_counter()
    for pair,lineage in sorted(book.lineage.items()):
        r=remove_orbit(book,pair)
        assert pair not in r.support and (book.inverse[pair[1]],book.inverse[pair[0]])not in r.support
        assert not r.conflicts and r.digest!=book.digest
        stat=exact_audit(book,r,paths,base)
        revshort=[]
        for k,z in sp.items():
            cache={p:chart(p,r).outcomes for p in groups[{'cal':1,'short':2,'long':3}[k]]}
            revshort.append((k,pattern_metrics(z,[cache[q.path]for q in z],sch)))
        revisions.append(dict(pair=pair,removed_sources=len(book.witnesses)-len(r.witnesses),remaining_direct_orbits=len(r.lineage),stale_rank_refusal=all(choose(chart(p,r),policy,r)==chart(p,r).outcomes for p in paths),**stat,metrics=dict(revshort)))
        c0=next(iter(lineage));other=next(i for i in range(R)if i!=c0)
        fake=Witness('CONTROL_CONFLICT_'+str(pair),((pair[0],pair[1],other),))
        c=revise(book,add=[fake]);assert pair in c.conflicts and pair not in c.support
        cs=exact_audit(book,c,paths,base);rest=revise(c,remove=[fake.sid]);assert rest.digest==book.digest and rest.support==book.support
        conflicts.append(dict(pair=pair,other=other,old_output=c0,conflict_sources=sum(len(s)for s in c.lineage[pair].values()),restored_exact=True,**cs))
    return dict(seed=seed,group_digests=[group_digest(z)for z in (fit,cal,short,long)],source_digest=book.digest,sources=len(book.witnesses),fit_patterns=len(groups[0]),support_direct_rules=len(trip),support_canonical_orbits=len(book.lineage),closed_rules=len(book.support),conflicts_actual=len(book.conflicts),
         model_bytes=v.nbytes,ranking_tensor_bytes=T.nbytes,sequence_ridge_bytes=sum(a.nbytes for a in ridge),symbolic_logical_bytes=len(book.support)*3,source_lineage_serialized_bytes=len(json.dumps([(w.sid,w.triples)for w in book.witnesses],separators=(',',':')).encode()),fit_info=m,fit_seconds=fit_seconds,cal_threshold=threshold,symbolic_ms=symbolic_ms,ranking_ms=rank_ms,inverse_exact_patterns=len(paths),metrics=metrics,revisions=revisions,conflict_controls=conflicts,revision_seconds=time.perf_counter()-begin)
def run(root,out):
    sch,d=load(root);d={k:[replace(r,sid=f'{k}:{i}:{r.sid}')for i,r in enumerate(z)]for k,z in d.items()};rows=d['train']+d['validation'];seen={r.path for r in rows};long=[r for r in d['test']if len(r.path)>3 and r.path not in seen]
    outrows=[] if not out.exists() else json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if any(p['seed']==seed for p in outrows):continue
        t=time.perf_counter();p=panel(sch,rows,long,seed);p['wall_seconds']=time.perf_counter()-t;outrows.append(p)
        out.write_text(json.dumps(dict(pins=PINS,source='CLUTRR/v1 supplied path, explicit witnesses',panels=outrows),separators=(',',':'),allow_nan=False))
        print(seed,'CAL ambiguous',len(p['metrics']['cal']['ambiguities']),'gate',p['cal_threshold'],'revocations',len(p['revisions']),'wall',p['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--clutrr',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.clutrr,p.out)
