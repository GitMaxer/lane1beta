"""Frozen GEO51 rank-score locality audit, never authorizes stale ranking."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from .benchmark_witnessed_composition import *
def run(root,main,out):
    saved=json.loads(main.read_text());sch,d=load(root)
    d={k:[replace(r,sid=f'{k}:{i}:{r.sid}')for i,r in enumerate(z)]for k,z in d.items()}
    rows=d['train']+d['validation'];seen={r.path for r in rows};long=[r for r in d['test']if len(r.path)>3 and r.path not in seen]
    panels=[]
    for p0 in saved['panels']:
        seed=p0['seed'];fit,cal,short=split_patterns(rows,seed);book=ledger(source_witnesses(fit),sch.inverse);assert book.digest==p0['source_digest']
        trip=tuple(sorted({t for w in book.witnesses for t in w.triples}));R=len(sch.types)
        v,m=fit_local(trip,R,6,'product',.01,seed,maxiter=300);v,m=fit_local(trip,R,6,'product',.01,seed,initial=v,maxiter=300);assert m==p0['fit_info'];T=tensor(v,R,6,'product')
        labels=collections.defaultdict(list)
        for row in cal+short+long:labels[row.path].append(row.target)
        paths=sorted(labels);base={p:chart(p,book,T)for p in paths};stat=[]
        for pair,lineage in sorted(book.lineage.items()):
            r=remove_orbit(book,pair);c0=next(iter(lineage));other=next(i for i in range(R)if i!=c0);c=revise(book,add=[Witness('CONTROL_CONFLICT_'+str(pair),((pair[0],pair[1],other),))])
            for k,b in [('revoke',r),('conflict',c)]:
                delta=changed_orbits(book,b);retained=stale=kept=kept_bad=affected_singleton=0
                for path,a in base.items():
                    try:choose(a,RankPolicy(book.digest,0.0),b)
                    except ValueError:stale+=1
                    else:raise AssertionError('stale source-qualified chart accepted')
                    bb=chart(path,b,T)
                    receipt=requalify_revision(a,bb,book,b)
                    if receipt.retained_singleton is not None:
                        kept+=len(labels[path]);kept_bad+=sum(i!=receipt.retained_singleton for i in labels[path])
                    if a.dependencies&delta:
                        assert not receipt.dependency_stable and receipt.retained_singleton is None
                        affected_singleton+=len(labels[path]) if len(bb.outcomes)==1 else 0
                        continue
                    assert receipt.dependency_stable
                    assert (a.outcomes,a.dependencies,a.counts,a.probabilities)==(bb.outcomes,bb.dependencies,bb.counts,bb.probabilities)
                    retained+=1
                stat.append(dict(kind=k,pair=pair,retained_exact_scores=retained,stale_rejected=stale,retained_singleton_rows=kept,retained_singleton_mismatch=kept_bad,affected_current_singleton_rows_refused=affected_singleton))
        panels.append(dict(seed=seed,source_digest=book.digest,score_freeze_audit=stat));out.write_text(json.dumps(dict(panels=panels),separators=(',',':'),allow_nan=False))
        print(seed,len(stat),sum(x['retained_exact_scores']for x in stat),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--clutrr',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.clutrr,p.result,p.out)
