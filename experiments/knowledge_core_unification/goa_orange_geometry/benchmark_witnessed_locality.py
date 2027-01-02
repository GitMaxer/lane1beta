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
        paths=sorted({r.path for r in cal+short+long});base={p:chart(p,book,T)for p in paths};stat=[]
        for pair,lineage in sorted(book.lineage.items()):
            r=remove_orbit(book,pair);c0=next(iter(lineage));other=next(i for i in range(R)if i!=c0);c=revise(book,add=[Witness('CONTROL_CONFLICT_'+str(pair),((pair[0],pair[1],other),))])
            for k,b in [('revoke',r),('conflict',c)]:
                delta=changed_orbits(book,b);retained=stale=0
                for path,a in base.items():
                    try:choose(a,RankPolicy(book.digest,0.0),b)
                    except ValueError:stale+=1
                    else:raise AssertionError('stale source-qualified chart accepted')
                    if a.dependencies&delta:continue
                    bb=chart(path,b,T)
                    assert (a.outcomes,a.dependencies,a.counts,a.probabilities)==(bb.outcomes,bb.dependencies,bb.counts,bb.probabilities)
                    retained+=1
                stat.append(dict(kind=k,pair=pair,retained_exact_scores=retained,stale_rejected=stale))
        panels.append(dict(seed=seed,source_digest=book.digest,score_freeze_audit=stat));out.write_text(json.dumps(dict(panels=panels),separators=(',',':'),allow_nan=False))
        print(seed,len(stat),sum(x['retained_exact_scores']for x in stat),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--clutrr',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.clutrr,p.result,p.out)
