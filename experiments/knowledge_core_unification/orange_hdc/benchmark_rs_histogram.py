"""Fixed masked corruption panels, exact algebraic vs exhaustive same code."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from rs_histogram import RSHistogram,Q
from hadamard_pointer import fwht
from hadamard_pointer import WalshBook

def run(seed,book,u,s,rep,walsh):
    g=np.random.default_rng(np.random.SeedSequence([seed,u,s,rep]))
    ids=g.choice(book.vocab,u,replace=False);items={int(i):int(g.integers(1,5))for i in ids};total=sum(items.values())
    start=time.perf_counter();trace=book.trace(items);write_s=time.perf_counter()-start
    # Controlled plausible wrong histograms preserve exact row sums/lattice.
    h,valid=book.hist_from_trace(trace,total);err=g.choice(Q,s,replace=False)
    for row in err:h[row]=g.multinomial(total,np.full(Q,1/Q))
    corrupted=fwht(h).astype(np.int16)
    # Full-block erasures independently marked by injecting one parity violation.
    erasures=min(2, max(0,Q-(2*u+2*s)-1))
    available=np.setdiff1d(np.arange(Q),err)
    for row in g.choice(available,erasures,replace=False):corrupted[row,0]+=1
    t=time.perf_counter();h,valid=book.hist_from_trace(corrupted,total);hist_s=time.perf_counter()-t
    assert int(valid.sum())==Q-erasures
    admitted=int(valid.sum())>2*u+2*s and int(valid.sum())>=3*(s+1)
    result=dict(seed=seed,u=u,s=s,rep=rep,total=total,erased=erasures,admitted=bool(admitted),write_s=write_s,hist_s=hist_s)
    if admitted:
        t=time.perf_counter();a,ar=book.recover(h,valid,total,u,s);alg_s=time.perf_counter()-t
        t=time.perf_counter();b,br=book.recover(h,valid,total,u,s,scan=True);scan_s=time.perf_counter()-t
        assert a==b==items
        result.update(exact=True,algebra_s=alg_s,scan_s=scan_s,candidates=ar['candidates'],enumerated=ar['enumerated'],mismatched=ar['mismatched'])
    else:
        try:book.recover(h,valid,total,u,s)
        except ValueError:result['refused']=True
        else:raise AssertionError('undeclared conditional bound')
    # Independent clean geometry, equal 4096 int16 trace, HDC65 Walsh.
    # Known true multiplicity from actual synthetic input; assess ranking only,
    # not exact source proof or unknown count recovery. No compare corrupted
    # row positions because masked Walsh block semantics differ.
    wt=np.zeros(4096,np.int32)
    for i,c in items.items():wt+=c*walsh.rows([i])[0]
    t=time.perf_counter();wscore=walsh.scores(wt);ws=time.perf_counter()-t
    top=np.argpartition(wscore,-u)[-u:]
    result.update(walsh_clean_top_u=int(len(set(map(int,top))&set(items))),walsh_clean_score_s=ws,
                  direct_pointer_count_bytes=u*6,trace_bytes=trace.nbytes,book_bytes=book.t.nbytes+book.inv.nbytes+book.x.nbytes+book.x2.nbytes)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out={'status':'in_progress','rows':[]};b=RSHistogram()
    def save():
        t=args.out.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2));t.replace(args.out)
    save()
    for seed in (9761,9763):
        w=WalshBook(seed,4096,50257)
        for u in (4,8,16,24,30):
            for s in (0,2,4,8):
                for rep in range(8):out['rows'].append(run(seed,b,u,s,rep,w))
                save()
    out['status']='complete';save()
