"""Actual Y305 source-qualified plans: independent ticket batch vs repeated current reads."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y286.measure import reject
from ..y305 import measure as prior
from .batch import BatchGateway
from ..y305.gateway import Ticket

def run(d):
    stats=[];seen=False
    class Bench(BatchGateway):
        def prepare(self,requests,tolerance):
            nonlocal seen
            req=tuple(requests);full=super().prepare(req,tolerance)
            if seen or len(req)!=64:return full
            seen=True;parts={}
            for r in req:parts.setdefault(r[0],[]).append(r)
            assert len(parts)==16 and all(len(v)==4 for v in parts.values())
            tickets=tuple(super(Bench,self).prepare(v,tolerance) for v in parts.values())
            refs=tuple(super(Bench,self).read(t) for t in tickets);batch=self.read_many(tickets)
            for x,y,t in zip(refs,batch,tickets,strict=True):
                expected=t.inner.x@self._rank_ladder.W
                np.testing.assert_allclose(x.values,expected,rtol=0.,atol=tolerance)
                np.testing.assert_allclose(y.values,expected,rtol=0.,atol=tolerance)
                np.testing.assert_array_equal(x.assigned_ranks,y.assigned_ranks)
                assert not x.new_fact_authority and not y.new_fact_authority
            dense=super().read(full);np.testing.assert_allclose(np.vstack([v.values for v in batch]),dense.values,rtol=0.,atol=2*tolerance)
            failed=reject(lambda:self.read_many(tickets[:8]+(Ticket(tickets[-1].root,tickets[-1].inner),)+tickets[9:]))
            times={k:[] for k in ('separate','batch','single_ticket_all')}
            for i in range(10):
                for mode in ('separate','batch','single_ticket_all') if i%2==0 else ('single_ticket_all','batch','separate'):
                    t=time.perf_counter()
                    if mode=='separate':tuple(super(Bench,self).read(t) for t in tickets)
                    elif mode=='batch':self.read_many(tickets)
                    else:super().read(full)
                    times[mode].append(time.perf_counter()-t)
            stats.append(dict(ticket_count=len(tickets),actual_rows=len(req),coordinate_checks=len(req)*256,foreign_batch_refused=failed,max_error=max(float(np.max(abs(y.values-t.inner.x@self._rank_ladder.W))) for y,t in zip(batch,tickets)),median_seconds={k:statistics.median(v) for k,v in times.items()},runs=times))
            return full
    old=prior.Gateway
    try:prior.Gateway=Bench;lifecycle=prior.run(d)
    finally:prior.Gateway=old
    assert len(stats)==1
    return dict(seed=d['capture']['seed'],lifecycle=lifecycle,benchmark=stats[0])

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(v.read_text())) for v in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['benchmark']['median_seconds'],r['benchmark']['max_error'])
if __name__=='__main__':main()
