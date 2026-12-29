import json,time,statistics
from fixtures import training,cases
from frame_guard import FrameGuard
from indexed import FrozenFrameIndex
def run():
    rows=[]
    for n in (128,512,2048):
        g=FrameGuard(n)
        for i in range(n-len(training())):
            g.observe('noise'+str(i),f'observe item{i} inside cabinet number{i}',f'item{i}')
        for i,(_,p,r) in enumerate(training()):g.observe(str(i),p,r)
        t=time.perf_counter();idx=FrozenFrameIndex(g);compile_ms=(time.perf_counter()-t)*1e3
        qs=[q for _,_,q,_ in cases()]
        ts=[]
        for f in (g.analyze,idx.analyze,lambda q:idx.verify_on(g,q,idx.analyze(q))):
            times=[]
            for _ in range(3):
                t=time.perf_counter();res=[f(q) for q in qs];times.append((time.perf_counter()-t)*1e3)
            ts.append(statistics.median(times))
        assert [g.analyze(q) for q in qs]==[idx.analyze(q) for q in qs]
        rows.append(dict(rows=n,queries=len(qs),compile_ms=compile_ms,reference_ms=ts[0],indexed_ms=ts[1],indexed_and_full_verify_ms=ts[2],
                         frame_keys=len(idx.frames),context_keys=len(idx.contexts),parity=len(qs)))
    print(json.dumps(rows,ensure_ascii=False,indent=2))
if __name__=='__main__':run()
