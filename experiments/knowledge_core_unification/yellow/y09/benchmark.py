"""Actual tiny native FactTraceBank capture/read benchmark; no full-organism speed claim."""
import argparse,json,statistics,time,sys
import torch
import trace_bank as tb
import test_trace_bank as shared
from replay_basis import BasisReadScope,MemoBasisReadScope,payload_basis
def run():
    t=shared.Tests();t.setUp();t.bank.close();t.bank=tb.FactTraceBank(t.ro,t.index,cap=512,total_cells=32768)
    out=[];count=0
    try:
        for n in (16,64,256,512):
            for i in range(count,n):t.write('a' if i%2==0 else 'para',f'e{i}',[1,7,9,50256])
            count=n;pin=tb.trace_digest(t.ro);bankpin=t.bank.counts();reps=25;tim={m:[]for m in ('stock','basis','memo')}
            for trial in range(5):
                for mode in ('stock','basis','memo') if trial%2==0 else ('memo','basis','stock'):
                    start=time.perf_counter()
                    for i in range(reps):
                        l,d=t.lease('query')
                        cls={'stock':tb.FactReadScope,'basis':BasisReadScope,'memo':MemoBasisReadScope}[mode]
                        with l,cls(t.bank,t.ro,l)as r:
                            v=r.apical_context(t.c['query'],d,d.vector,prefix=(1,)if i%2 else (),pos=i%2)
                            assert v['trace']==[1,7,9,50256] and v['trace_status']=='unique'and not v['execution_permitted']
                    tim[mode].append(time.perf_counter()-start)
            payloads=tuple(e.payload for e in t.bank._facts[(0,t.c['query'].fact)])
            calls={'stock':len(payloads),'basis':len(payload_basis(payloads,t.ro.max_pos))}
            profiled={}
            for mode,cls in (('stock',tb.FactReadScope),('basis',BasisReadScope),('memo',MemoBasisReadScope)):
                counts={'register':0,'annotation':0}
                def profile(frame,event,arg):
                    if event=='call':
                        if frame.f_code is tb._REGISTER.__code__:counts['register']+=1
                        if frame.f_code is tb.FactTraceBank._annotation.__code__:counts['annotation']+=1
                l,d=t.lease('query')
                with l,cls(t.bank,t.ro,l)as read:
                    old=sys.getprofile();sys.setprofile(profile)
                    try:result=read.apical_context(t.c['query'],d,d.vector,prefix=(),pos=0)
                    finally:sys.setprofile(old)
                assert result['trace']==[1,7,9,50256]
                assert counts['register']==(n if mode=='stock' else 1)
                assert counts['annotation']==(2 if mode=='memo' else n)
                profiled[mode]=counts
            for prefix in ((),(1,),(1,7),(1,7,9),(1,7,9,50256),(9,)):
                l,d=t.lease('query')
                with l,tb.FactReadScope(t.bank,t.ro,l)as a,BasisReadScope(t.bank,t.ro,l)as b,MemoBasisReadScope(t.bank,t.ro,l)as c:
                    assert a.apical_context(t.c['query'],d,d.vector,prefix=prefix,pos=len(prefix))==b.apical_context(t.c['query'],d,d.vector,prefix=prefix,pos=len(prefix))==c.apical_context(t.c['query'],d,d.vector,prefix=prefix,pos=len(prefix))
            assert tb.trace_digest(t.ro)==pin and t.bank.counts()==bankpin
            med={k:statistics.median(v)for k,v in tim.items()}
            out.append(dict(events=n,repeat_reads_per_trial=reps,trials=5,stock_native_register_calls=calls['stock'],basis_native_register_calls=calls['basis'],memo_native_register_calls=calls['basis'],stock_event_annotation_calls=n,memo_event_annotation_calls=2,profiled_actual_calls=profiled,wall_seconds_median=med,wall_speedup=med['stock']/med['basis'],memo_wall_speedup=med['stock']/med['memo'],raw_trials=tim,exact_prefix_comparisons=6,owner_unchanged=True))
        for src in ('a','para'):
            t.r.revoke(t.src[src][1].occurrence_id)
            l,d=t.lease('query')
            with l,tb.FactReadScope(t.bank,t.ro,l)as a,BasisReadScope(t.bank,t.ro,l)as b,MemoBasisReadScope(t.bank,t.ro,l)as c:
                assert a.apical_context(t.c['query'],d,d.vector,prefix=(),pos=0)==b.apical_context(t.c['query'],d,d.vector,prefix=(),pos=0)==c.apical_context(t.c['query'],d,d.vector,prefix=(),pos=0)
        return dict(status='PASS',scope='actual tiny native detached FactTraceBank, synthetic actual registration payloads',results=out,revoke_comparisons=2,execution_permitted=False)
    finally:t.tearDown()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.out,'x')as f:json.dump(run(),f,indent=2,sort_keys=True);f.write('\n')
