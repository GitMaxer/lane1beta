"""Dense copied raw source fixture: exact insufficient evidence, three index arms."""
import argparse,json,statistics,sys,time
import relational_fact_proposal as lp
from span_proof import SpanSlotIndex
from independence import EvidenceIndex
from test_index import query
from test_independence import add
def run():
    output=[]
    for n in (64,256,512,1024,2048):
        f=lp.FactSlotRegistry(lp.Registry(),cap=2048);qr=lp.Registry()
        for i in range(n):add(f,i)
        q=query(qr,'q','Mia','giver','north');span=SpanSlotIndex(f);bits=EvidenceIndex(f)
        modes={'stock':f._qualify,'span':span.qualify,'bitset':bits.qualify}
        # Actual copied raw must never issue an independent fact permit.
        assert span.qualify(*q)==bits.qualify(*q)==f._qualify(*q)
        values={};times={m:[]for m in modes};checks=0
        for trial in range(3):
            for m in modes if trial%2==0 else reversed(modes):
                t=time.perf_counter();values[m]=modes[m](*q);times[m].append(time.perf_counter()-t)
            assert values['stock']==values['span']==values['bitset'] and values['stock'][0]=='INSUFFICIENT';checks+=2
        counts={}
        for m,call in modes.items():
            ncur=0
            def profiler(frame,event,arg):
                nonlocal ncur
                if event=='call'and frame.f_code is lp.LiteralOccurrence.raw_sha.fget.__code__:ncur+=1
            prev=sys.getprofile();sys.setprofile(profiler)
            try:call(*q)
            finally:sys.setprofile(prev)
            counts[m]=ncur
        with bits.active()as actual:
            status,p=actual.qualify(*q);assert status=='INSUFFICIENT'and p is None
        med={k:statistics.median(v)for k,v in times.items()}
        output.append(dict(observations=n,matched_receipts=checks,profiled_original_raw_sha_calls=counts,median_seconds=med,raw_times=times,span_speedup=med['stock']/med['span'],bitset_vs_span_speedup=med['span']/med['bitset'],bitset_speedup=med['stock']/med['bitset'],copied_raw_refused=True))
        f.close()
    return dict(status='PASS',scope='actual dense shared fact qualifying copied raw source observations',results=output,execution_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.out,'x')as f:json.dump(run(),f,indent=2,sort_keys=True);f.write('\n')
