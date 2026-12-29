"""Dense selected slot qualification with actual shared registries."""
import argparse,json,statistics,sys,time
import relational_fact_proposal as lp
import panel as rp
from slot_index import SlotIndex
from span_proof import SpanSlotIndex
from test_index import query
def add(f,i):
    g,r,c='Mia','Ada','north';sid=f'source-{i}'
    raw=f'{sid}: {g} -> {r} @ {c}'.encode();rs=[];cursor=raw.index(b': ')+2
    for role,cls,v in (('giver','person',g),('receiver','person',r),('context','place',c)):
        b=v.encode();start=raw.index(b,cursor);cursor=start+len(b)
        x=lp.LiteralOccurrence(rp.SCOPE,sid,0,f'{sid}:{role}',raw,start,cursor,role,cls,v);f.sources.add(x);rs.append(x)
    o=lp.FactObservation(sid,f'group-{i}',*rs);f.observe(o);return o
def run():
    output=[]
    for n in (16,64,256,512):
        f=lp.FactSlotRegistry(lp.Registry(),cap=2048);qr=lp.Registry()
        obs=[add(f,i)for i in range(n)]
        slot=SlotIndex(f);span=SpanSlotIndex(f)
        queries=(query(qr,'qg','Mia','giver','north'),query(qr,'qr','Ada','receiver','north'),query(qr,'qu','Other','giver','north'))
        modes={'stock':f._qualify,'slot':slot.qualify,'span':span.qualify}
        # Cold index construction not included in steady-state read timings.
        assert slot.qualify(*queries[0])==span.qualify(*queries[0])==f._qualify(*queries[0])
        times={m:[]for m in modes};checks=0
        for trial in range(3):
            values={}
            for m in modes if trial%2==0 else reversed(modes):
                t=time.perf_counter();values[m]=[modes[m](*q)for q in queries];times[m].append(time.perf_counter()-t)
            assert values['stock']==values['slot']==values['span'];checks+=len(queries)*2
        counts={}
        for m,call in modes.items():
            ncur=0
            def profiler(frame,event,arg):
                nonlocal ncur
                if event=='call'and frame.f_code is lp.Registry.current.__code__:ncur+=1
            prev=sys.getprofile();sys.setprofile(profiler)
            try:call(*queries[0])
            finally:sys.setprofile(prev)
            counts[m]=ncur
        assert counts=={'stock':3*n+2,'slot':3*n+2,'span':2},counts
        # Re-evaluate current source proof in a new call after source conflict
        # and after revocation, with exact same original qualifier digest.
        import dataclasses
        o=obs[0];bad=dataclasses.replace(o.giver,occurrence_id='other-role',role='receiver')
        f.sources.add(bad)
        assert f._qualify(*queries[0])==slot.qualify(*queries[0])==span.qualify(*queries[0])
        with span.active()as actual:
            status,p=actual.qualify(*queries[0]);assert status=='QUALIFIED'and actual.current(p,*queries[0]);f.sources.revoke('other-role');assert not actual.current(p,*queries[0])
        assert f._qualify(*queries[0])==slot.qualify(*queries[0])==span.qualify(*queries[0])
        med={k:statistics.median(v)for k,v in times.items()}
        output.append(dict(observations=n,source_receipts=3*n,matched_receipts=checks,profiled_original_registry_current_calls=counts,median_seconds=med,raw_times=times,slot_speedup=med['stock']/med['slot'],span_speedup=med['stock']/med['span'],conflict_revoke_exact=True))
        f.close()
    return dict(status='PASS',scope='actual dense shared FactSlotRegistry synthetic source observations',results=output,execution_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.out,'x')as f:json.dump(run(),f,indent=2,sort_keys=True);f.write('\n')
