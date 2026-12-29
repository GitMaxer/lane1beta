"""Actual shared FactSlotRegistry benchmark; synthetic independent source observations."""
import argparse,json,statistics,sys,time
import relational_fact_proposal as lp
import panel as rp
from slot_index import SlotIndex
from test_index import query
def add(f,i,w,revision=0,status='positive',rival=False):
    g=f'Cue{i:04d}';r=f'Partner{i:04d}'if not rival else 'Rival';c=f'Archive{i%7}';sid=f'{i}-{w}'
    raw=f'{sid}: {g} -> {r} @ {c}'.encode();rs=[];cursor=raw.index(b': ')+2
    for role,cls,v in (('giver','person',g),('receiver','person',r),('context','place',c)):
        b=v.encode();start=raw.index(b,cursor);cursor=start+len(b)
        x=lp.LiteralOccurrence(rp.SCOPE,sid,revision,f'{sid}:{revision}:{role}',raw,start,cursor,role,cls,v);f.sources.add(x);rs.append(x)
    o=lp.FactObservation(f'{sid}:{revision}',f'group-{w}',*rs,status);f.observe(o);return o
def run():
    output=[]
    for n in (16,64,256,512,1024):
        f=lp.FactSlotRegistry(lp.Registry(),cap=2048);qr=lp.Registry()
        for i in range(n//2):
            for w in (0,1):add(f,i,w)
        idx=SlotIndex(f);queries=[]
        for i in (0,n//4,n//2-1):
            queries.extend((query(qr,f'q{i}g',f'Cue{i:04d}','giver',f'Archive{i%7}'),query(qr,f'q{i}r',f'Partner{i:04d}','receiver',f'Archive{i%7}')))
        queries.append(query(qr,'unknown','Unseen','giver','Archive0'))
        start=time.perf_counter();initial=idx.qualify(*queries[0]);build=time.perf_counter()-start
        assert initial==f._qualify(*queries[0])
        times={'stock':[],'index':[]};trials=3;checks=0
        for trial in range(trials):
            vals={}
            for arm in ('stock','index')if trial%2==0 else('index','stock'):
                call=f._qualify if arm=='stock'else idx.qualify;start=time.perf_counter();vals[arm]=[call(*q)for q in queries];times[arm].append(time.perf_counter()-start)
            assert vals['stock']==vals['index'];checks+=len(queries)
        counts={}
        for arm in ('stock','index'):
            c=0
            def profile(frame,event,arg):
                nonlocal c
                if event=='call'and frame.f_code is lp.FactSlotRegistry._valid.__code__:c+=1
            old=sys.getprofile();sys.setprofile(profile)
            try:(f._qualify if arm=='stock'else idx.qualify)(*queries[0])
            finally:sys.setprofile(old)
            counts[arm]=c
        assert counts=={'stock':n,'index':2},counts
        # New source contradiction and current source withdrawal must take effect.
        with idx.active() as actual:
            status,p=actual.qualify(*queries[0]);assert status=='QUALIFIED'and actual.current(p,*queries[0])
            o=add(f,0,2,rival=True);assert not actual.current(p,*queries[0]);assert actual.qualify(*queries[0])[0]=='CONFLICT'
            f.sources.revoke(o.context.occurrence_id);assert actual.qualify(*queries[0])[0]=='QUALIFIED'
        assert idx.qualify(*queries[0])==f._qualify(*queries[0])
        med={k:statistics.median(v)for k,v in times.items()}
        output.append(dict(observations=n,source_receipts=3*n,queries=len(queries),trials=trials,exact_receipts=checks,profiled_valid_calls=counts,median_seconds=med,raw_times=times,wall_speedup=med['stock']/med['index'],cold_index_first_qualify_seconds=build,rebuilds=idx.rebuilds,conflict_revoke=True))
        f.close()
    return dict(status='PASS',scope='actual source-only FactSlotRegistry detached synthetic observed sources',results=output,execution_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.out,'x')as f:json.dump(run(),f,indent=2,sort_keys=True);f.write('\n')
