"""Full authority + exact receipt benchmark (no native jobs)."""
from collections import defaultdict
import hashlib,time,statistics,json,sys
from batch_factor import BatchFactor,h,previous
from test_hmce_identity_factor import witness


def digest(receipts):
    z=hashlib.sha256()
    for r in receipts:
        for field in ('observation_sha','identity_digest','claim_sha','reference_digest','factor_sha'):z.update((getattr(r,field)or '').encode())
        z.update(r.values)
    return z.hexdigest()


def setup(seed,d,n,rich=False):
    b=h.ib.IdentityBinding();rows=[]
    if not rich:rows=[witness(b,f's{i}',0,f'id{i}',f'Name{i}') for i in range(n)]
    else:
        for i in range(n):
            name=f'Ána{i}';raw=f'entity[id{i}] name[{name}] giver 12 kg not warning archive route'.encode()
            def sp(z,start=0):j=raw.index(z,start);return h.tg.Span(j,j+len(z))
            obs=h.tg.Observation(f's{i}',0,raw,sp(name.encode()),(h.tg.AField('mass',sp(b'12',raw.index(b'giver')),0,100,'kg'),),(h.tg.BField('pragmatics','warning',False,sp(b'not warning')),),sp(b'giver'),(sp(b'archive'),),(sp(b'route'),));pin=b.register(f's{i}',0,f'g{i}',raw);rows.append((obs,pin))
    return b,rows


def factory(mode,b,seed,d,n):
    if mode=='stock':return h.OpaqueIdentityFactor(b,seed,d)
    kw={'max_entries':n,'max_bytes':n*((d+7)//8)}
    if mode=='scalar_packed':return previous.BoundedFactor(b,seed,d,**kw)
    return BatchFactor(b,seed,d,max_batch=256,**kw)


def issue(obj,rows,mode,batch=64):
    if mode!='batch':return tuple(obj.issue(*r) for r in rows)
    return tuple(r for i in range(0,len(rows),batch)for r in obj.issue_many(tuple(rows[i:i+batch])))


def panel(seed,d,n,repeat,rounds,batch=64,rich=False):
    b,rows=setup(seed,d,n,rich);warm=[rows[(i*19+3)%n]for i in range(n*repeat)];modes=('stock','scalar_packed','batch','batch_single');data=defaultdict(list);matches=set();warm_matches=set();logical={}
    for trial in range(rounds):
        for mode in modes[trial%len(modes):]+modes[:trial%len(modes)]:
            obj=factory(mode,b,seed,d,n);obj.set_reference(*rows[0]);t=time.perf_counter_ns();cold=issue(obj,rows,mode,batch);t1=time.perf_counter_ns();hot=issue(obj,warm,mode,batch);t2=time.perf_counter_ns();matches.add(digest(cold));warm_matches.add(digest(hot))
            data[mode].append((t1-t,t2-t1));logical[mode]=(sum(len(v)for v in obj._cache.values()) if mode=='stock' else obj.stats())
    assert len(matches)==len(warm_matches)==1
    return dict(seed=seed,dim=d,n=n,repeat=repeat,batch=batch,rich_typed=rich,source_rows_compared=n*(repeat+1),cold_sha=next(iter(matches)),warm_sha=next(iter(warm_matches)),raw_ns_samples=data,median_ns={k:dict(cold=statistics.median(v[0]for v in vals),warm=statistics.median(v[1]for v in vals))for k,vals in data.items()},logical_payload=logical)

if __name__=='__main__':
    # Four exact historical panels: 128 cold + 896 warm =1024 actual checked receipts each.
    panels=[panel(s,d,128,7,5) for s,d in ((9131,516),(9133,516),(9151,2048),(9157,527))]
    # Larger source inventory, 512 unique active current sources and 4096 warm lookups.
    panels.append(panel(9173,516,512,8,4,128));panels.append(panel(9181,516,256,7,5,128,rich=True))
    open(sys.argv[1],'w').write(json.dumps(panels,indent=2)+'\n')
    for p in panels:
        print(p['seed'],p['dim'],p['source_rows_compared'],'exact',p['median_ns'])
