import json,time,sys
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle,Key,code
def key(i):return Key('entity'+str(i//4),'role'+str(i%2),'context'+str(i%4),'relation','source'+str(i))
def reconstruct(m,truth):
    out=[np.zeros(m.d,dtype=np.int32)for _ in m.bundles];loads=[0]*len(out)
    for k,(rev,p) in truth.items():
        e=m.directory[k];assert e.revision==rev
        out[e.shard]+=code(m.seed,k,m.d)*m.book[p];loads[e.shard]+=1
    assert loads==m.loads and set(m.directory)==set(truth)and all(np.array_equal(a,b)for a,b in zip(out,m.bundles))
def state(m):return (m.epoch,dict(m.directory),dict(m.tombstones),tuple(q.tobytes()for q in m.bundles),tuple(m.loads))
def one(seed):
    g=np.random.default_rng(seed);m=VersionedBundle(seed,512,64,4,'balanced',32,True);truth={};last={};counts=dict(insert=0,replace=0,retract=0,invalid=0,read=0,verified=0,refused=0,wrong=0,reconstruction=0,stale_receipt_refused=0)
    for i in range(128):k=key(i);p=int(g.integers(64));m.insert(k,0,p);truth[k]=(0,p);last[k]=0
    start=time.monotonic()
    for step in range(2048):
        k=key(int(g.integers(384)));op=int(g.integers(5));p=int(g.integers(64))
        if k not in truth:
            rev=last.get(k,-1)+1;assert m.insert(k,rev,p);truth[k]=(rev,p);last[k]=rev;counts['insert']+=1
        else:
            rev,old=truth[k]
            if op==0:
                prior=m.query(k,rev);m.replace(k,rev,old,rev+1,p);truth[k]=(rev+1,p);last[k]=rev+1;counts['replace']+=1
                assert not m.current_receipt(k,prior);counts['stale_receipt_refused']+=1
            elif op==1:
                prior=m.query(k,rev);m.retract(k,rev,old,rev+1);del truth[k];last[k]=rev+1;counts['retract']+=1
                assert m.query(k,rev)['status']=='unqualified' and not m.current_receipt(k,prior);counts['stale_receipt_refused']+=1
            elif op==2:
                snap=state(m)
                try:m.replace(k,rev,(old+1)%64,rev+1,p);raise AssertionError('foreign proof accepted')
                except ValueError:pass
                assert state(m)==snap;counts['invalid']+=1
            elif op==3:
                snap=state(m)
                try:m.retract(k,rev,old,rev);raise AssertionError('stale revocation')
                except ValueError:pass
                assert state(m)==snap;counts['invalid']+=1
            else:
                q=m.query(k,rev);counts['read']+=1
                if q['status']=='verified':
                    counts['verified']+=1
                    if q['candidate']!=old:counts['wrong']+=1
                else:counts['refused']+=1;assert q['candidate'] is None
                assert m.query(k,rev+1)['status']=='unqualified'
        if step%64==0:reconstruct(m,truth);counts['reconstruction']+=1
    reconstruct(m,truth);counts['reconstruction']+=1;assert counts['wrong']==0
    return dict(seed=seed,opportunities=2048,active=len(truth),shards=len(m.bundles),counts=counts,seconds=time.monotonic()-start,**m.logical_bytes())
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps([one(s)for s in(8841,8843,8847,8849)],indent=2)+'\n')
