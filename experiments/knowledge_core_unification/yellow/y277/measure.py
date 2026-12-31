"""Actual source generation audit, separate explicit replicated scalability fixture."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from ..y276.bank import Bank,canonical,digest
from ..y268.audit import decode
from .trie import put,proof,verify,tree_root,independent_root,update_root

def actual(path):
    c=json.loads(path.read_text())['capture'];owner=c['owner_pin'];enc=c['encoder']['sha256']
    b=Bank(owner,enc);groups={}
    for r in c['rows']:
        src=r['source'];sm=dict(pins=r['pins'],cue=r['cue'],ids=r['ids'],split=r['split']);rm=dict(clock=c['clock'],gains=r['gains'],sign=r.get('sign'))
        groups.setdefault(src,(sm,[]))[1].append((rm,decode(r['vectors']),np.array(r['winners'],dtype='u1')))
    for src,(sm,rec) in groups.items():b.replace(src,0,sm,rec,expected_root=b.root)
    # Test-only inspect canonical logical manifest, no native or source policy hooks.
    data=json.loads(canonical(b._sources));node=None
    for s,v in data.items():node,_=put(node,s,v)
    root=tree_root(node,owner,enc);assert independent_root(data,owner,enc)==root
    old_data=json.loads(canonical(data))
    checked=stale=neighbors=0;nodes=[];sizes=[]
    for i,(s,v) in enumerate(old_data.items()):
        p=proof(node,s);assert verify(owner,enc,root,s,p,v)
        sizes.append(len(p['steps']))
        tomb=dict(revision=v['revision'],active=False,meta_digest=digest(canonical(v['meta'])),records={})
        pr,pp=update_root(owner,enc,root,s,p,v,tomb);new,n=put(node,s,tomb);nr=tree_root(new,owner,enc)
        data[s]=tomb;assert nr==pr==independent_root(data,owner,enc);assert verify(owner,enc,nr,s,pp,tomb)
        assert not verify(owner,enc,nr,s,p,v);stale+=1
        # Model only current logical commitment; verify independently against actual Y276 bank revocation.
        b.revoke(s,v['revision'],expected_root=b.root);assert b._sources==data
        if i+1<len(old_data):
            nxt=list(old_data)[i+1];v2=old_data[nxt]
            assert verify(owner,enc,nr,nxt,proof(new,nxt),v2);neighbors+=1
        checked+=1;nodes.append(n);node,root=new,nr
    for i in range(10):
        s=f'unseen:{i}';assert verify(owner,enc,root,s,proof(node,s),absent=True)
    return dict(seed=c['seed'],sources=len(data),updates=checked,stale_refused=stale,neighbor_proofs=neighbors,absent_proofs=10,
                nodes_mean=float(np.mean(nodes)),nodes_max=max(nodes),proof_depth_mean=float(np.mean(sizes)),proof_depth_max=max(sizes)),list(old_data.values())

def scale(n,templates):
    owner='detached-scale-owner';enc='detached-scale-encoder'
    # Replicated observed manifest shapes under synthetic keys; not new independent observations.
    data={f'synthetic:{i:06d}':templates[i%len(templates)] for i in range(n)}
    t0=time.perf_counter();node=None
    for s,v in data.items():node,_=put(node,s,v)
    build=time.perf_counter()-t0;root=tree_root(node,owner,enc);assert root==independent_root(data,owner,enc)
    names=list(data);times=[];flat=[];proof_times=[];nodes=[];depth=[]
    for i in range(12):
        s=names[(i*7919)%n];old=data[s];new=dict(revision=old['revision'],active=False,meta_digest=digest(canonical(old['meta'])),records={})
        p=proof(node,s);depth.append(len(p['steps']));t=time.perf_counter();nr,pp=update_root(owner,enc,root,s,p,old,new);proof_times.append(time.perf_counter()-t)
        t=time.perf_counter();node,k=put(node,s,new);r2=tree_root(node,owner,enc);times.append(time.perf_counter()-t)
        assert nr==r2 and verify(owner,enc,r2,s,pp,new);nodes.append(k);root=r2;data[s]=new
        # Actual Y276 flat-root algorithm including whole manifest serialization and hashing.
        t=time.perf_counter();digest(canonical(dict(owner=owner,encoder=enc,sources=data)));flat.append(time.perf_counter()-t)
    assert root==independent_root(data,owner,enc)
    return dict(sources=n,updates=12,build_seconds=build,update_median_s=statistics.median(times),proof_update_median_s=statistics.median(proof_times),
                flat_reseal_median_s=statistics.median(flat),nodes_mean=float(np.mean(nodes)),nodes_max=max(nodes),proof_depth_max=max(depth),serialized_logical_bytes=len(canonical(data)))
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[];templates=[]
    for path in a.paths:r,t=actual(path);rows.append(r);templates+=t
    scales=[scale(n,templates) for n in (1024,4096,16384,32768)]
    out=dict(actual=rows,scales=scales);print(json.dumps(out,indent=2));a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
