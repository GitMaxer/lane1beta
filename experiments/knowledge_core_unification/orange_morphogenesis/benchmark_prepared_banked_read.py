"""M34 exact read equivalence and amortized CPU timing; controlled artificial
source aliases with actual native BPE one-token numeric views. No semantic
capacity claim, scale measures detached owner+cue bank read path only.
"""
from pathlib import Path
import argparse,json,time,statistics
import numpy as np
from .local_chart_revision import LocalChartOwner
from .orthogonal_revision import OrthogonalOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .banked_cue import BankedCue
from .prepared_banked_read import prepare
from .benchmark_scope_operator import Native,ASSETS,NAMES
from .benchmark_bpe_geometry_acquisition import feature
from .local_dendritic_intervention import unit


def run(seed,width,count,kind,n,compact_mode=False):
    rng=np.random.default_rng(seed+width+count);basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];counter=0
    def generate(d,key=None):
        nonlocal counter
        counter+=1;b=rng.normal(0,.3,width);eps=rng.normal(0,.03/np.sqrt(width),width);g=f'm:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps))
        return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.):return [generate(s*m*basis[i],key) for _ in range(count)]
    names=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1];names=list(rng.permutation(names));keys=list(dict.fromkeys(tuple(n.ids(x)) for x in names))[:count];assert len(keys)==count
    other=list(dict.fromkeys(tuple(n.ids(x)) for x in names))[count:count+48];assert len(other)>=48
    owner=(LocalChartOwner if kind=='local' else OrthogonalOwner)(width);revoke_group=None
    for i in range(6):
        fr=[r for s in (-1,1) for r in source(i,8,s=s)];cr=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(fr);rng.shuffle(cr)
        if i==0:revoke_group=fr[0].group
        owner=owner.acquire(fr,cr,expected_digest=owner.digest())
    for j,k in enumerate(keys):
        i=j%6;s=1 if j%2==0 else -1;m=1.+.01*(j%3);owner=owner.bind(k,source(i,4,k,s,m),source(i,4,k,s,m),expected_digest=owner.digest())
    op=owner.digest();cache={}
    def cue(key,phase):
        if key not in cache:cache[key]=np.asarray(feature(n.views(key),'position_map'))
        a,b=rng.choice(12,size=2,replace=False);offset=phase*12;nu=np.asarray(feature(n.views(other[offset+a]+other[offset+b]),'position_map'));return tuple(map(float,unit(cache[key]+.1*nu)))
    stack=None;j=0
    for start in range(0,count,24):
        f=[];c=[]
        for k in keys[start:start+24]:
            for _ in range(3):j+=1;f.append(CueObservation(f'f:{j}',cue(k,0),k));c.append(CueObservation(f'c:{j}',cue(k,1),k))
        # Cross-calibration samples independent of old bank evidence.
        for k in keys[max(0,start-24):start]:j+=1;c.append(CueObservation(f'cross:{j}',cue(k,1),k))
        for k in other[24:30]:j+=1;c.append(CueObservation(f'negative:{j}',cue(k,1),None))
        if stack is None:
            b=fit_support(owner,f,c,expected_owner=op);stack=BankedCue.start(b,expected_digest=b.digest())
        else:stack=stack.extend(owner,f,c,expected_owner=op,expected_digest=stack.digest())
    sp=stack.digest();queries=[]
    for _ in range(96):
        q=tuple(keys[int(i)] for i in rng.integers(len(keys),size=int(rng.choice((1,2,3,8)))));queries.append(tuple(cue(k,2) for k in q))
    for _ in range(32):queries.append((cue(other[int(rng.integers(30,48))],2),))
    queries=tuple(queries);t=time.perf_counter();reference=tuple(stack.read(owner,q,expected_owner=op,expected_digest=sp) for q in queries);direct=time.perf_counter()-t
    t=time.perf_counter();p=prepare(owner,stack,expected_owner=op,expected_cue=sp);pp=p.digest();compile_time=time.perf_counter()-t
    times=[]
    for _ in range(5):
        t=time.perf_counter();fast=p.read_many(queries,expected_owner=op,expected_cue=sp,expected_plan=pp);times.append(time.perf_counter()-t);assert fast==reference
    rev=owner.revoke(revoke_group,expected_digest=op);stale=p.read_many(queries,expected_owner=rev.digest(),expected_cue=sp,expected_plan=pp);assert all(x.status=='foreign_generation' for x in stale)
    refreshed=stack.refresh(owner,rev,expected_old=op,expected_new=rev.digest(),expected_digest=sp);rp=prepare(rev,refreshed,expected_owner=rev.digest(),expected_cue=refreshed.digest());subset=queries[:12];assert rp.read_many(subset,expected_owner=rev.digest(),expected_cue=refreshed.digest(),expected_plan=rp.digest())==tuple(refreshed.read(rev,q,expected_owner=rev.digest(),expected_digest=refreshed.digest()) for q in subset)
    med=statistics.median(times);payload=len(json.dumps([p.banks,p.vetoes,p.atoms,p.aliases],separators=(',',':'),allow_nan=False).encode());assert n.initial==n.pins()
    result=dict(seed=seed,width=width,count=count,kind=kind,banks=len(stack.banks),aliases=len(owner.active_aliases()),queries=len(queries),exact=len(queries)*5,admitted=sum(x.vector is not None for x in reference),direct_s=direct,compile_s=compile_time,batch_median_s=med,speedup=direct/med,including_compile_speedup=direct/(compile_time+med),snapshot_json_bytes=payload,stale_refused=len(stale),refreshed_exact=len(subset),vetoes=len(stack.vetoes))
    if compact_mode:
        from .compact_prepared_read import compact
        t=time.perf_counter();cp=compact(p,expected_plan=pp,expected_owner=op,expected_cue=sp);cpin=cp.digest();extra=time.perf_counter()-t;c_times=[]
        for _ in range(5):
            t=time.perf_counter();actual=cp.read_many(queries,expected_owner=op,expected_cue=sp,expected_plan=cpin);c_times.append(time.perf_counter()-t);assert actual==reference
        cmed=statistics.median(c_times);cbytes=len(json.dumps([cp.pins,cp.banks,cp.vetoes,cp.atoms,cp.aliases],separators=(',',':'),allow_nan=False).encode());assert all(x.status=='foreign_generation' for x in cp.read_many(queries,expected_owner=rev.digest(),expected_cue=sp,expected_plan=cpin))
        cr=compact(rp,expected_plan=rp.digest(),expected_owner=rev.digest(),expected_cue=refreshed.digest());assert cr.read_many(subset,expected_owner=rev.digest(),expected_cue=refreshed.digest(),expected_plan=cr.digest())==rp.read_many(subset,expected_owner=rev.digest(),expected_cue=refreshed.digest(),expected_plan=rp.digest())
        result.update(compact_exact=len(queries)*5,compact_unique_receipts=len(cp.pins),compact_json_bytes=cbytes,compact_compile_s=extra,compact_batch_median_s=cmed,compact_speedup_vs_prepared=med/cmed,compact_speedup_vs_direct=direct/cmed,compact_total_speedup=direct/(compile_time+extra+cmed),compact_stale_refused=len(queries),compact_refresh_exact=len(subset))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed,width in ((34101,256),(34111,512)):
        n=Native(a.assets,seed)
        for kind in ('local','orthogonal'):
            for count in (24,96,192):
                r=run(seed,width,count,kind,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='detached source-qualified bank exact prepared batch read, actual native BPE numerical cues, CPU timing',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
