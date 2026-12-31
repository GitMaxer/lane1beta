"""M128 current source-linked discovered domains on WISDM physical pairs.
Unlabelled geometry FIT, disjoint unlabelled CAL, independent witnessed
mutable SUPPORT, HELD. Activity codes only identify recording provenance
and never enter model or query. No spoken semantics claim.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .wisdm_sensor_geometry import PHRASES,WISDM_SHA
from .benchmark_wisdm_physical_views import read_cache
from .paired_physical_embedding import fit_embedding,choose_clusters,mismatch
from .physical_domain_inventory import build_geometry,empty,add,revoke,admit,resolve
from .cue_grounded_refinement import relmse

def run(seed,cache,users):
    rng=np.random.default_rng(seed);u=list(map(int,rng.permutation(users)));parts={'fit':u[:16],'cal':u[16:26],'support':u[26:34],'held':u[34:]}
    def pack(part):
        rows=[(p,a) for p in parts[part] for a in PHRASES];rng.shuffle(rows)
        x,y=(np.stack([cache[p,a]['signature'][w] for p,a in rows]) for w in (0,1))
        sources=[sha256(f'{WISDM_SHA}:{p}:{a}:paired-window'.encode()).hexdigest() for p,a in rows];groups=[str(p) for p,a in rows]
        return x,y,sources,groups
    x,y,fs,fg=pack('fit');a,b,cs,cg=pack('cal');s,t,ss,sg=pack('support');h,j,hs,hg=pack('held')
    model=fit_embedding(x,y,fg,'pair',seed=seed);_,d,k,c,_,_=choose_clusters(model,x,y,a,b,cg,seed)
    geom=build_geometry(WISDM_SHA,fs,fg,model,d,c,zip(cs,cg,a,b));gp=geom.digest();o=empty(geom,gp);qualified=0
    for source,participant,x0,y0 in zip(ss,sg,s,t):
        out=add(geom,o,source,participant,x0,y0,expected_geometry=gp,expected_owner=o.digest())
        if out is not None:o=out;qualified+=1
    kw=dict(expected_geometry=gp,expected_owner=o.digest())
    truth=[];receipt=[];relative=[];baseline=[]
    global_mean=np.mean([(np.asarray(v.before)+np.asarray(v.after))*.5 for v in o.observations],axis=0)
    for x0,y0 in zip(h,j):
        q=admit(geom,o,x0,y0,**kw);receipt.append(q);truth.append((x0,y0))
        if q is not None:
            v=resolve(geom,o,q,x0,y0,**kw,expected_receipt=q.digest());assert v==q.field
            target=(x0+y0)*.5;relative.append(float(relmse(v,target)));baseline.append(float(relmse(global_mean,target)))
    p=mismatch(hg,seed+20);negative=sum(admit(geom,o,x0,j[ix],**kw) is not None for x0,ix in zip(h,p))
    # Pick up to three current support domains in canonical order, no
    # selection by held outcome; independent revocation transactions.
    result=[]
    for domain in sorted(set(v.domain for v in o.observations))[:3]:
        source=next(v.source for v in o.observations if v.domain==domain);rev=revoke(geom,o,source,**kw);nk=dict(expected_geometry=gp,expected_owner=rev.digest())
        stale=affected=unaffected=changed=refused=0
        for (x0,y0),q in zip(truth,receipt):
            if q is None:continue
            stale+=int(resolve(geom,rev,q,x0,y0,**nk,expected_receipt=q.digest()) is None)
            z=admit(geom,rev,x0,y0,**nk)
            if q.domain==domain:
                affected+=1;changed+=int(z is not None and z.field!=q.field);refused+=int(z is None)
            else:
                assert z is not None and z.field==q.field and z.proof==q.proof;unaffected+=1
        try:add(geom,rev,source,'foreign',h[0],j[0],**nk)
        except ValueError:pass
        else:raise AssertionError('tombstoned source re-added')
        result.append(dict(domain=domain,stale_rejected=stale,affected=affected,changed=changed,refused=refused,unaffected_exact=unaffected))
    blocked=revoke(geom,o,fs[0],**kw)
    try:admit(geom,blocked,h[0],j[0],expected_geometry=gp,expected_owner=blocked.digest())
    except ValueError:pass
    else:raise AssertionError('retired geometry accepted')
    return dict(seed=seed,dim=d,k=k,participants={k:len(v) for k,v in parts.items()},cal_qualified_domains=sum(v is not None for v in geom.limits),support_total=len(s),support_qualified=qualified,active_support_domains=len({v.domain for v in o.observations}),held_total=len(h),held_qualified=sum(q is not None for q in receipt),mismatched_accept=negative,mismatched_total=len(h),physical_relative_mse=float(np.mean(relative)) if relative else None,global_mean_relative_mse=float(np.mean(baseline)) if baseline else None,geometry_retirement_blocked=True,revocations=result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();cache,users=read_cache(a.assets/'wisdm'/'views.npz');out=[]
    for seed in (128101,128111,128121):
        z=run(seed,cache,users);out.append(z);print(z,flush=True)
        a.out.write_text(json.dumps(dict(scope='current source-qualified discovered physical domains, immutable FIT/CAL geometry and witnessed SUPPORT lifecycle, held pair/negative qualification',source='https://doi.org/10.24432/C5HK59',archive_sha=WISDM_SHA,panels=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
