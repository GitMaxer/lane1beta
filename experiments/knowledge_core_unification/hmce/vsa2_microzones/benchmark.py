"""CPU experiment on two fixed seeds; synthetic, not native Flat acquisition.

Shared data within each vertex count. Group-held queries; one pair shares scalar
polarity, level and mask but differs in simplex occupancy. Include a separate
adversarial nullspace probe (not counted as held-query performance).
"""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
from .geometry import D, Geometry, Typed64, basis, encode, decode, rebin
from .memory import MemoryBank, Prototype, fit

SEEDS=(8311,8317)


def sample(spec,rng,levels,occupancy,known,noise,missing):
    k=known & (rng.random(D)>=missing)
    l=np.full(D,-1,dtype=np.int16); l[k]=np.clip(levels[k]+rng.integers(-1,2,k.sum()),0,63)
    w=np.zeros((D,spec.vertices)); w[k]=(1-noise)*occupancy[k]+noise*rng.dirichlet(np.ones(spec.vertices),k.sum())
    r=np.zeros(D); r[k]=.8
    return Typed64(spec,l,w,r,k)


def dataset(seed, spec):
    rng=np.random.default_rng(seed+100*spec.vertices)
    trains=[]; queries=[]; pairs=[]; clean=[]
    for i in range(24):
        mask=np.zeros(D,bool); mask[rng.choice(D,24,False)]=True
        lv=rng.integers(8,56,size=D); lv[~mask]=-1
        common=rng.dirichlet(np.ones(spec.vertices)*1.5,D)
        mid=spec.vertices//2
        # Same polarity, distinct symmetric mass. For >3 vertices select
        # differing radii, independent of the tested compression topology.
        for variant in (0,1):
            target=np.zeros((D,spec.vertices)); target[:,mid]=1
            for j in np.flatnonzero(mask):
                radius=0 if variant==0 else int(rng.integers(1,mid+1))
                target[j,mid-radius]=.5 if radius else 1
                target[j,mid+radius]=.5 if radius else 1
                if radius: target[j,mid]=0
            # Vary contrast independently of basis; hard pairs at lower strength.
            strength=.20+.50*(i%6)/5
            occurrence=(1-strength)*common+strength*target
            occurrence[~mask]=0
            true=Typed64(spec,lv,occurrence,np.where(mask,.8,0),mask)
            ident=f'{i:02d}-{variant}'
            clean.append((ident,true))
            groups=[(f'train-{g}',sample(spec,rng,lv,occurrence,mask,.10,.10)) for g in range(4)]
            trains.append(fit(ident,groups,min_groups=2))
            for regime,noise,missing in [('light',.10,.10),('sparse_noisy',.35,.40)]:
                for _ in range(2):
                    queries.append((ident,regime,sample(spec,rng,lv,occurrence,mask,noise,missing)))
        pairs.append((clean[-2][1],clean[-1][1]))
    # OOD here means unrelated level/shape, not verified out-of-world knowledge.
    for j in range(24):
        mask=np.zeros(D,bool); mask[rng.choice(D,24,False)]=True
        lv=rng.integers(0,64,size=D);lv[~mask]=-1
        w=rng.dirichlet(np.ones(spec.vertices),D);w[~mask]=0
        queries.append((None,'ood',Typed64(spec,lv,w,np.where(mask,.8,0),mask)))
    return trains,queries,pairs,clean


def alias_probe(spec):
    if spec.vertices==3:return None
    b,s=basis(spec); _,_,vh=np.linalg.svd(np.vstack([np.ones(spec.vertices),b[:,:2].T]),full_matrices=True)
    direction=vh[-1]; direction*=.95/spec.vertices/abs(direction).max()
    m=np.zeros(D,bool);m[:8]=True;lv=np.where(m,31,-1);r=np.where(m,.8,0)
    w=np.zeros((D,spec.vertices));w[m]=1/spec.vertices+direction
    a=Typed64(spec,lv,w,r,m);w2=np.zeros_like(w);w2[m]=1/spec.vertices-direction
    z=Typed64(spec,lv,w2,r,m)
    bank=MemoryBank(spec,[fit('a',[('g1',a),('g2',a)]),fit('z',[('g1',z),('g2',z)])])
    coarse=bank.route(a,mode='256',min_margin=0.);fine=bank.route(a,mode='512',min_margin=0.)
    return {'coarse_max_abs_difference':float(np.max(np.abs(encode(a,256).blocks-encode(z,256).blocks))),
            'fine_max_abs_difference':float(np.max(np.abs(encode(a,512).blocks-encode(z,512).blocks))),
            'coarse_status':coarse.status,'fine_candidate':fine.candidate}


def adjacency(spec,width):
    b,s=basis(spec); n=min(spec.vertices-1,width//D-2); z=b[:,:n]*s[:n]
    i,j=np.triu_indices(spec.vertices,1); d=np.linalg.norm(z[i]-z[j],axis=1); gap=j-i
    near=float(d[gap==1].mean());far=float(d[gap==spec.vertices-1].mean())
    return {'mean_adjacent':near,'extreme_distance':far,'far_near_ratio':float(far/near) if near else None}


def run(seed,spec,source=None):
    if source is None:
        trains,queries,pairs,clean=dataset(seed,spec)
    else:
        # Every geometry sees identical source-7 observations, group support,
        # identities and held queries. Coarsening is mass-preserving and linear.
        tr,q,pa,cl=source
        trains=[Prototype(p.identity,rebin(p.matrix,spec),p.support) for p in tr]
        queries=[(i,r,rebin(m,spec)) for i,r,m in q]
        pairs=[(rebin(a,spec),rebin(b,spec)) for a,b in pa]
        clean=[(i,rebin(m,spec)) for i,m in cl]
    bank=MemoryBank(spec,trains)
    data={'seed':seed,'vertices':spec.vertices,'topology':spec.topology,'bank_size':len(trains),
          'train_groups_per_identity':4,'clean_scalar_pair_aliases':sum(bool(np.allclose(a.cue64()[0],b.cue64()[0],atol=1e-7,rtol=0)) for a,b in pairs),
          'clean_scalar_pairs':len(pairs),'widths':{},'routes':{},'alias_probe':alias_probe(spec)}
    for width in (256,512):
        errors=[]; level_errors=0; maxerr=0.; nested=True
        for ident,m in clean:
            p=encode(m,width); approx=decode(p)
            error=np.abs(m.occupancy[m.known]-approx.occupancy[m.known]);errors.extend(error.flatten());maxerr=max(maxerr,float(error.max()))
            level_errors+=int(np.sum(m.level!=approx.level));nested &= encode(m,512).narrow().payload()==encode(m,256).payload()
        data['widths'][str(width)]={'bytes_with_packed_mask':4*width+8,'exact_basis':encode(clean[0][1],width).exact_basis,
            'occupancy_mae':float(np.mean(errors)),'max_abs_error':maxerr,'level_errors':level_errors,'exact_nested_prefix':nested,'anchor_geometry':adjacency(spec,width)}
    # Evaluate fixed thresholds, no tuning on held queries. Report ranking
    # separately from confident candidates and never equate a candidate to truth.
    for mode in ('256','512','cascade'):
        stats={regime:{'n':0,'top1_correct':0,'candidate_correct':0,'candidate_wrong':0,'abstain':0,'truth_in_shortlist':0,'fine_comparisons':0,'coarse_comparisons':0} for regime in ('light','sparse_noisy','ood')}
        start=time.perf_counter()
        for target,regime,m in queries:
            route=bank.route(m,mode=mode,top_k=8,min_margin=.003,min_facets=4,min_coverage=.5,max_score=.4)
            v=stats[regime];v['n']+=1
            v['top1_correct']+=int(target is not None and bool(route.hits) and route.hits[0].identity==target)
            v['candidate_correct']+=int(target is not None and route.candidate==target)
            v['candidate_wrong']+=int(route.candidate is not None and route.candidate!=target)
            v['abstain']+=int(route.candidate is None);v['truth_in_shortlist']+=int(target is not None and target in route.shortlist)
            v['fine_comparisons']+=route.fine_count;v['coarse_comparisons']+=route.coarse_count
        data['routes'][mode]={'regimes':stats,'elapsed_seconds':time.perf_counter()-start}
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[run(s,Geometry(k,t)) for s in SEEDS for k in (3,5,7) for t in ('simplex','ordinal','regional')]
    matched=[]
    for seed in SEEDS:
        source=dataset(seed,Geometry(7,'simplex'))
        matched.extend(run(seed,Geometry(k,t),source) for k in (3,5,7) for t in ('simplex','ordinal','regional'))
    report={'scope':'synthetic CPU candidate geometry; not native Flat or fact validation','seeds':list(SEEDS),
            'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'results':rows,'matched_source7':matched}
    a.out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    for x in rows:
        s=x['routes']; print(x['seed'],x['vertices'],x['topology'],'MAE256',round(x['widths']['256']['occupancy_mae'],5),
              'light / sparse / OOD wrong',[(m,s[m]['regimes']['light']['candidate_correct'],s[m]['regimes']['sparse_noisy']['candidate_correct'],s[m]['regimes']['ood']['candidate_wrong']) for m in s])

if __name__=='__main__':main()
