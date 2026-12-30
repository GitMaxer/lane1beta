"""Preregisterable seeded cross-family held-group benchmark, no runtime."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .cross_family_topology import Bank

MODES=('local_fixed','local_learned','shuffled_global','flat_marginal','flat_covariance','global')
SEEDS=(9301,9311,9323,9341,9371,9391)
PATTERNS=tuple(tuple(1 if (x>>i)&1 else -1 for i in range(4)) for x in range(16))
LEGAL=tuple(i for i,p in enumerate(PATTERNS) if sum(a>0 for a in p)%2==0)
UNSEEN=tuple(i for i in range(16) if i not in LEGAL)


def layout(rng,world):
    free=set(range(64));edges=[]
    for e in range(8):
        same=world=='within' or (world=='mixed' and e<4)
        possible=tuple((a,b) for a in sorted(free) for b in sorted(free)
                       if a<b and ((a//8==b//8)==same))
        a,b=possible[int(rng.integers(len(possible)))]
        free.remove(a);free.remove(b);edges.append((a,b,e%4))
    return edges


def window(rng,edges,label,missing,noise=.06,*,independent=False,ticks=64):
    # All unmasked per-facet distributions balanced, anti-thetic pairs.
    z=rng.choice((-1.,1.),size=(ticks//2,64))
    magnitude=rng.uniform(.75,1.,size=z.shape)
    for a,b,k in edges:
        if not independent:
            flip=np.where(rng.random(len(z))<noise,-1.,1.)
            z[:,b]=z[:,a]*PATTERNS[label][k]*flip
    x=np.concatenate((magnitude*z,-magnitude*z),axis=0)
    x=x[rng.permutation(len(x))]
    m=rng.random(x.shape)>=missing;x[~m]=0.
    return x,m


def data(seed,world):
    rng=np.random.default_rng(seed);pairs=layout(rng,world);out={}
    # One observation = one explicitly named independent group.
    for split,reps,miss in (('fit',6,(.0,.10)),('cal',4,(.0,.5)),('held',8,(.0,.5))):
        rows=[]
        for label in LEGAL:
            for j in range(reps):
                m=miss[j%2];x,k=window(rng,pairs,label,m)
                rows.append((str(label),f'{split}-{label}-{j}',x,k))
        out[split]=tuple(rows)
    for split,reps in (('cal_neg',2),('held_neg',4)):
        rows=[]
        for label in UNSEEN:
            for j in range(reps):
                m=(0.,.5)[j%2];x,k=window(rng,pairs,label,m)
                rows.append(('unseen',f'{split}-{label}-{j}',x,k))
        for j in range(len(UNSEEN)*reps):
            x,k=window(rng,pairs,0,(0.,.5)[j%2],independent=True)
            rows.append(('iid',f'{split}-iid-{j}',x,k))
        out[split]=tuple(rows)
    return pairs,out


def stats(results):
    return dict(correct=sum(a==b for a,b,_ in results),
                wrong=sum(b is not None and a!=b for a,b,_ in results),
                refused=sum(b is None for a,b,_ in results),n=len(results))


def run(seed,world,budget=8):
    pairs,rows=data(seed,world);truth={(a,b)for a,b,_ in pairs};out={}
    for mode in MODES:
        t=time.perf_counter();b=Bank.fit(rows['fit'],mode,budget,seed=seed).calibrate(rows['cal'],rows['cal_neg'])
        fit_s=time.perf_counter()-t;t=time.perf_counter()
        held=b.evaluate(rows['held']);neg=b.evaluate(rows['held_neg'])
        elapsed=time.perf_counter()-t
        slots=b.layout.slots
        out[mode]=dict(full=stats(held[::2]),half=stats(held[1::2]),
            unseen=stats(neg[:len(neg)//2]),iid=stats(neg[len(neg)//2:]),
            learned_true_pairs=len({(i,j)for i,j,_ in slots}&truth),
            cross_family_slots=sum(i//8!=j//8 for i,j,_ in slots),
            slots=[list(r) for r in slots],slot_count=len(slots),layout_bytes=b.layout.layout_bytes,
            prototype_numeric_bytes=b.means.nbytes+b.support.nbytes,
            query_coobserved_pair_slots=sum(i!=j for i,j,_ in slots),
            threshold=[b.max_distance,b.min_margin if np.isfinite(b.min_margin) else None,b.min_coverage],
            calibrated=b.calibrated,fit_seconds=fit_s,held_seconds=elapsed)
    return dict(seed=seed,world=world,pairs=pairs,data=out)


def aggregate(rows):
    out={}
    for row in rows:
        world=row['world'];a=out.setdefault(world,{})
        for mode,d in row['data'].items():
            b=a.setdefault(mode,{k:{x:0 for x in ('correct','wrong','refused','n')} for k in ('full','half','unseen','iid')})
            for k in ('full','half','unseen','iid'):
                for x in b[k]:b[k][x]+=d[k][x]
            for k in ('learned_true_pairs','slot_count','cross_family_slots','layout_bytes','prototype_numeric_bytes','query_coobserved_pair_slots'):
                b[k]=b.get(k,0)+d[k]
            b['calibrated_worlds']=b.get('calibrated_worlds',0)+int(d['calibrated'])
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path);args=parser.parse_args()
    rows=[run(s,w)for s in SEEDS for w in ('within','cross','mixed')]
    report=dict(seeds=SEEDS,rows=rows,aggregate=aggregate(rows))
    if args.out:args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report['aggregate'],indent=2))
