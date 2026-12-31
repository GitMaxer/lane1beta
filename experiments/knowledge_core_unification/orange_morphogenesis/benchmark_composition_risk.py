"""M37 independent UQ on M30 local charts. Matched geometry and held queries;
isotropic, low-rank correlated UQ, and shifted sensor source stress. Point and
heuristic variance-corrected gates, no formal confidence guarantee. Pure
candidate evaluation, no physical ticks or language claim.
"""
from pathlib import Path
import argparse,json,time,statistics
import numpy as np
from .local_chart_revision import LocalChartOwner
from .revision_intervention import Pair
from .intervention_geometry import Observation
from .composition_risk import RiskLedger
from .benchmark_intervention_geometry import PHRASES
from .benchmark_scope_operator import Native,ASSETS
from .local_dendritic_intervention import unit

def run(seed,width,n,noise,shape,prepared_mode=False):
    rng=np.random.default_rng(seed+width);uq_rng=np.random.default_rng(seed+width+37001);query_rng=np.random.default_rng(seed+width+37009)
    basis=np.linalg.qr(rng.normal(size=(width,6)))[0].T;basis[3]=.97*basis[0]+np.sqrt(1-.97**2)*basis[3];basis[4]=.88*basis[1]+np.sqrt(1-.88**2)*basis[4];nuisance=np.linalg.qr(uq_rng.normal(size=(width,2)))[0].T;bias=.12*unit(uq_rng.normal(size=width))
    specs={tuple(n.ids(w)):(i,1 if j<2 else -1,1.+.04*(j%2)) for i,words in enumerate(PHRASES) for j,w in enumerate(words)};counter=0
    def generate(d,key=None,uq=False):
        nonlocal counter
        counter+=1;r=uq_rng if uq else rng;b=r.normal(0,.3,width)
        if uq and shape=='rank2':eps=r.normal(0,noise/np.sqrt(2),2)@nuisance
        else:eps=r.normal(0,noise/np.sqrt(width),width)
        if uq and shape=='shifted':eps=eps+bias
        g=f'{"uq" if uq else "m"}:{counter}';before=tuple(map(float,b));after=tuple(map(float,b+d+eps));return Pair(g,before,after) if key is None else Observation(g,key,before,after)
    def source(i,count,key=None,s=1,m=1.,uq=False):return [generate(s*m*basis[i],key,uq=uq) for _ in range(count)]
    owner=LocalChartOwner(width)
    for i in range(6):
        f=[r for s in (-1,1) for r in source(i,8,s=s)];c=[r for s in (-1,1) for r in source(i,4,s=s)];rng.shuffle(f);rng.shuffle(c);owner=owner.acquire(f,c,expected_digest=owner.digest())
        for k,(j,s,m) in specs.items():
            if i==j:owner=owner.bind(k,source(i,8,k,s,m),source(i,8,k,s,m),expected_digest=owner.digest())
    pin=owner.digest();ledger=RiskLedger.start(owner,expected_owner=pin);keys=list(specs)
    for k,(i,s,m) in specs.items():
        if owner.predict((k,),expected_digest=pin).vector is not None:ledger=ledger.add(owner,k,source(i,16,k,s,m,uq=True),expected_owner=pin,expected_ledger=ledger.digest())
    lp=ledger.digest();queries=[(k,) for k in keys]+[tuple(keys[int(i)] for i in query_rng.integers(len(keys),size=j)) for j in (2,3,8) for _ in range(40)]
    methods=('none','point','iso','pair','raw');scores={};timing={}
    if prepared_mode:
        from .prepared_risk import prepare
        t=time.perf_counter();direct=tuple(ledger.measure(owner,q,expected_owner=pin,expected_ledger=lp) for q in queries);dtime=time.perf_counter()-t
        t=time.perf_counter();plan=prepare(owner,ledger,expected_owner=pin,expected_ledger=lp);pp=plan.digest();ctime=time.perf_counter()-t
        times=[]
        for _ in range(5):
            t=time.perf_counter();fast=plan.measure_many(tuple(queries),expected_owner=pin,expected_ledger=lp,expected_plan=pp);times.append(time.perf_counter()-t);assert fast==direct
        med=statistics.median(times);timing=dict(exact=5*len(queries),direct_s=dtime,compile_s=ctime,batch_s=med,speedup=dtime/med,including_compile=dtime/(ctime+med))
    for m in methods:scores[m]=dict(good=0,wrong=0,refused=0,good_by_size={j:0 for j in (1,2,3,8)},wrong_by_size={j:0 for j in (1,2,3,8)})
    for qi,ks in enumerate(queries):
        p=owner.predict(ks,expected_digest=pin);risk=direct[qi] if prepared_mode else ledger.measure(owner,ks,expected_owner=pin,expected_ledger=lp);truth=sum((specs[k][1]*specs[k][2]*basis[specs[k][0]] for k in ks),np.zeros(width));correct=p.vector is not None and np.linalg.norm(np.asarray(p.vector)-truth)<=.15
        for m in methods:
            accepted=p.vector is not None and (m=='none' or risk is not None and risk[m]<=.15)
            if not accepted:scores[m]['refused']+=1
            elif correct:scores[m]['good']+=1;scores[m]['good_by_size'][len(ks)]+=1
            else:scores[m]['wrong']+=1;scores[m]['wrong_by_size'][len(ks)]+=1
    # Source-local calibration must retire changed key only, with all unrelated
    # stored records exactly preserved. No answer minted from old UQ samples.
    k=keys[0];i,s,m=specs[k];new=owner.bind(k,source(i,8,k,-s,m),source(i,8,k,-s,m),expected_digest=pin,correction=True);re=ledger.refresh(owner,new,expected_old=pin,expected_new=new.digest(),expected_ledger=lp);preserved=sum(a==b for a in ledger.records for b in re.records if a.key==b.key);changed_refused=re.read(new,(k,),expected_owner=new.digest(),expected_ledger=re.digest()).status=='uncertain'
    if new.predict((k,),expected_digest=new.digest()).vector is not None:re=re.add(new,k,source(i,16,k,-s,m,uq=True),expected_owner=new.digest(),expected_ledger=re.digest())
    if prepared_mode:assert plan.measure_many(tuple(queries),expected_owner=new.digest(),expected_ledger=lp,expected_plan=pp)==(None,)*len(queries);timing["stale_refused"]=len(queries)
    return dict(seed=seed,width=width,noise=noise,uq_shape=shape,held=len(queries),calibrated=len(ledger.records),protected_cal_exact=preserved,changed_cal_refused=changed_refused,methods=scores,**timing)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (37101,37109,37121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for noise in (.12,.30):
                for shape in ('iso','rank2','shifted'):
                    r=run(seed,width,n,noise,shape);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='empirical independent composition risk, pair-difference moment estimates, controlled synthetic sensor sources and real BPE keys',assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
