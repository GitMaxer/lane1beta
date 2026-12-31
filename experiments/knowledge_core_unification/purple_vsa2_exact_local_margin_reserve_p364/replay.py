"""Historical fixed-rival counterfactual only; no new native physiology."""
import json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from .reserve import PairReserve,pair_margin,bound_pairs,full_sparse_bound,full_dense_bound,FullReserveView

def replay(path):
    x=json.load(open(path));r=x['result'];assert r['arm']=='pa'
    original=np.zeros((8,50257),dtype=np.float32);baseline=[]
    for c in r['credit']:
        f=np.array(c['feature'],np.float32);t=c['target'];v=c['rival']
        base=float(c['pre_margin'])-float(f.astype(float)@(original[:,t].astype(float)-original[:,v].astype(float)))
        baseline.append((f,t,v,base,c['gain']))
        delta=np.float32(c['tau'])*f;original[:,t]+=delta;original[:,v]-=delta
        assert sha256(original.tobytes()).hexdigest()==c['bank_sha']
    def simulate(protect):
        bank=np.zeros_like(original);rs=[];clips=0;worst=0.;qualified=0
        for f,t,v,base,gain in baseline:
            p=PairReserve(tuple(float(x)for x in f),t,v,base,1.)
            m=pair_margin(bank,p);tau=min(12.*gain,max(0.,4.-m)/(2.*float(f@f)))
            limited=tau
            if protect:limited=bound_pairs(bank,rs,f,t,v,tau)
            clips+=limited<tau-1e-8
            # inward one-float32 rounding reserve if a constraint is tight.
            if limited<tau and limited>0:limited=float(np.nextafter(np.float32(limited),np.float32(0)))
            d=np.float32(limited)*f;bank[:,t]+=d;bank[:,v]-=d
            # Diagnostic with explicit roundoff tolerance; never silently pass
            # a numerical violation or claim changed physiology is protected.
            if rs:
                worst=max(worst,max(max(0.,q.floor-pair_margin(bank,q))for q in rs))
            if pair_margin(bank,p)>=1.+1e-6:rs.append(p);qualified+=1
        return dict(protected=protect,admitted_pairs=qualified,clipped_steps=clips,max_floor_violation=worst,
                    final_all_recorded_pair_margins_ge1=sum(pair_margin(bank,PairReserve(tuple(float(x)for x in f),t,v,base,1.))>=1.-1e-6 for f,t,v,base,g in baseline),
                    final_norm=float(np.linalg.norm(bank)))
    return dict(seed=x['seed'],fixed_native_receipts=len(baseline),reconstructed_original_sha=sha256(original.tobytes()).hexdigest(),arms=[simulate(False),simulate(True)])
def exhaustive():
    rng=np.random.default_rng(364);n=1000;worst=0.;clipped=0
    for _ in range(n):
        scores=rng.normal(size=257);old=int(scores.argmax());t,v=map(int,rng.choice(len(scores),2,replace=False));floor=float(scores[old]-np.partition(scores,-2)[-2])*.5;dot=float(rng.uniform(-2,2));tau=float(rng.uniform(0,2))
        a=full_dense_bound(scores,old,floor,t,v,dot,tau);b=full_sparse_bound(scores,old,floor,t,v,dot,tau);worst=max(worst,abs(a-b));assert a==b;view=FullReserveView.issue(scores,old,floor);assert view.bound(t,v,dot,tau,expected=view.sha)==a;clipped+=a<tau
        s=scores.copy();s[t]+=b*dot;s[v]-=b*dot
        assert min(s[old]-s[j] for j in range(len(s))if j!=old)>=floor-1e-8
    return dict(constructed_full_vocab_cases=n,reference_exact=True,cached_top3_exact=True,clipped_cases=clipped,max_tau_difference=worst)
if __name__=="__main__":
 print(json.dumps(dict(full_constraint=exhaustive(),historical_fixed_rival=[replay(p)for p in sys.argv[1:]],scope="detached fixed native receipt pair replay plus constructed full-vocab line constraints; zero new physical ticks"),sort_keys=True,indent=2))
