"""M400 new HAPT panels, six opaque IDs. Independent CAL fixed FIT rank test.
Synthetic rank-2 and rank-3 separately reported; no general graph discovery.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
from hashlib import sha256
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .anonymous_transition_discovery import profiles,HYPOTHESES,_winner
from .ranked_transition_discovery import RankedTransitionDiscovery,PROJECTORS,RANKS,energy_scores,likelihood_scores
def assess(f,c,h,seed,gold):
    m=RankedTransitionDiscovery(f,c,seed=seed+400000);r=m.read(expected_lease=m.pin());X,*_=profiles(f);Y,*_=profiles(c);Z,*_=profiles(h);i=m._index;j,_=_winner(likelihood_scores(Y[None],m._params)[0]);k,_=_winner(likelihood_scores(Z[None],m._params)[0]);base,_=_winner(energy_scores(X))
    o=dict(fit_rank=int(RANKS[i]),cal_rank=int(RANKS[j]),held_rank=int(RANKS[k]),fit_oracle=i==gold,energy_rank=int(RANKS[base]),energy_oracle=base==gold,qualified=r is not None,qualified_oracle=r is not None and i==gold,held_agrees=k==i,held_oracle=k==gold,fit_gap=m._fit_gap,cal_gap=m._cal_gap,cal_p=m._test[1],cal_gain=m._test[0])
    if r is not None:
        assert m.verify(r,expected_lease=m.pin());m.withdraw(c[0].source,expected_lease=m.pin(),expected_source=c[0].pin());assert not m.verify(r,expected_lease=m.pin());o['revocation_refused']=1
    return o
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))))
    def rows(groups,shuffled=False):
        result=[]
        for u in groups:
            mp=dict(zip(ACTIONS,map(int,np.random.default_rng(seed+400000+u).permutation(ACTIONS))))if shuffled else mapping
            result.extend(replace(obs(events,u,a),action=mp[a])for a in ACTIONS)
        return result
    gold_edges=tuple((mapping[a],s,t)for a,s,t in HAPT_EDGES);gold_gram=tuple(map(int,(transition_prior(gold_edges,strength=1.)[::6,::6]*2).ravel()));gold=next(i for i,(g,e)in enumerate(HYPOTHESES)if g==gold_gram)
    return dict(seed=seed,observed=assess(rows(fit),rows(cal),rows(held),seed,gold),shuffled=assess(rows(fit,True),rows(cal,True),rows(held,True),seed,gold))
def synthetic(seed,gold):
    rng=np.random.default_rng(seed);P=PROJECTORS[gold]
    def rows(prefix,n):
        out=[]
        for i in range(n):
            x=P@rng.normal(size=(6,6))+.08*rng.normal(size=(6,6))
            for a,v in zip(ACTIONS,x):
                s=f'{prefix}:{seed}:{i}:{a}';out.append(MeasuredDelta(s,f'{prefix}:{seed}:{i}',a,sha256(s.encode()).hexdigest(),tuple(map(float,v))))
        return out
    return dict(seed=seed,gold_rank=int(RANKS[gold]),result=assess(rows('f',13),rows('c',9),rows('h',7),seed,gold))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(400201,400225):
        r=run(seed,events,users);panels.append(r);print(seed,r,flush=True)
    controls=[synthetic(seed,int(np.random.default_rng(seed).integers(lo,hi)))for lo,hi,start in [(0,60,400301),(60,75,400401)]for seed in range(start,start+12)]
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT six opaque actions, competing rank2 triangle vs rank3 inverse-only plus separate synthetic rank controls; no arbitrary graph discovery',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels,synthetic=controls),indent=2,sort_keys=True)+'\n')
