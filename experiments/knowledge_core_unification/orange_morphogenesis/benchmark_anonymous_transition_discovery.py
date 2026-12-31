"""M398 new panel seeds: physical structure acquisition without endpoint labels.
Opaque global action relabel and per-participant independently shuffled
negative. Externally annotated HAPT topology used ONLY as benchmark oracle.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .anonymous_transition_discovery import AnonymousGraphDiscovery,profiles,score_all,HYPOTHESES,_winner
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))))
    def rows(groups,shuffled=False):
        result=[]
        for u in groups:
            mp=dict(zip(ACTIONS,map(int,np.random.default_rng(seed+398000+u).permutation(ACTIONS))))if shuffled else mapping
            result.extend(replace(obs(events,u,a),action=mp[a])for a in ACTIONS)
        return result
    f,c,h=map(rows,(fit,cal,held));bad_f,bad_c=rows(fit,True),rows(cal,True)
    # Oracle after anonymous renaming; not passed into model construction.
    gold_edges=tuple((mapping[a],s,t)for a,s,t in HAPT_EDGES);gold=tuple(map(int,(transition_prior(gold_edges,strength=1.)[::6,::6]*2).ravel()))
    assert gold in [g for g,_ in HYPOTHESES]
    X,*_=profiles(h);out={}
    for mode in ('raw','centered','mean'):
        m=AnonymousGraphDiscovery(f,c,mode=mode);r=m.read(expected_lease=m.pin())
        g=HYPOTHESES[m._index][0];held_score=score_all(X,mode=mode);j,gap=_winner(held_score);k=m._index
        fit_inverse=sum(g[a*6+b]==-2 for a in range(6)for b in range(a+1,6)if gold[a*6+b]==-2)
        out[mode]=dict(fit_oracle_exact=g==gold,fit_inverse_pairs=fit_inverse,qualified=r is not None,qualified_oracle_exact=r is not None and r.gram==gold,fit_gap=m._fit_gap,cal_gap=m._cal_gap,held_agrees=j==k,held_oracle_exact=HYPOTHESES[j][0]==gold,held_margin=float(held_score[k]-max(held_score[l]for l in range(60)if l!=k)))
        if r is not None:
            assert m.verify(r,expected_lease=m.pin());m.withdraw(c[0].source,expected_lease=m.pin(),expected_source=c[0].pin());assert not m.verify(r,expected_lease=m.pin());out[mode]['revocation_refused']=1
    neg=AnonymousGraphDiscovery(bad_f,bad_c,mode='raw');z=neg.read(expected_lease=neg.pin())
    out['shuffled']=dict(qualified=z is not None,fit_gap=neg._fit_gap,cal_gap=neg._cal_gap)
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),modes=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(398201,398225):
        r=run(seed,events,users);panels.append(r);print(seed,r['modes'],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='anonymous complete three-state directed hypothesis class, raw HAPT measurements only for FIT/CAL discovery; known endpoints oracle only, held source validation and within-participant shuffled control; no natural language or native proof',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,hypotheses=60,panels=panels),indent=2,sort_keys=True)+'\n')
