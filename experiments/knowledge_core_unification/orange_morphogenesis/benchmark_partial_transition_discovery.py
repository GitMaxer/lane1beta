"""M403 FIT and CAL NEVER receive target action measurement.
Actual held target used only for zero-shot evaluation; graph oracle after fit.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .ranked_transition_discovery import RANKS,HYPOTHESES
from .partial_transition_discovery import PartialTransitionDiscovery
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))));missing=7;obs_actions=tuple(a for a in ACTIONS if mapping[a]!=missing)
    def rows(groups,shuffled=False):
        result=[]
        for u in groups:
            mp=dict(zip(obs_actions,map(int,np.random.default_rng(seed+403000+u).permutation([a for a in ACTIONS if a!=missing]))))if shuffled else mapping
            result.extend(replace(obs(events,u,a),action=mp[a])for a in obs_actions)
        return result
    f,c=map(rows,(fit,cal));gold_edges=tuple((mapping[a],s,t)for a,s,t in HAPT_EDGES);gold_gram=tuple(map(int,(transition_prior(gold_edges,strength=1.)[::6,::6]*2).ravel()));gold=next(i for i,(g,e)in enumerate(HYPOTHESES)if g==gold_gram);out={}
    for mode,F,C in [('observed',f,c),('shuffled',rows(fit,True),rows(cal,True))]:
        m=PartialTransitionDiscovery(F,C,missing,seed=seed+403100);r=m.read(expected_lease=m.pin());z=dict(fit_rank=int(RANKS[m._index]),cal_rank=int(RANKS[m._cal_index]),fit_exact=m._index==gold,qualified=r is not None,qualified_exact=r is not None and m._index==gold,fit_gap=m._fit_gap,cal_gap=m._cal_gap,cal_p=m._test[1])
        if r is not None:
            assert m.verify(r,expected_lease=m.pin());z['rank']=r.rank
            if mode=='observed':
                partner=next(b if a==missing else a for a,b in r.inverse_pairs if missing in (a,b));idx={v:k for k,v in mapping.items()};errors={k:dict(sq=0.,correct=0,channels=0)for k in ('reverse','zero','composed')}
                for u in held:
                    # No target sample opened until after qualified graph.
                    actual=np.array(obs(events,u,idx[missing]).values);reverse=-np.array(obs(events,u,idx[partner]).values)
                    pr={'reverse':reverse,'zero':np.zeros(6)}
                    if r.query:pr['composed']=sum((np.array(obs(events,u,idx[a]).values)for a in r.query),np.zeros(6))
                    for k,v in pr.items():
                        e=errors[k];e['sq']+=float(np.sum((v-actual)**2));e['channels']+=6;e['correct']+=int(np.sum(np.where(abs(v)>=.05,np.sign(v),0)==np.where(abs(actual)>=.05,np.sign(actual),0)))
                z['held_numeric']=errors
            m.withdraw(C[0].source,expected_lease=m.pin(),expected_source=C[0].pin());assert not m.verify(r,expected_lease=m.pin());z['revoked']=1
        out[mode]=z
    return dict(seed=seed,metrics=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(403201,403225):
        r=run(seed,events,users);panels.append(r);print(seed,r,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='five observed opaque actions; missing sixth entirely excluded from FIT/CAL, rank2 vs rank3, source-held actual target evaluation; restricted graph class, no language/native proof',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
