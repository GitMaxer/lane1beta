"""M402 channel-specific two-hop effect forecast; separate CAL-A/B."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs,loss
from .conditional_observer_geometry import ACTIONS
from .ranked_transition_discovery import RankedTransitionDiscovery
from .channel_composition_guard import ChannelCompositionGuard,probabilities
from .transition_graph_prior import HAPT_EDGES

def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))))
    def rows(groups):return [replace(obs(events,u,a),action=mapping[a])for u in groups for a in ACTIONS]
    f,c,h=map(rows,(fit,cal,held));m=RankedTransitionDiscovery(f,c,seed=seed+401000);r=m.read(expected_lease=m.pin())
    if r is None or r.rank!=2:return dict(seed=seed,qualified=False)
    target=7;l=ChannelCompositionGuard(m,r,f,c,target,expected_graph=m.pin(),seed=seed+402000);query=l.plan.query;needed=l.needs_query(expected_lease=l.pin())
    gold={mapping[a]:(s,t)for a,s,t in HAPT_EDGES};sq,tq=gold[query[0]];su,tu=gold[query[1]];plan_correct=(tq==su and (sq,tu)==gold[target])or(tu==sq and (su,tq)==gold[target])
    out={name:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for name in ('prior','ungated-cal-a','guarded-cal-b','direct-sum')};last=None
    for u in held:
        by={p.action:p for p in h if p.group==f'participant:{u}'};raw=[by[a]for a in needed];r0=l.predict(f'participant:{u}',raw,expected_lease=l.pin());assert l.verify(r0,raw,expected_lease=l.pin());last=(r0,raw)
        # Competitor diagnostics use the same two source packets and FIT
        # estimates; only the guarded path may return an authorized inferred
        # receipt. Do not select any policy using HELD.
        X=np.asarray([[by[a].values for a in query]]);pred=np.stack([probabilities(X,p)[0]for p in l._fit_models]);ungated=pred[np.asarray(l._chosen),np.arange(6)][None]
        for name,(p,n)in {'prior':(pred[0][None],0),'ungated-cal-a':(ungated,2 if any(l._chosen)else 0),'guarded-cal-b':(r0.probabilities,len(raw)),'direct-sum':(pred[-1][None],2)}.items():
            z=loss(p,[by[target]]);o=out[name];o['nll']+=z[0];o['brier']+=z[1];o['correct']+=z[2];o['nonzero_correct']+=z[3];o['nonzero_total']+=z[4];o['targets']+=6;o['requests']+=n
    for v in out.values():v['nll']/=len(held);v['brier']/=len(held)
    m.withdraw(c[0].source,expected_lease=m.pin(),expected_source=c[0].pin());assert not l.verify(last[0],last[1],expected_lease=l.pin())
    return dict(seed=seed,qualified=True,plan_correct=plan_correct,chosen=l._chosen,selected=l._selected,cal_b_wins=l._wins,cal_b_gains=l._gains,metrics=out,revoked=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in list(range(401201,401225))+list(range(402201,402225)):
        r=run(seed,events,users);panels.append(r);print(seed,r,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT source-held two-hop task, low-parameter FIT composition, group-disjoint CAL-A selection/CAL-B gain engineering gate; no risk certification or native semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
