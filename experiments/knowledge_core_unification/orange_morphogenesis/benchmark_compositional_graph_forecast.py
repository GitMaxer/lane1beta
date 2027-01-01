"""M401 two-hop observation route learned without endpoint labels.
Real HAPT source-held; oracle used only after discovery. Strong controls
same query pair and CAL grid: diagonal, known inverse pairs alone,
same-spectrum incorrect graph, and direct sum with FIT residual bias/noise.
"""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.special import ndtr
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs,loss
from .conditional_observer_geometry import ACTIONS
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .anonymous_transition_discovery import profiles,HYPOTHESES
from .ranked_transition_discovery import RankedTransitionDiscovery,_pair_projector
from .calibrated_observer_geometry import CalibratedObserverGeometry
from .adaptive_transition_graph_prior import channel_prior,permuted_channel_prior
from .compositional_graph_forecast import CompositionalGraphForecast
from .knowledge_numeric_primitives import frozen
def inverse_prior(f,receipt):
    X,*_=profiles(f);X=X-X.mean(0);P=_pair_projector(tuple((ACTIONS.index(a),ACTIONS.index(b))for a,b in receipt.inverse_pairs))
    proj=np.einsum('ab,nbc->nac',P,X);total=np.sum(X*X,axis=(0,1));gradient=np.sum(proj*proj,axis=(0,1))
    w=np.clip(2*(np.divide(gradient,total,out=np.zeros(6),where=total>1e-14)-.5),0.,1.);R=np.eye(36)
    for c in range(6):
        ix=np.arange(6)*6+c;R[np.ix_(ix,ix)]=(1-w[c])*np.eye(6)+w[c]*(2*P)
    return frozen(R)
def direct_parameters(f,query,target):
    X,*_=profiles(f);res=X[:,ACTIONS.index(target)]-X[:,ACTIONS.index(query[0])]-X[:,ACTIONS.index(query[1])]
    return res.mean(0),np.maximum(res.std(0,ddof=1),.01)
def direct_prediction(q,bias,scale):
    mu=np.asarray(q[0].values)+np.asarray(q[1].values)+bias;neg=ndtr((-.05-mu)/scale);low=ndtr((.05-mu)/scale)
    return np.stack((neg,low-neg,1-low),axis=-1)[None]
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))))
    def rows(groups):
        return [replace(obs(events,u,a),action=mapping[a])for u in groups for a in ACTIONS]
    f,c,h=map(rows,(fit,cal,held));m=RankedTransitionDiscovery(f,c,seed=seed+401000);r=m.read(expected_lease=m.pin())
    if r is None or r.rank!=2:return dict(seed=seed,qualified=False)
    target=next(iter(ACTIONS)) # fixed opaque target; no selected based on measured HELD
    graph=CompositionalGraphForecast(m,r,f,c,target,expected_graph=m.pin());query=graph.plan.query
    gold={mapping[a]:(s,t)for a,s,t in HAPT_EDGES};sq,tq=gold[query[0]];su,tu=gold[query[1]];ordered_correct=tq==su and (sq,tu)==gold[target];reversed_correct=tu==sq and (su,tq)==gold[target];plan_correct=ordered_correct or reversed_correct
    # Incorrect geometry control by permuting learned row distribution.
    # Canonical anonymous edges are reordered only for the prior, never the
    # already fixed query and target.
    true=channel_prior(r.anonymous_edges,graph._strength);perm_rng=np.random.default_rng(seed+401123)
    for _ in range(100):
        p=perm_rng.permutation(6);ix=np.array([6*i+j for i in p for j in range(6)])
        wrong=true[np.ix_(ix,ix)]
        if not np.array_equal(wrong,true):break
    else:wrong=true
    assert np.allclose(np.linalg.eigvalsh(true),np.linalg.eigvalsh(wrong))
    controls={'diagonal':CalibratedObserverGeometry(f,c,query,(target,)),'inverse':CalibratedObserverGeometry(f,c,query,(target,),structural_prior=inverse_prior(f,r)),'wrong':CalibratedObserverGeometry(f,c,query,(target,),structural_prior=wrong)}
    modes=('prior','graph','diagonal','inverse','wrong','direct-sum');out={name:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for name in modes};bias,scale=direct_parameters(f,query,target);last=None
    for u in held:
        by={p.action:p for p in h if p.group==f'participant:{u}'};s=graph.start(f'participant:{u}',expected_lease=graph.pin());pr=graph.predict(s,expected_lease=graph.pin(),expected_session=s.pin());pred={'prior':(pr.underlying.probabilities,0)}
        for _ in range(2):
            a=graph.choose(s,expected_lease=graph.pin(),expected_session=s.pin())
            if a is not None:s=graph.observe(s,by[a],expected_lease=graph.pin(),expected_session=s.pin(),requested_action=a)
        q=graph.predict(s,expected_lease=graph.pin(),expected_session=s.pin());assert graph.verify(s,q,expected_lease=graph.pin(),expected_session=s.pin());pred['graph']=(q.underlying.probabilities,len(s.base.history));last=(s,q)
        for name,c0 in controls.items():
            z=c0.start(f'participant:{u}',expected_lease=c0.pin())
            for _ in range(2):
                a=c0.choose(z,expected_session=z.pin())
                if a is not None:z=c0.observe(z,by[a],expected_session=z.pin(),requested_action=a)
            forecast=c0.predict(z,expected_session=z.pin());pred[name]=(forecast.probabilities,len(z.base.history))
        pred['direct-sum']=(direct_prediction([by[a]for a in query],bias,scale),2)
        for name,(p,n)in pred.items():
            z=loss(p,[by[target]]);o=out[name];o['nll']+=z[0];o['brier']+=z[1];o['correct']+=z[2];o['nonzero_correct']+=z[3];o['nonzero_total']+=z[4];o['targets']+=6;o['requests']+=n
    for v in out.values():v['nll']/=len(held);v['brier']/=len(held)
    m.withdraw(c[0].source,expected_lease=m.pin(),expected_source=c[0].pin());assert not graph.verify(last[0],last[1],expected_lease=graph.pin(),expected_session=last[0].pin())
    return dict(seed=seed,qualified=True,plan_correct=plan_correct,target=target,query=query,order_matches_external=ordered_correct,order_reversed_relative_external=reversed_correct,wrong_distinct=not np.array_equal(wrong,true),policy=dict(graph=graph._model.weight,**{n:v.weight for n,v in controls.items()}),metrics=out,revoked=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(401201,401225):
        z=run(seed,events,users);panels.append(z);print(seed,z,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT two-hop inferred plan and fixed target, opaque action IDs; source-held composed predictions, strong inverse-only and same-budget direct algebra baselines',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
