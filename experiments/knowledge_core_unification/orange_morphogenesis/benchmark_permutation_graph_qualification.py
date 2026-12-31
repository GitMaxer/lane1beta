"""M399 24 diagnostic M398 splits plus 24 new HAPT panel seeds."""
import argparse,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .benchmark_conditional_observer_geometry import obs
from .conditional_observer_geometry import ACTIONS
from .transition_graph_prior import HAPT_EDGES,transition_prior
from .anonymous_transition_discovery import profiles,score_all,HYPOTHESES,_winner
from .permutation_graph_qualification import PermutationGraphQualification
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];mapping=dict(zip(ACTIONS,map(int,rng.permutation(ACTIONS))))
    def rows(groups,shuffled=False):
        result=[]
        for u in groups:
            mp=dict(zip(ACTIONS,map(int,np.random.default_rng(seed+398000+u).permutation(ACTIONS))))if shuffled else mapping
            result.extend(replace(obs(events,u,a),action=mp[a])for a in ACTIONS)
        return result
    f,c,h=map(rows,(fit,cal,held));gold_edges=tuple((mapping[a],s,t)for a,s,t in HAPT_EDGES);gold=tuple(map(int,(transition_prior(gold_edges,strength=1.)[::6,::6]*2).ravel()))
    X,*_=profiles(h);held_scores=score_all(X);j,_=_winner(held_scores)
    out={}
    for mode,F,C in [('observed',f,c),('shuffled',rows(fit,True),rows(cal,True))]:
        m=PermutationGraphQualification(F,C,seed=seed+399000,alpha=.05,repetitions=255)
        base=m._base.read(expected_lease=m._base.pin());r=m.read(expected_qualification=m.pin());z=dict(original_qualified=base is not None,qualified=r is not None,fit_p=m.fit_test[1],cal_p=m.cal_test[1],fit_statistic=m.fit_test[0],cal_statistic=m.cal_test[0])
        if mode=='observed':
            z['correct']=r is not None and r.graph.gram==gold;z['held_agrees']=r is not None and HYPOTHESES[j][0]==r.graph.gram
        if r is not None:
            assert m.verify(r,expected_qualification=m.pin());m.withdraw(C[0].source,expected_qualification=m.pin(),expected_source=C[0].pin());assert not m.verify(r,expected_qualification=m.pin());z['revoked']=1
        out[mode]=z
    return dict(seed=seed,metrics=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in list(range(398201,398225))+list(range(399201,399225)):
        r=run(seed,events,users);panels.append(r);print(seed,r['metrics'],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='source-group permutation maxima across all 60 graph assignments, 255 draws each FIT/CAL, global null test only; old and new repeated participant-disjoint panels',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
