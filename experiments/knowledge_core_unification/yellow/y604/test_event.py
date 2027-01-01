import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y604.model import distribution,scores,EVENTS,EventHistory,run_owner
from experiments.knowledge_core_unification.yellow.y597.model import History

def test_exact_hierarchical_distribution_and_event_mask():
    p=np.ones(6)/6;q=np.full((6,4),.5);v=distribution(p,q)
    assert np.isclose(v.sum(),1) and np.isclose(v[EVENTS.index(())],.25) and np.isclose(v[EVENTS.index((0,))],.125) and np.isclose(v[EVENTS.index((0,1))],1/24)
    s=scores(v,[True,False,False,False]);assert s[3]==1 and s[4]==1

def test_prior_event_only_and_active_label_contract():
    p=dict(phase='awake',atp=[.9]*4,ado=[.1]*4,previous_load=[0,1,2,3],previous_ca_by_zone=[0,.1,.2,.3]);rows=[(p,[0,1],[True,False,False,False]),(p,[2,3],[False,False,True,False]),(p,[0,1],[False,True,False,False])]
    w=np.zeros(55);cnt=np.ones((7,6));r,*_=run_owner(rows,w,cnt,.3);r2,*_=run_owner(rows[:2]+[(p,[0,1],[True,False,False,False])],w,cnt,.3);assert r['logistic'][:2]==r2['logistic'][:2]
    with pytest.raises(ValueError):run_owner([(p,[0,1],[False,False,True,False])],w,cnt,.3)

def test_locked_actual_event_summary():
    import json
    from pathlib import Path
    from experiments.knowledge_core_unification.yellow.y485.online import digest
    p=Path(__file__).parent;a=json.loads((p/'cal_lock.json').read_text());d=json.loads((p/'summary.json').read_text());assert digest({k:v for k,v in a.items() if k!='seal'})==a['seal'] and d['cal']==a
    assert a['chosen']['eta']==.6 and d['strict_diagnostic_potential'] and not d['fresh_prospective'] and d['additional_ticks']==0 and not d['physical_authority']
    m=d['pooled'];assert d['pooled_gain']>.17 and m['logistic']['rows']==6144 and m['logistic']['nonempty_actual']==2150 and m['logistic']['top_zone_hit']==1431 and m['gibbs_past_beta']['top_zone_hit']==1045
