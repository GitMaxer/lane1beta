"""Directed objective stress: equal energy routes, unequal risk cost.
Synthetic cost injection and fabricated support for a controlled mechanism test,
NOT learned confidence or physical execution. Real RFC05 catalog/ledger,
RFC12 lookup/rebind/integration and RFC13 certificate paths are exercised.
"""
import argparse
import json
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch
from affordance_audit import make_world,dataset
from planning_audit import learn
from predictive_affordance import AffordanceBank
from mission_foraging import PersistentContextLearner,OutcomeMemory,RiskSnapshot
from experience_acquisition import TicketRiskPlanner
from recurrent_planning import EvidenceLedger,GeometricPlanner
from geometric_credit import GeometryCreditPlanner,FiberSnapshot,route_code,_unit,_dot
from structural_compression import RiskCertifiedPlanner

SEEDS=(1223,1231,1237)


def run_seed(seed,cases=8):
    m,u,f,b=learn(seed)
    parts=[dataset(seed,310+100*i,n,"rfc13-bound-control:"+str(i),m,u,f,b)[0]
           for i,n in enumerate((16,8,8))]
    frozen=AffordanceBank.fit(b,*parts,min_bin=8,min_worlds=2)
    c,_,cue,_=make_world(seed,147000,"rfc13-bound-control",m,u,f,b)
    l=EvidenceLedger(c);L=PersistentContextLearner(b,frozen);M=OutcomeMemory();t=L.begin(c,l,cue);s=M.begin(t,l)
    g=GeometricPlanner(c);records=[]
    for a in c.ids:
        for z in c.ids:
            r=g.search(l,a,z,alternatives=2)
            if len(r.hypotheses)<2:continue
            p,q=r.hypotheses[:2]
            if (not 2<=len(p.edges)<=6 or p.energy!=q.energy or
                    p.integration.prefix!=len(p.edges) or q.integration.prefix!=len(q.edges)):continue
            rc=route_code(t,a,z);goal=_unit(c.anchor(z));key=("route",rc[0],0,0)+p.relations
            v=rc[1:]+tuple(q for e in p.edges for q in (
                _dot(_unit(c.anchor(e.source)),_unit(c.anchor(e.destination))),
                _dot(_unit(c.anchor(e.source)),goal),_dot(_unit(c.anchor(e.destination)),goal)))
            fiber=FiberSnapshot(MappingProxyType({key:(v,)*4}),MappingProxyType({rc[0]:(key,)}),1)
            old=GeometryCreditPlanner(c,t,s,fiber,route=True,max_events=0)
            new=RiskCertifiedPlanner(c,t,s,fiber,route=True,max_events=0)
            baseline=TicketRiskPlanner(c,t)
            # Equal-energy alternatives, penalty only on the first operator
            # of the recalled word; alternative first relation differs.
            e=p.edges[0];risks=MappingProxyType({k:(.6 if k==(e.source,e.relation) else 0.) for k in c.proposals})
            for planner in (old,new,baseline):planner.risks=risks
            with patch.object(RiskSnapshot,"failure",return_value=(.1,True)):
                a0=old.search(l,a,z,alternatives=1);a1=new.search(l,a,z,alternatives=1);ref=baseline.search(l,a,z,alternatives=1)
            if old.route_hits!=1:continue # no bypass eligible, not a stress case
            assert new.route_hits==0 and new.bound_rejections==1 and new.certified_bounds==0
            x,y,k=(x.hypotheses[0] for x in (a0,a1,ref))
            assert abs(y.cost-k.cost)<1e-9 and x.cost>y.cost+1e-6 and l.version==0
            records.append(dict(source=a,goal=z,energy=x.energy,old_word=x.relations,new_word=y.relations,
                                old_cost=x.cost,new_cost=y.cost,baseline_cost=k.cost,old_scans=a0.potential_scans,
                                new_scans=a1.potential_scans,bound_scans=new.risk_bound.construct+new.risk_bound.relax))
            if len(records)==cases:return dict(seed=seed,cases=records)
    raise RuntimeError("controlled equal-energy cases unavailable")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    trials=[run_seed(s) for s in SEEDS];records=[r for t in trials for r in t["cases"]]
    report=dict(schema="rfc13-risk-certificate-control-v1",trials=trials,cases=len(records),
                suboptimal_energy_shortcuts=len(records),risk_certified_rejections=len(records),
                all_fallbacks_match_objective=True,excess_cost_sum=sum(r["old_cost"]-r["new_cost"] for r in records))
    Path(a.out).write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!="trials"})
