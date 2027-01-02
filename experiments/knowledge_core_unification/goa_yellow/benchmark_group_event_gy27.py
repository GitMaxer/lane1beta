"""Reproduce group-event arithmetic on exact archived GY27 metadata only."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from fractions import Fraction as F
import gzip,json
from pathlib import Path
from computation_risk_certificate import Case,Plan,Trial
from group_event_risk_certificate import assess_group_events,min_zero_failure_groups
from benchmark_computation_risk_gy27 import serial


def run(path, prior):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!='326ed849bb5518b2da955889d527970a31d193da8cf652e0f588fe92d56ca3d0':
        raise ValueError('not frozen GY27')
    x=json.loads(gzip.decompress(raw))
    held=x['held']
    owner=f"U16-author-world-1000/{x['held_seed']}"
    policies=tuple(f'{a}/fee{fee}' for a in ('reuse_flat','legacy_auto','cold_nested') for fee in (0,1,13))
    cases=[];trials=[]
    for row in held:
        for cap in x['caps']:
            key=f"{row['group']}:{row['scope']}:{row['index']}:cap{cap}"
            cases.append(Case(owner,key,cap))
            sets=row['trials'][str(cap)]
            routes={p:sets[p.split('/')[0]][p.split('fee')[1]] for p in policies}
            routes['frozen-dev-static']=sets[x['dev_summary'][str(cap)]['champion']]['0']
            for p,r in routes.items():
                ok,work,_,_=r
                receipt=sha256(json.dumps([owner,key,p,r],separators=(',',':')).encode()).hexdigest()
                trials.append(Trial(p,owner,key,'qualified' if ok else 'refused',(work,),receipt))
    plan=Plan('retrospective: frozen headroom metadata, not calibration','actual original U16 complete conditional closure',
              'frozen-dev-static',policies,tuple(cases),F(1,20),F(1,20),F(1,10),F(3,10),F(3,10),F(0))
    c=assess_group_events(plan,tuple(trials))
    old=json.loads(Path(prior).read_text())['certificate']
    assert c.panel_digest==old['panel_digest']
    assert c.plan_digest!=old['plan_digest']
    assert c.family_tests==old['simultaneous_tests']
    return {'source_sha256':sha256(raw).hexdigest(),'held_queries':len(held),
        'case_count':len(cases),'trial_count':len(trials),'same_panel_digest':True,
        'different_estimand_plan_digest':True,'zero_failure_required_eligible_groups':{
            'unsafe_alpha_0.05':min_zero_failure_groups(plan.max_unsafe,c.per_test_level),
            'miss_beta_0.10':min_zero_failure_groups(plan.max_miss,c.per_test_level)},
        'certificate':asdict(c),'note':'Retrospective metadata only; one held world, no iid design qualification, no row replay. Separate illustrative family delta—not joint guarantee with mean-loss method.'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--prior',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    Path(a.output).write_text(json.dumps(run(a.input,a.prior),default=serial,sort_keys=True,indent=2)+'\n')
