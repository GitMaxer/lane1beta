"""Descriptive frozen GY27 headroom panel arithmetic; NOT calibrated risk.
No model/replay; original benchmark independently checked own outcomes.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
from computation_risk_certificate import Case,Plan,Trial,assess,_radius


def serial(x):
    if isinstance(x,F): return str(x)
    raise TypeError(type(x))


def audit(path):
    raw=Path(path).read_bytes()
    decoded=gzip.decompress(raw)
    x=json.loads(decoded)
    if sha256(raw).hexdigest() != '326ed849bb5518b2da955889d527970a31d193da8cf652e0f588fe92d56ca3d0':
        raise ValueError('not frozen GY27')
    held=x['held']
    owner=f"U16-author-world-1000/{x['held_seed']}"
    policies=tuple(f'{a}/fee{fee}' for a in ('reuse_flat','legacy_auto','cold_nested') for fee in (0,1,13))
    cases=[];trials=[]
    for row in held:
        for cap in x['caps']:
            key=f"{row['group']}:{row['scope']}:{row['index']}:cap{cap}"
            c=Case(owner,key,cap);cases.append(c)
            sets=row['trials'][str(cap)]
            routes={p:sets[p.split('/')[0]][p.split('fee')[1]] for p in policies}
            # Best static arm at each cap fixed using DEV only.
            routes['frozen-dev-static']=sets[x['dev_summary'][str(cap)]['champion']]['0']
            for p, r in routes.items():
                ok,work,status,certificate_reason=r
                assert type(ok) is bool and type(work) is int
                # Row witness replay not repeated. The original reports certify
                # this status; this diagnostic uses exact frozen metadata only.
                status='qualified' if ok else 'refused'
                receipt=sha256(json.dumps([owner,key,p,r],separators=(',',':')).encode()).hexdigest()
                trials.append(Trial(p,owner,key,status,(work,),receipt))
    plan=Plan('retrospective: frozen headroom metadata, not calibration','actual original U16 complete conditional closure',
              'frozen-dev-static',policies,tuple(cases),F(1,20),F(1,20),F(1,10),F(3,10),F(3,10),F(0))
    c=assess(plan,tuple(trials))
    # These are descriptive math examples, not admissible alternate grouping.
    false_iid_radius=_radius(len(cases),c.simultaneous_tests,plan.delta)
    min_ideal_n=1
    while _radius(min_ideal_n,c.simultaneous_tests,plan.delta)>plan.max_unsafe:
        min_ideal_n+=1
    return {'source_sha256':sha256(raw).hexdigest(),'decoded_sha256':sha256(decoded).hexdigest(),
            'author_dev_seed':x['dev_seed'],'author_held_seed':x['held_seed'],
            'held_queries':len(held),'caps':x['caps'],'paired_trials':len(trials),
            'false_iid_case_radius_not_valid':false_iid_radius,
            'ideal_zero_error_full_coverage_min_n_for_unsafe_bound_only':min_ideal_n,
            'certificate':asdict(c),'note':'One held author world; audit variants and cap repeats not independent. No row replay or prospectively frozen calibration.'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    result=audit(a.input)
    Path(a.output).write_text(json.dumps(result,default=serial,indent=2,sort_keys=True)+'\n')
