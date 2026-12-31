"""Source-only qualified CA3 row conflict detection on acquired posterior.

No tokens/teacher labels in bank qualification. Only actual repeated native
cleanup row and selected-vector digest for an observed trained prompt, source
posterior, source model generation pin. A conflicting novel cue is diagnosed,
not automatically replaced by a correct-bank oracle.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np

@dataclass(frozen=True)
class Witness:
    row:int
    pole_sha:str
    posterior:tuple
    sources:tuple
    model_pin:str
    count:int

def require(ok,msg):
 if not ok:raise ValueError(msg)

def check(p):
 z=tuple(map(float,p));require(len(z)==3 and all(math.isfinite(x)and 0<=x<=1 for x in z)and abs(sum(z)-1)<1e-8,'valid posterior');return z

def tv(a,b):return .5*sum(abs(x-y)for x,y in zip(check(a),check(b),strict=True))

def qualify(training_sources,posterior_by_prompt,actual_receipts,model_pin,*,minimum=3):
    require(type(model_pin)is str and len(model_pin)==64 and type(minimum)is int and minimum>=2,'source model pin / repeated witness minimum')
    candidates={}
    for prompt in training_sources:
        require(prompt in posterior_by_prompt,'observed source posterior required');p=check(posterior_by_prompt[prompt]);rows=[r for r in actual_receipts if r['prompt']==prompt and type(r['selected_index'])is int and r['selected_index']>=0]
        if not rows:continue
        # Last selected native row/pole must recur with exact hash; the actual
        # current post-training bank will separately validate the frozen hash.
        last=rows[-1];key=(last['selected_index'],last['selected_sha']);n=sum((r['selected_index'],r['selected_sha'])==key for r in rows)
        if n<minimum:continue
        candidates.setdefault(key[0],[]).append((prompt,p,key[1],n))
    result={}
    for index,entries in candidates.items():
        if len({r[2]for r in entries})!=1 or any(tv(r[1],entries[0][1])>.05 for r in entries):continue
        result[index]=Witness(index,entries[0][2],entries[0][1],tuple(sorted(r[0]for r in entries)),model_pin,sum(r[3]for r in entries))
    return result

def classify(witnesses,index,pole_sha,posterior,model_pin,*,threshold=.5):
    require(type(threshold)in (float,int)and 0<threshold<1,'fixed conflict threshold');w=witnesses.get(index)
    if w is None or w.pole_sha!=pole_sha or w.model_pin!=model_pin:return 'unqualified',None
    d=tv(posterior,w.posterior)
    return ('source_conflict'if d>=threshold else 'consistent'),d

def detached_audit(path):
    x=json.loads(path.read_text());a=x['arms']['bound'];source=x['source'];# no target labels used below
    source_by_visible={tuple(v['cue'].values()):v['posterior']for v in source['source_rows']};cases={r['key']:r for r in x['cases']};p={r['prompt']:source_by_visible[tuple(r['visible'])]for r in x['cases']};train=tuple(r['prompt']for r in x['cases']if r['split']=='train');w=qualify(train,p,a['transport_records'],source['source_model']);rows=[]
    for c in x['cases']:
        r=[v for v in a['transport_records']if v['prompt']==c['prompt']][-1];s,d=classify(w,r['selected_index'],r['selected_sha'],p[c['prompt']],source['source_model']);rows.append(dict(case=c['key'],split=c['split'],status=s,distance=d,index=r['selected_index'],sha=r['selected_sha']))
    return dict(model_pin=source['source_model'],qualified_rows=len(w),threshold=.5,counts={s:sum(r['status']==s for r in rows)for s in ('consistent','source_conflict','unqualified')},rows=rows,live_write=False,native_ticks_added=0)

if __name__=='__main__':
 import argparse
 from pathlib import Path
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=detached_audit(a.native);a.out.write_text(json.dumps(r,indent=2));print(r['counts'])
