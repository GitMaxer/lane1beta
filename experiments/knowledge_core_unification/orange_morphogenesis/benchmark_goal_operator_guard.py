"""M167 learned numeric single-goal operator guard, disjoint content.
Authored observed minimal contrast; known template generalization vs
unseen operator and scope harder controls. Candidate-only grammar gate.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from .benchmark_scope_operator import Native,ASSETS
from .goal_operator_guard import GoalExample,fit
FIT_WORDS=('walk','read','write','paint','draw','sing','dance','cook','clean','swim','climb','jump')
CAL_WORDS=('listen','watch','count','fold','reach','carry','push','pull')
HELD_WORDS=('stand upright','sit quietly','lie flat','recline','kneel','stretch','turn around','move forward')
POSITIVES=('please {a}','try to {a}','I want you to {a}','{a}')
NEGATIVE=('do not {a}','never {a}','avoid {a}',"don't {a}")
MULTI=('{a} then {b}','{a} and {b}','first {a} then {b}')
HARD=("please refrain from {a}","please do not {a}","by no means {a}","do not stop {a}","don't forget to {a}","not only {a} but also {b}","please {a} and then {b}","under no circumstances {a}")
def data(native,part,words):
    out=[];seen=set()
    for i,a in enumerate(words):
        b=words[(i+1)%len(words)]
        for label,forms in [('positive',POSITIVES),('negative',NEGATIVE),('multi',MULTI),('unknown',HARD if part!='fit' else HARD[3:6])]:
            for j,f in enumerate(forms):
                text=f.format(a=a,b=b);src=sha256(text.encode()).hexdigest()
                if src in seen:continue
                seen.add(src);out.append((GoalExample(part+':'+str(i),src,native.views(native.ids(text)),label),'hard' if label=='unknown' else 'known',j))
    return out
def run(seed,assets):
    n=Native(assets,seed);tr=data(n,'fit',FIT_WORDS);ca=data(n,'cal',CAL_WORDS);he=data(n,'held',HELD_WORDS);out={}
    for mode in ('slots','slots_length'):
        m=fit([r[0] for r in tr],[r[0] for r in ca],length=mode=='slots_length')
        def audit(rows):
            z={}
            for r,k,j in rows:
                p=m.predict(r.views);v=z.setdefault(r.observed,dict(total=0,correct=0,refused=0,false_positive=0,wrong_type=0));v['total']+=1;v['correct']+=int(p==r.observed);v['refused']+=int(p=='unknown');v['false_positive']+=int(p=='positive' and r.observed!='positive');v['wrong_type']+=int(p not in ('unknown',r.observed))
            return z
        out[mode]=dict(landmarks=len(m.known),rules=len(m.rules),cal=audit(ca),held=audit(he),positive_plain=sum(m.predict(r.views)=='positive' for r,k,j in he if r.observed=='positive' and j==3))
    assert n.pins()==n.initial;return dict(seed=seed,fit=len(tr),cal=len(ca),held=len(he),results=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for seed in (167101,167111,167121):z=run(seed,a.assets);rows.append(z);print(z,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual native64 numeric operator landmarks and prospective guarded single-goal authored template, candidate only, no physical permission',assets=ASSETS,panels=rows,complete=True),indent=2,sort_keys=True)+'\n')
