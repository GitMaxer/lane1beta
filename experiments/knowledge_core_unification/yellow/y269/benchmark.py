"""Actual stock M, independently observed localized piecewise gain law, one equal-cost new anchor."""
import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import pairs,orthogonal,sample
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,learn_theta,Pair
from ..y266.gain import GainPlan
from .acquire import choose_bracket

def run(seed,width,peak):
    rng=np.random.default_rng(seed);r=8
    u=np.linalg.qr(rng.normal(size=(width,r)))[0]
    theta=learn_theta(width,r,pairs(rng,u,orthogonal(rng,r),'basis','r','basis',48))
    A=rng.normal(size=(r,r));A*=.22/np.linalg.norm(A,2)
    B=rng.normal(size=(r,r));B*=.35/np.linalg.norm(B,2)
    C=rng.normal(size=(r,r));C*=.6/np.linalg.norm(C,2)
    def act(x,g):
        t=max(0.,1.-abs(g-peak)/.25)
        return x+(x@u@(A+g*B+t*C))@u.T
    def rows(g,n,role,tag,offset):
        gen=np.random.default_rng(seed+offset)
        return tuple(Pair('ctx',role,tag+'g'+str(i),tag+'s'+str(i),0,x,act(x,g)) for i in range(n) for x in (sample(gen,u),))
    def add(m,g,role,tag):
        for p in rows(g,64,role,'fit:'+tag,20001+int(g*1000)):assert m.acquire(p)
        assert m.certify('ctx',role,rows(g,48,role,'val:'+tag,30001+int(g*1000))).passed
    initial_knots=((0.,'gain0'),(.5,'gain1'),(1.,'gain2'))
    def initialize():
        m=Memory(theta)
        for g,k in initial_knots:add(m,g,k,k)
        # Separate real protected context; retaining original certificate is checked.
        pp=orthogonal(np.random.default_rng(seed+880),r)
        for row in pairs(np.random.default_rng(seed+881),u,pp,'other','B','protected-fit',32):assert m.acquire(row)
        assert m.certify('other','B',pairs(np.random.default_rng(seed+882),u,pp,'other','B','protected-val',24)).passed
        return m
    def cal(knots,tag,off):
        all=[]
        for i,((a,_),(b,_)) in enumerate(zip(knots,knots[1:])):
            for j,t in enumerate((.25,.75)):
                g=a+(b-a)*t
                all.extend((g,p) for p in rows(g,16,'gain-cal',tag+str(i)+':'+str(j),off+100*i+j))
        return tuple(all)
    init=initialize();first=GainPlan.compile(init,'ctx',initial_knots,cal(initial_knots,'initial-cal',40001));assert first is not None
    selected=choose_bracket(first);random=float(np.random.default_rng(seed+909).choice([.25,.75]))
    controls=(('adaptive',selected),('random',random),('fixed_low',.25),('fixed_high',.75))
    held_rng=np.random.default_rng(seed+73001);held=[(sample(held_rng,u),tuple(map(float,held_rng.uniform(.01,.99,8)))) for _ in range(64)]
    arms=[]
    for label,g in controls:
        m=initialize();old=tuple(m._cert['ctx',k] for _,k in initial_knots);protected=m._cert['other','B'];theta_pin=m.theta.pin
        role='gain25' if g==.25 else 'gain75';add(m,g,role,'added')
        knots=tuple(sorted(initial_knots+((g,role),)))
        plan=GainPlan.compile(m,'ctx',knots,cal(knots,'new-cal',50001));assert plan is not None
        assert all(m._cert['ctx',k] is c for (_,k),c in zip(initial_knots,old,strict=True)) and m._cert['other','B'] is protected and m.theta.pin==theta_pin
        result=[]
        for x,path in held:
            y=x.copy();pred=x.copy();raw=x.copy();failed=rawfail=False
            for t in path:
                y=act(y,t)
                if not failed:
                    _,z=plan.read(pred,t)
                    if z is None:failed=True
                    else:pred=z
                if not rawfail:
                    _,z=plan._predict(raw,t)
                    if z is None:rawfail=True
                    else:raw=z
            result.append(dict(qualified_error=None if failed else float(np.linalg.norm(pred-y)),ungated_error=None if rawfail else float(np.linalg.norm(raw-y))))
        arms.append(dict(arm=label,gain=g,qualified=plan.qualified,metrics=plan.metrics,source_fit=64,source_val=48,source_cal=96,
                         protected_unchanged=True,theta_unchanged=True,held=result))
    return dict(seed=seed,width=width,peak=peak,initial_qualified=first.qualified,initial_metrics=first.metrics,arms=arms)

def main(path):
    out=[]
    for seed in (21601,21603,21607):
        for width in (256,512):
            for peak in (.25,.75):
                r=run(seed,width,peak);out.append(r);print(seed,width,peak,r['arms'][0]['gain'],flush=True)
    Path(path).write_text(json.dumps(dict(scope='actual stock residual M with synthetic localized controlled-gain law; fixed budget one independent anchor, no policy',rows=out),indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    import sys
    main(sys.argv[1])
