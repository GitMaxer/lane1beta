"""Fresh global structured drift: fit-only domain rejection, full refit control."""
import json,numpy as np
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,request
from ..purple_hkb_deep_law_jan01.models import select
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write
from ..purple_hkb_fast_tape_jan01.law import train,admit,rebind,predict,HistoryIndex
from .bench import batch,law_facts,exact_tape
from .patch import infer_block
def run(seed=274307):
    w=World(seed);w.initial();w.extend();PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration)
    _,_,chosen,_t,_c=train(g.tape,seed);old=chosen[8];rule=chosen[17]
    initial,_=g.tape.arrays(8)
    def alpha(cell):
        z=np.array([1.,0.])
        for i,j in enumerate(cell):
            m=w.oracle_matrices[i][j]
            if i in (0,3):
                angle=.93 if i==0 else -1.31
                R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                m=R@m
            z=z@m
        return .5+.4*z[0]
    def operations(samples,held=False):
        out=[]
        for s in samples:
            p=np.array(s.states[2][8]);a=alpha(s.cell);q=dict(s.states[3]);q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
            prefix="held-truth"if held else("fit"if s.partition=="fit"else"cal")
            for grp in ("red","blue"):
                out.append(Write(paired(s.tag+"-event-2",prefix+"-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],q,
                                        place=("lab",s.context,s.time),revision=1),0))
        return out
    metrics=batch(g,operations(w.fit+w.cal));state=exact_tape(g.tape,True)
    data,groups=g.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    try:infer_block(*initial["fit"],fx,fy);raise AssertionError("global drift falsely localized")
    except ValueError as ex:assert "no localized" in str(ex)
    assert not old.current() and not rule.current()
    rule2=rebind(rule);assert rule2.spec is rule.spec
    methods={};laws={}
    for label,warm in (("cold",None),("warm",old.spec)):
        spec,metric=select("tt",fx,fy,cx,cy,seed,warm=warm);methods[label]=metric
        if metric["admitted"]:
            support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
            laws[label]=admit(g.tape,8,spec,metric["cal_mae"],metric["cal_max"],len(fx),len(cx),groups,support)
    assert laws
    selected=min(laws,key=lambda k:methods[k]["work"])
    for op in operations(w.held,True):w.truth.write(op.packet,expected_prior=0)
    m=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    x,p,q,truth_alpha,_=law_facts(w,m);old_err=np.abs(old.spec.predict(x)-truth_alpha)
    h=HistoryIndex.issue(w.prefix);errs=[]
    for i,s in enumerate(w.held):
        r=predict(m,request(s),8,laws[selected],h);assert r.status=="hypothesis"and not r.execution_permitted
        errs.append(float(np.max(np.abs(np.array(r.weights)-q[i]))))
    return dict(seed=seed,changed_source=sum(x["writes"]for x in metrics),state=state,
                detected="no localized fit drift domain",methods=methods,selected=selected,
                old_alpha_mae=float(old_err.mean()),held_near_exact=sum(e<1e-6 for e in errs),held_max=max(errs),
                rule_same_spec_rebound=True,rule_semantic_same=True)
if __name__=="__main__":print(json.dumps(run(),indent=2))
