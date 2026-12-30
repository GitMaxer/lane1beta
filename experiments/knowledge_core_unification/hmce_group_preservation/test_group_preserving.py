"""Detached preregistered HMCE source-group preservation comparison."""
import itertools,collections,json,time,resource
import numpy as np
from experiments.knowledge_core_unification.hmce import evolution as E
from experiments.knowledge_core_unification.hmce.evolution_probe import _world,_measure,_f1
from group_preserving_audit import group_preserving_audit,original_audit
def controls():
    e=E._Edit("merge",(("a",1),("b",2)),(("a",3),))
    def rows(vals):return [(str(k),float(x),bool(h))for k,x,h in vals]
    before=rows([(i,1,True)for i in range(10)]);after=rows([(i,.1 if i else 2,True)for i in range(10)])
    assert original_audit(e,before,after,False).status=="eligible"
    assert group_preserving_audit(e,before,after,False).status=="source_group_retention"
    before=rows([(0,1,False)]*200+[(i,1,False)for i in range(1,17)])
    after=rows([(0,0,True)]*200+[(i,.99 if i<=6 else 2,False)for i in range(1,17)])
    assert original_audit(e,before,after,False).status=="eligible"
    assert group_preserving_audit(e,before,after,False).status=="source_group_balance"
    before=rows([(i,1,True)for i in range(10)]);after=rows([(i,.5,True)for i in range(10)])
    assert group_preserving_audit(e,before,after,False)==original_audit(e,before,after,False)
    after[0]=("0",.5,False);assert group_preserving_audit(e,before,after,False)==original_audit(e,before,after,False)
    before=rows([(0,0,True)]+[(i,1,True)for i in range(1,8)])
    after=rows([(0,5e-6,True)]+[(i,.5,True)for i in range(1,8)])
    assert group_preserving_audit(e,before,after,True).status=="eligible"
    assert group_preserving_audit(e,before,after,False).status=="source_group_retention"
    n=0
    for a,b in (([],[]),(before,after[:-1]),(before,[("wrong",0.,True)]+after[1:]),(before,[("0",float("nan"),True)]+after[1:])):
        try:group_preserving_audit(e,a,b,False)
        except ValueError:n+=1
        else:raise AssertionError("invalid rows")
    assert n==4;return 9

def metric(g,hold,labels,base_scores,compact):
    d=_measure(g,hold,labels,())
    after=E._scores(g,hold);groups=collections.defaultdict(list)
    for (k,x,had),(k2,y,has)in zip(base_scores,after,strict=True):
        assert k==k2
        if had:groups[k].append((x,y,has))
    loss=sum(any(not v[2]for v in z)for z in groups.values())
    harm=sum(sum(v[1]for v in z)>1.05*sum(v[0]for v in z)+(1e-5*len(z)if compact else 0)+1e-8 for z in groups.values())
    return dict(spaces=d["spaces"],pairs=d["pairs"],assigned=d["assigned"],total=d["n"],trials=dict(collections.Counter(t["status"]for t in d["trials"])),
      accepted=dict(collections.Counter(t["kind"]for t in d["trials"]if t["status"]=="accepted")),
      held_old_groups=len(groups),held_old_group_lost=loss,held_old_group_harmed=harm,
      hops={hop:dict(n=len(v),forecast=sum(s=="forecast"for s,_ in v),mse=float(np.mean([x for _,x in v])))for hop,v in d["steps"].items()})

def run():
    n=controls();rows=[];start=time.monotonic()
    for seed,world in itertools.product((6011,6029,6811,6823),("split","unpredictable","merge","conflict")):
        fit,cal,review,hold,labels,_=_world(seed,world)
        base=E.EvolvingGraph(fit,cal,review,revise=False,abstract=False,compact=False);base_scores=E._scores(base,hold)
        for compact in (False,True):
            a=E.EvolvingGraph(fit,cal,review,abstract=False,compact=compact)
            # Detached same-source qualification only. No global/native use;
            # restore the original function even on exceptions.
            assert E._audit is original_audit
            try:E._audit=group_preserving_audit;b=E.EvolvingGraph(fit,cal,review,abstract=False,compact=compact)
            finally:E._audit=original_audit
            r=dict(seed=seed,world=world,compact=compact,base=metric(base,hold,labels,base_scores,compact),
                  stock=metric(a,hold,labels,base_scores,compact),guard=metric(b,hold,labels,base_scores,compact))
            rows.append(r);print(json.dumps(dict(seed=seed,world=world,compact=compact,stock=r["stock"]["trials"],guard=r["guard"]["trials"]),sort_keys=True),flush=True)
    by={}
    for cohort,seeds in (("original",(6011,6029)),("fresh",(6811,6823))):
      for world in ("split","unpredictable","merge","conflict"):
       for compact in (False,True):
        rr=[r for r in rows if r["seed"]in seeds and r["world"]==world and r["compact"]==compact]
        ss={}
        for arm in ("base","stock","guard"):
            x=[r[arm]for r in rr]
            ss[arm]=dict(accepted=sum(sum(a["accepted"].values())for a in x),
                statuses=dict(sum((collections.Counter(a["trials"])for a in x),collections.Counter())),
                f1=_f1([a["pairs"]for a in x])["f1"],held_old_groups=sum(a["held_old_groups"]for a in x),
                held_lost=sum(a["held_old_group_lost"]for a in x),held_harmed=sum(a["held_old_group_harmed"]for a in x),
                hops={h:dict(n=sum(a["hops"][h]["n"]for a in x),forecast=sum(a["hops"][h]["forecast"]for a in x),
                mse=float(np.mean([a["hops"][h]["mse"]for a in x])))for h in x[0]["hops"]})
        by[f"{cohort}:{world}:{int(compact)}"]=ss
    print(json.dumps(dict(scope="detached restrictive review guard, synthetic source groups, no held tuning/guarantee",controls=n,rows=rows,summary=by,
      elapsed_s=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)
if __name__=="__main__":run()
