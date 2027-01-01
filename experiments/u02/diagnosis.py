"""Score all answer branches, without Monte Carlo or access to the latent fault."""
from dataclasses import asdict,replace
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from hkb import Map, Law, inspect, diagnose
from hkb.inquiry import Inquiry, Probe, GuardedInquiry

ROOT = Path(__file__).resolve().parents[2]


def chess():
    bundle = json.loads((ROOT/"examples/chess.json").read_text(encoding="utf-8"))
    w = Map.load(bundle["map"])
    rule = Law.load(bundle["laws"][0])
    d = diagnose(inspect(w,rule,"В","конь"))
    return d


def instruments(d):
    # The first three inspections use an independent observer for each premise.
    # An additional audit of the log shares a channel with the original audit.
    def make(key,question,group,cost,accuracy,*suspects):
        values = tuple(accuracy if any(s in option for s in suspects) else 1-accuracy
                       for option in d.alternatives)
        return Probe(key,question,group,cost,values)
    return (
        make("piece","При повторной сверке коня заменяет другой предмет?",
             "observer-A",1,.96,"fact:C1","source:игрок"),
        make("metal","Анализ предмета расходится с описью?",
             "observer-B",1,.92,"fact:C2","source:опись"),
        make("head","Независимый осмотр расходится с записью о фигуре?",
             "observer-C",1,.93,"fact:C3","source:наблюдатель"),
        make("player","Контрольные записи игрока дают систематические ошибки?",
             "audit-A",1,.95,"source:игрок"),
        make("ledger","Обнаружена систематическая ошибка в описи?",
             "audit-B",2,.99,"source:опись"),
        make("ledger-fast","Экспресс-проверка описи выявила расхождение?",
             "audit-B",1,.76,"source:опись"),
        make("witness","Ошибается ли наблюдатель на контрольной партии?",
             "audit-C",1,.94,"source:наблюдатель"),
        make("rule","Правило даёт сбой на независимой контрольной постановке?",
             "external",2,.99,"law:материал_замены"),
    )


def measure(planner,strategy,actual=None,guard=None):
    truth = {q.key:q for q in (actual if actual is not None else planner.probes)}
    @lru_cache(None)
    def visit(history):
        decision = (guard.next(history) if guard is not None else
                    planner.next(history,"stop" if strategy=="random" else strategy))
        belief,_,eligible = planner.state(history)
        if strategy=="random":
            queries = [q for q in eligible if max(q.likelihood)!=min(q.likelihood)]
        else:
            queries = [decision.question] if decision.question else []
        # Rows are true causes, columns are probability of error, abstention and cost.
        result = np.zeros((len(belief),3))
        if not queries:
            if decision.hypothesis is None:
                result[:,1]=1.
            else:
                result[:,0]=[x!=decision.hypothesis for x in planner.options]
            return result
        for q in queries:
            yes = np.asarray(truth[q.key].likelihood)[:,None]
            a = visit(tuple(sorted(history+((q.key,True),))))
            b = visit(tuple(sorted(history+((q.key,False),))))
            result += yes*a + (1-yes)*b
            result[:,2] += q.cost
        return result/len(queries)
    error,defer,cost = np.asarray(planner.prior) @ visit(())
    loss = error+planner.defer*defer
    if actual is None and strategy!="random" and guard is None:
        assert abs(planner.next(strategy=strategy).loss-loss)<1e-10
    return {k:round(float(v),10) for k,v in dict(error=error,defer=defer,
            cost=cost,loss=loss,correct=1-error-defer).items()}


def run():
    d=chess()
    probes=instruments(d)
    priors={"uniform":None, "source":[4 if h[0].startswith("source:") else 1
                                     for h in d.alternatives],
            "law":[7 if h[0].startswith("law:") else 1 for h in d.alternatives]}
    rows=[]
    for name,prior in priors.items():
        for budget in (2,3,4,5):
            plan=Inquiry(d,probes,budget,prior=prior)
            report={s:measure(plan,s) for s in ("stop","greedy","random","optimal")}
            # Deliberately mis-specified quality: actual repeat observations are coin flips.
            actual=[replace(p,likelihood=(.5,)*len(d.alternatives))
                    if p.family.startswith("observer-") else p for p in probes]
            report["shifted"]={s:measure(plan,s,actual) for s in ("optimal","greedy")}
            guard=GuardedInquiry([plan,Inquiry(d,actual,budget,prior=prior)])
            bound=guard.next().loss_bound
            report["guarded"]={"bound":round(bound,10),
                               "nominal":measure(plan,"optimal",guard=guard),
                               "shifted":measure(plan,"optimal",actual,guard)}
            for side in ("nominal","shifted"):
                assert report["guarded"][side]["loss"] <= bound+1e-9 <= .2+1e-9
            start=plan.next()
            report.update(prior=name,budget=budget,first=start.question.key if start.question else None)
            rows.append(report)
    example=Inquiry(d,probes,4)
    q=example.next().question
    tree={str(ans):asdict(example.next(((q.key,ans),))) for ans in (True,False)}
    return {"diagnosis":asdict(d),"tests":[asdict(q) for q in probes],
            "scenarios":rows,"uniform_budget4":{"first":asdict(example.next()),"after":tree}}


if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
