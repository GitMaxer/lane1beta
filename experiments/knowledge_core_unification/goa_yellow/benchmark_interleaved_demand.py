"""Fresh mixed-guard scarcity panel: interleaved activation vs wait-all/trie."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import BASE,OWNER,SCOPE,oracle_class,proof_class
from .benchmark_budgeted_recurrent import path_control
from .hkb_direct import bind_hkb_read
from .path_extraction import PathPlan,PathSpec
from .proofs import Query
from .demand_read import demand_read_hkb

MIXED=("expensive_guard_body_conflict","late_prefix_extension","mixed_broad_branch",
       "guard_conflict_early","all_guarded","guard_body_shared")
CAPS=(128,256,512,1024,2048,4096,100000)


def mixed_fixture(core,kind,seed):
    rng=random.Random(seed)
    n=24+rng.randrange(9)
    entities={f"n{i}":"N" for i in range(n)}
    body=("r","s","t","u","v")
    body_functional=kind!="mixed_broad_branch"
    roles=[core.Role(x,"N","N",body_functional) for x in body]
    roles.append(core.Role("h","N","N",False))
    roles.extend(core.Role(f"g{i}","N","N") for i in range(5))
    rows={}
    for pred in body:
        for i in range(n):
            if rng.random()<.08:
                continue
            count=1 if body_functional else 2+rng.randrange(2)
            rows[f"n{i}",pred]=tuple(f"n{k}" for k in rng.sample(range(n),count))
    if kind=="expensive_guard_body_conflict":
        rows["n0","r"]=("n1",)
        rows["n1","s"]=("n2","n3")  # actual unguarded functional conflict
        specs=[(("r","s","t"),None)]
        for i in range(5):
            # Costly but compatible duplicate guard observations. These
            # preserve independent source groups and must be closed atomically.
            rows["n0",f"g{i}"]=("n7",)*(12+rng.randrange(21))
            specs.append((("u","v","t"),(f"g{i}","n7")))
    elif kind=="late_prefix_extension":
        rows["n0","r"]=("n1",);rows["n1","s"]=("n2",)
        rows["n2","t"]=("n3",);rows["n3","u"]=("n4",)
        rows["n0","g0"]=("n7",)*(10+rng.randrange(13))
        rows["n0","g1"]=("n8",)
        specs=[(("r","s"),None),(("r","s","t","u"),("g0","n7")),
               (("v","t"),("g1","n7")),(("r","s","v"),("g2","n7"))]
    elif kind=="mixed_broad_branch":
        specs=[(("r","s"),None),(("t","u"),None)]
        for i in range(5):
            if i%3==0:rows["n0",f"g{i}"]=("n7",)*(2+rng.randrange(5))
            elif i%3==1:rows["n0",f"g{i}"]=("n8",)
            specs.append((("r","s",body[(2+i)%len(body)]),(f"g{i}","n7")))
    elif kind=="guard_conflict_early":
        rows["n0","g0"]=("n7","n8")
        rows["n0","g1"]=("n7",)*(8+rng.randrange(10))
        specs=[(("r","s","t"),None),(("u","v"),("g0","n7")),
               (("r","s","u"),("g1","n7"))]
    elif kind=="all_guarded":
        specs=[]
        for i in range(5):
            if i%3==0:rows["n0",f"g{i}"]=("n7",)*(2+rng.randrange(9))
            elif i%3==1:rows["n0",f"g{i}"]=("n8",)
            specs.append((("r","s",body[(2+i)%len(body)]),(f"g{i}","n7")))
    else:
        rows["n0","g0"]=("n1",)*(3+rng.randrange(7))
        rows["n0","r"]=("n2",)
        rows["n1","s"]=("n3",)
        rows["n2","t"]=("n4",)
        specs=[(("g0","s"),None),(("r","t"),("g0","n1")),
               (("r","s"),("g1","n7"))]
    facts=[]
    for (sub,pred),targets in sorted(rows.items()):
        for j,target in enumerate(targets):
            facts.append(core.Fact(f"e{len(facts):05}",SCOPE,sub,pred,target,
                                   f"src-{sub}-{pred}-{j}"))
    for source in facts[:min(8,len(facts))]:
        facts.append(core.Fact(f"e{len(facts):05}","other",source.subject,source.role,
                               source.obj,"other-source"))
    world=core.Map(entities,tuple(roles),tuple(facts))
    laws=tuple(core.Law(f"L{i}",chain,"h",guard,
                        fit_versions=((SCOPE,world.scope_versions[SCOPE]),))
               for i,(chain,guard) in enumerate(specs))
    q=Query("n0","h")
    p=PathPlan(OWNER,world.version,SCOPE,q.subject,q.predicate,
               tuple(PathSpec.from_hkb(l) for l in laws),world.scope_versions[SCOPE])
    return world,laws,q,p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core);binding=bind_hkb_read(core.read)
    rows=[];fixtures=0
    for ki,kind in enumerate(MIXED):
        for j in range(args.seeds_per_kind):
            seed=55000+ki*100+j;fixtures+=1
            world,laws,q,p=mixed_fixture(core,kind,seed)
            expected=oracle_class(core.read(world,laws,SCOPE,q.subject,budget=4096))
            for cap in CAPS:
                for guard_mode in ("wait_all","interleaved"):
                    for split in ((1,4),(1,3),(1,2)):
                        r=demand_read_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,
                                          budget=cap,shape=BASE,guard_mode=guard_mode,
                                          mode="lease",proof_reserve=split)
                        got=proof_class(r.result)
                        ok=got==expected;wrong=got[0]!="unresolved" and not ok
                        if cap==100000 and not ok:
                            raise AssertionError((kind,seed,guard_mode,split,got,expected,r.stop))
                        rows.append(dict(kind=kind,seed=seed,cap=cap,arm=f"{guard_mode}_{split[0]}/{split[1]}",
                                         correct=ok,wrong=wrong,work=r.work_units,
                                         final_verified=r.final_verified,proof_evaluations=r.proof_evaluations,
                                         rounds=len(r.steps),demand=r.demand_work,stop=r.stop))
                for arm,split,qualified in (("path_1/3",(1,3),False),("path_1/2",(1,2),False),
                                            ("path_qualified_1/2",(1,2),True)):
                    got,work,stop,verified=path_control(world,laws,q,p,cap,split,qualified)
                    ok=got==expected;wrong=got[0]!="unresolved" and not ok
                    if cap==100000 and not ok:raise AssertionError((kind,seed,arm,stop))
                    rows.append(dict(kind=kind,seed=seed,cap=cap,arm=arm,correct=ok,wrong=wrong,
                                     work=work,final_verified=verified,proof_evaluations=1,
                                     rounds=1,demand=0,stop=stop))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["kind"],r["cap"],r["arm"]].append(r)
        grouped["ALL",r["cap"],r["arm"]].append(r)
    summaries=[]
    for (kind,cap,arm),values in sorted(grouped.items()):
        summaries.append(dict(kind=kind,cap=cap,arm=arm,attempts=len(values),
                              correct_definitive=sum(r["correct"] for r in values),
                              wrong_definitive=sum(r["wrong"] for r in values),
                              final_verified=sum(r["final_verified"] for r in values),
                              median_work=median(r["work"] for r in values),
                              median_rounds=median(r["rounds"] for r in values),
                              median_demand=median(r["demand"] for r in values),
                              stops=dict(Counter(r["stop"] for r in values))))
    out={"scope":"actual exact pinned HKB Map, synthetic mixed-guard scarcity; detached",
         "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":fixtures,"attempts":len(rows),
         "wrong_definitive":sum(r["wrong"] for r in rows),"summary":summaries,
         "limits":"Interleaved and wait-all same lease runner, actual HKB type/pin and final proof/live verification, same fixed proof reserve 1/4,1/3,1/2; no positive until all required guards/body demands close. Direct path-trie 1/3,1/2 and independent plan qualified comparator. No hidden prefix replay, activation/reachability charged, no native/physical authority."}
    if args.json:
        args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="summary"}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
