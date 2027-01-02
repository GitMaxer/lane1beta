"""Fresh incremental product-demand engine vs strongest path/recurrence."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import BASE,KINDS,OWNER,SCOPE,make_fixture,oracle_class,proof_class
from .benchmark_budgeted_recurrent import LONG,SHORT_CAPS,LONG_CAPS,long_fixture,path_control
from .hkb_direct import bind_hkb_read
from .budgeted_recurrent import recurrent_budgeted_hkb
from .demand_read import demand_read_hkb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--short-per-kind",type=int,default=8)
    parser.add_argument("--long-per-kind",type=int,default=12)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core);binding=bind_hkb_read(core.read)
    rows=[];delta_parity=[];fixtures=0
    for family,kinds,count,start,caps in (
            ("short",KINDS,args.short_per_kind,51000,SHORT_CAPS),
            ("long",LONG,args.long_per_kind,53000,LONG_CAPS)):
        for ki,kind in enumerate(kinds):
            for j in range(count):
                seed=start+ki*100+j;fixtures+=1
                world,laws,q,p=(make_fixture(core,kind,seed) if family=="short"
                                else long_fixture(core,kind,seed))
                expected=oracle_class(core.read(world,laws,SCOPE,q.subject,budget=4096))
                # Separate trusted-delta vs general independent prefix update
                # parity on the same unrestricted current Map.
                trusted=demand_read_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,
                                        budget=100000,shape=BASE,mode="lease",trusted_updates=True)
                general=demand_read_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,
                                        budget=100000,shape=BASE,mode="lease",trusted_updates=False)
                assert proof_class(trusted.result)==proof_class(general.result)==expected
                assert trusted.view.edges==general.view.edges and trusted.view.slots==general.view.slots
                delta_parity.append(dict(family=family,kind=kind,seed=seed,
                                         trusted_demand_work=trusted.demand_work,
                                         general_demand_work=general.demand_work,
                                         trusted_total=trusted.work_units,general_total=general.work_units))
                for cap in caps:
                    for mode,split in (("lease",(1,4)),("lease",(1,3)),("lease",(1,2)),
                                       ("ordinary",(1,3))):
                        r=demand_read_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,
                                          budget=cap,shape=BASE,mode=mode,proof_reserve=split)
                        got=proof_class(r.result)
                        ok=got==expected;wrong=got[0]!="unresolved" and not ok
                        if cap==100000 and not ok:
                            raise AssertionError((family,kind,seed,mode,r.stop,got,expected))
                        rows.append(dict(family=family,kind=kind,seed=seed,cap=cap,
                                         arm=f"demand_{mode}_{split[0]}/{split[1]}",
                                         correct=ok,wrong=wrong,work=r.work_units,
                                         final_verified=r.final_verified,proof_evaluations=r.proof_evaluations,
                                         rounds=len(r.steps),demand=r.demand_work,extension=r.extension_work,
                                         proof=r.proof_work,stop=r.stop))
                    for mode in ("lease","ordinary","ordinary_rowcap"):
                        r=recurrent_budgeted_hkb(binding,world,q,laws,owner=OWNER,context=SCOPE,
                                                 budget=cap,shape=BASE,mode=mode,max_rounds=12)
                        got=proof_class(r.result);ok=got==expected;wrong=got[0]!="unresolved" and not ok
                        if cap==100000 and not ok:
                            raise AssertionError((family,kind,seed,mode,r.stop,got,expected))
                        rows.append(dict(family=family,kind=kind,seed=seed,cap=cap,arm=f"recurrent_{mode}",
                                         correct=ok,wrong=wrong,work=r.work_units,
                                         final_verified=r.final_verified,proof_evaluations=len(r.rounds),
                                         rounds=len(r.rounds),demand=0,extension=r.extension_work,
                                         proof=r.proof_work,stop=r.stop))
                    for arm,split,qualified in (("path_1/3",(1,3),False),("path_1/2",(1,2),False),
                                                ("path_qualified_1/2",(1,2),True)):
                        got,work,stop,verified=path_control(world,laws,q,p,cap,split,qualified)
                        ok=got==expected;wrong=got[0]!="unresolved" and not ok
                        if cap==100000 and not ok:raise AssertionError((family,kind,seed,arm,stop))
                        rows.append(dict(family=family,kind=kind,seed=seed,cap=cap,arm=arm,
                                         correct=ok,wrong=wrong,work=work,final_verified=verified,
                                         proof_evaluations=1,rounds=1,demand=0,extension=0,proof=0,stop=stop))
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["family"],r["kind"],r["cap"],r["arm"]].append(r)
        grouped[r["family"],"ALL",r["cap"],r["arm"]].append(r)
    summaries=[]
    for (family,kind,cap,arm),values in sorted(grouped.items()):
        summaries.append(dict(family=family,kind=kind,cap=cap,arm=arm,attempts=len(values),
                              correct_definitive=sum(r["correct"] for r in values),
                              wrong_definitive=sum(r["wrong"] for r in values),
                              final_verified=sum(r["final_verified"] for r in values),
                              median_work=median(r["work"] for r in values),
                              median_rounds=median(r["rounds"] for r in values),
                              median_proof_evaluations=median(r["proof_evaluations"] for r in values),
                              median_demand=median(r["demand"] for r in values),
                              median_extension=median(r["extension"] for r in values),
                              median_proof=median(r["proof"] for r in values),
                              stops=dict(Counter(r["stop"] for r in values))))
    delta_summary=[]
    for family in ("short","long"):
        rr=[r for r in delta_parity if r["family"]==family]
        delta_summary.append(dict(family=family,fixtures=len(rr),
                                  trusted_demand=median(r["trusted_demand_work"] for r in rr),
                                  general_demand=median(r["general_demand_work"] for r in rr),
                                  trusted_total=median(r["trusted_total"] for r in rr),
                                  general_total=median(r["general_total"] for r in rr)))
    out={"scope":"actual pinned HKB Map, synthetic fresh declared-law missing-slot demand search, detached",
         "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":fixtures,"attempts":len(rows),
         "wrong_definitive":sum(r["wrong"] for r in rows),
         "trusted_delta_exact_parity":len(delta_parity),"delta_summary":delta_summary,
         "summary":summaries,
         "limits":"Demand uses trusted exact monotone extenders, incremental product states and one independent full semantic replay plus live final check; fixed proof reserve 1/4,1/3,1/2. Strong recurrent dynamic lease/ordinary preview/rowcap controls, direct path 1/3,1/2 and qualified path. All same total logical cap and current HKB oracle; no HKB write/native authority. General external update retains full prefix validation, trusted delta only in same-process exact extender runner."}
    if args.json:
        args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in out.items() if k!="summary"}|
                     {"all":[x for x in summaries if x["kind"]=="ALL"]},indent=2))


if __name__=="__main__":
    main()
