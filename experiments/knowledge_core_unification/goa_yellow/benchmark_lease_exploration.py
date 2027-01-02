"""Fixed-target exploratory engineering stress, not semantic quality evidence.

Identical prospectively scripted local slot requests in each pair, exact
current HKB Map, pooled total caps including issue/extension/final validation.
This isolates repeated-verification overhead when many recurrent steps occur.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_extraction import load_core,PINNED_CORE_SHA256
from .benchmark_path_extraction import BASE,OWNER,SCOPE
from .extraction import GraphRequest,extract_view,extend_view,verify_current_view
from .hkb_direct import bind_hkb_read
from .verified_map_lease import QueryToken,issue_verified_lease

CAPS=(512,1024,2048,4096,8192,100000)


def fixture(core,seed):
    rng=random.Random(seed)
    entities={str(i):"N" for i in range(24)}
    roles=tuple(core.Role(r,"N","N",False) for r in ("r","s","t"))
    facts=tuple(core.Fact(f"k{i:03}",SCOPE,str(rng.randrange(24)),
                          rng.choice(("r","s","t")),str(rng.randrange(24)),str(rng.randrange(5)))
                for i in range(240))
    world=core.Map(entities,roles,facts)
    req=GraphRequest(OWNER,world.version,SCOPE,("r",),1,subjects=("0",),
                     domain_dispatch=False)
    initial=extract_view(world,req,BASE,owner=OWNER)
    initial=replace(initial,roles=("r","s","t"),complete=False,reason="exploration_seed")
    # Freeze explicit target sequence using a separate unrestricted setup
    # pass. Neither capped arm gets future HKB facts or answer labels; both
    # receive the same requested (subject,predicate) list at each round.
    view=initial
    sequence=[]
    for _ in range(16):
        v=verify_current_view(world,view,BASE,owner=OWNER)
        assert v.ok
        known={(s.subject,s.predicate) for s in view.slots if s.status!="truncated"}
        missing=[(n,r) for n,_ in v.reached for r in ("r","s","t") if (n,r) not in known]
        if not missing:
            break
        targets=tuple(rng.sample(missing,min(len(missing),1+rng.randrange(3))))
        sequence.append(targets)
        x=extend_view(world,view,targets,BASE,owner=OWNER)
        assert x.status in ("extended","partial")
        view=x.view
    return world,initial,tuple(sequence),view


def run(world,initial,sequence,binding,cap,leased,dynamic=False):
    # Include seed extraction work, then same actual remaining budget.
    used=initial.cost.work_units
    token=QueryToken(f"fixed-exploration-{world.version}")
    assert used<=cap
    if leased:
        i=issue_verified_lease(binding,world,initial,replace(BASE,max_work_units=cap-used),
                               owner=OWNER,token=token)
        iw=i.work_units;lease=i.lease
        if lease is None:
            return dict(ok=False,work=used+iw,qualified_slots=0,issue=iw,extension=0,final=0,
                        rounds=0,stop=i.status)
    else:
        v=verify_current_view(world,initial,replace(BASE,max_work_units=cap-used),owner=OWNER)
        iw=v.work_units;lease=None
        if not v.ok:
            return dict(ok=False,work=used+iw,qualified_slots=0,issue=iw,extension=0,final=0,
                        rounds=0,stop=v.reason)
    used+=iw
    reserve=(cap-used)//3 if not dynamic else 0
    view=initial; ew=0;rounds=0
    for targets in sequence:
        left=cap-used-reserve
        if left<=0:
            break
        if leased:
            x=lease.extend(world,targets,BASE,owner=OWNER,token=token,expected_view=view,
                           max_total_work_units=left,reserve_final=dynamic)
        elif dynamic:
            # Strong conservative ordinary control: exact final cost for a
            # valid incomplete view; charge local slot-status scan. Prior
            # ordinary extension must reverify the same F. At most K role
            # checks, K new schema reads, K lookups, n row inspections; final
            # growth <=4K+2n. Reserve 2F+7K+3n before new owner reads.
            S=len(view.slots);E=len(view.edges)
            C=sum(s.status!="truncated" for s in view.slots)
            F=2*E+3*S+C+len(view.roles)+len(view.seeds)
            reserve_work=S+1
            if left<F+reserve_work:
                break
            used+=reserve_work;ew+=reserve_work
            left-=reserve_work
            k=min(len(targets),max(0,(left-2*F)//7))
            if k<=0:
                break
            n=max(0,(left-2*F-7*k)//3)
            eb=replace(BASE,max_role_checks=k,max_lookups=k,max_roles=k,
                       max_rows=min(BASE.max_rows,n),max_edges=min(BASE.max_edges,n),
                       max_work_units=3*k+n)
            left=F+3*k+n
            x=extend_view(world,view,targets[:k],eb,owner=OWNER,verification_budget=BASE,
                          max_total_work_units=left)
        else:
            x=extend_view(world,view,targets,BASE,owner=OWNER,verification_budget=BASE,
                          max_total_work_units=left)
        assert x.work_units<=left
        used+=x.work_units;ew+=x.work_units;rounds+=1
        view=x.view
        if x.status=="refused":
            break
    if leased:
        f=lease.finalize(world,replace(BASE,max_work_units=cap-used),owner=OWNER,
                         token=token,expected_view=view)
        ok=f.ok;fw=f.work_units;stop=f.reason
    else:
        f=verify_current_view(world,view,replace(BASE,max_work_units=cap-used),owner=OWNER)
        ok=f.ok;fw=f.work_units;stop=f.reason
    used+=fw
    assert used<=cap
    requested={key for targets in sequence for key in targets}
    closed={(s.subject,s.predicate) for s in view.slots if s.status!="truncated"}
    return dict(ok=ok,work=used,qualified_slots=len(closed&requested) if ok else 0,
                issue=iw,extension=ew,final=fw,rounds=rounds,stop=stop,
                slots=tuple(view.slots),edges=tuple(view.edges))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hkb-core",required=True)
    parser.add_argument("--seeds",type=int,default=40)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    core=load_core(args.hkb_core);binding=bind_hkb_read(core.read)
    rows=[]
    for seed in range(43000,43000+args.seeds):
        world,initial,sequence,full=fixture(core,seed)
        requested=len({k for targets in sequence for k in targets})
        for cap in CAPS:
            outputs={}
            for arm,leased,dynamic in (("ordinary_fixed",False,False),("lease_fixed",True,False),
                                        ("ordinary_dynamic",False,True),("lease_dynamic",True,True)):
                r=run(world,initial,sequence,binding,cap,leased,dynamic)
                outputs[arm]=r
                r=dict(r);r.pop("slots",None);r.pop("edges",None)
                rows.append(dict(seed=seed,cap=cap,arm=arm,requested=requested,**r))
            if cap==100000:
                for arm,r in outputs.items():
                    assert r["ok"] and r["qualified_slots"]==requested,(seed,arm,r)
                    assert r["slots"]==full.slots and r["edges"]==full.edges
    groups=defaultdict(list)
    for r in rows:
        groups[r["cap"],r["arm"]].append(r)
    summaries=[]
    for (cap,arm),values in sorted(groups.items()):
        summaries.append(dict(cap=cap,arm=arm,attempts=len(values),
                              final_verified=sum(r["ok"] for r in values),
                              requested_slots=sum(r["requested"] for r in values),
                              qualified_slots=sum(r["qualified_slots"] for r in values),
                              median_work=median(r["work"] for r in values),
                              median_issue=median(r["issue"] for r in values),
                              median_extension=median(r["extension"] for r in values),
                              median_final=median(r["final"] for r in values),
                              median_rounds=median(r["rounds"] for r in values)))
    out={"scope":"actual exact HKB Map, fresh synthetic cyclic graph fixed-target exploration; engineering closure throughput, not semantic utility",
         "hkb_core_sha256":PINNED_CORE_SHA256,"fixtures":args.seeds,"attempts":len(rows),
         "unrestricted_exact_slot_parity":args.seeds,"summary":summaries,
         "limits":"Identical pre-scripted target sequence from separate unrestricted setup, no proof or learned policy. Equal total pooled cap incl seed, issue, extensions and explicit final validation. Fixed arms reserve 1/3 after issue. Lease dynamic uses exact projected final view bound before slot admission. Ordinary dynamic uses conservative same-view final bound and worst K new slots/n new rows, charging local status scan; no owner peek. Only final verified current requested slots count. No HKB write or native execution."}
    if args.json:
        args.json.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
