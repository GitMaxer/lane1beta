"""Actual integrated physical and component CPU A/B; no G3 or GPU claim."""
import argparse
import ast
import json
import statistics
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from test_scco_integration import reduced
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
import ziwago.organism.integrated as integrated

BASELINE="faa4ace382e2586f7304dc8d6f8a7d608ce16875"


def old_methods():
    source=subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"show",
         BASELINE+":ziwago/organism/integrated.py"],text=True)
    klass=next(n for n in ast.parse(source).body
               if isinstance(n,ast.ClassDef) and n.name=="IntegratedOrganism")
    ns=dict(vars(integrated))
    names=("_tick_impl","_observe_cortical_load","_update_interoception")
    for node in klass.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),"exact-baseline-method","exec"),ns)
    return {name:ns[name] for name in names}


@contextmanager
def old_arm(methods):
    with ExitStack() as stack:
        for name,method in methods.items():
            stack.enter_context(patch.object(integrated.IntegratedOrganism,name,method))
        yield


def digest(c):
    return data_sha256(c.export_runtime_state())


def parity():
    methods=old_methods()
    results=[]
    for seed in (73,941):
        for case in ("awake","sleep_boundary","chemistry_off"):
            c=reduced(seed,zones=3,width=32)
            c.life.training_active=(case!="sleep_boundary")
            c.chemistry_actuation_enabled=(case!="chemistry_off")
            if case=="sleep_boundary":
                c.chemistry.request_sleep()
                c.chemistry.phase_elapsed_ms=c.chemistry.physiology_cfg.nrem_min_ms-.25
                c.scco_metabolic_mode="calcium_costly"
            if case=="chemistry_off":
                c.life.collect_telemetry=False
            g=torch.Generator().manual_seed(seed)
            schedule=[(torch.randn(64,generator=g),route) for route in ([0,1],[0,2],[1,2])]
            anchor=c.export_runtime_state()
            anchor_sha=digest(c)
            def arm():
                rows=[]
                for cue,route in schedule:
                    o=c.life.tick(c,cue,route_lock_ids=route)
                    rows.append(dict(tick=c.chemistry.tick,phase=c.chemistry.phase,
                                     out=data_sha256(export_runtime_tree(o)),
                                     raw_state=digest(c),
                                     active=list(o.active_expert_ids)))
                return rows
            with old_arm(methods):
                before=arm()
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            assert digest(c)==anchor_sha
            after=arm()
            assert before==after,(seed,case,before,after)
            results.append(dict(seed=seed,case=case,anchor=anchor_sha,records=after))
    return results


def benchmark(n_rep=8,n_iter=100):
    # Optional deferred implementation, not enabled by this release.
    import inspect
    if "intero_observations" not in inspect.signature(integrated.IntegratedOrganism._observe_cortical_load).parameters:
        raise RuntimeError("Apply the documented deferred experiment patch in a disposable worktree first")
    methods=old_methods()
    results=[]
    for zone_count,width in ((4,32),(16,32)):
        c=reduced(73,zones=zone_count,width=width)
        c.learning_enabled=False
        c.life.training_active=False
        route=list(range(min(3,zone_count)))
        o=c.life.tick(c,torch.ones(64),route_lock_ids=route)
        pfc=c.life.pfc_feedback
        anchor=c.export_runtime_state()
        anchor_sha=digest(c)
        def run(candidate,n):
            life=c.life
            start=time.perf_counter_ns()
            if candidate:
                for _ in range(n):
                    observed={}
                    life._observe_cortical_load(c,o,intero_observations=observed)
                    life._update_interoception(c,o,False,pfc,
                                               intero_observations=observed)
                    receipt=life.modulator_bundle(c)
                    raw=float(receipt["raw_f_mod"]); effective=float(receipt["f_mod"])
            else:
                for _ in range(n):
                    methods["_observe_cortical_load"](life,c,o)
                    methods["_update_interoception"](life,c,o,False,pfc)
                    raw=float(c.chemistry.f_mod()); effective=float(life.modulator_bundle(c)["f_mod"])
            elapsed=time.perf_counter_ns()-start
            return elapsed/n/1e6,digest(c),(raw,effective)
        timings=[]
        for i in range(-1,n_rep):
            row={}
            for name in (("old","new") if i%2==0 else ("new","old")):
                c.load_runtime_state(anchor,remove_missing_attributes=True)
                assert digest(c)==anchor_sha
                row[name]=run(name=="new",n_iter)
            assert row["old"][1:]==row["new"][1:],row
            if i>=0:timings.append(dict(old=row["old"][0],new=row["new"][0]))
        old=statistics.median(x["old"] for x in timings)
        new=statistics.median(x["new"] for x in timings)
        results.append(dict(zones=zone_count,width=width,active=route,n_reps=n_rep,
                            n_iter=n_iter,old_median_ms=old,new_median_ms=new,
                            paired_ratio_median=statistics.median(x["old"]/x["new"] for x in timings),
                            per_rep=timings))
    return results


def gate_benchmark():
    results=[]
    for enabled in (True,False):
        c=reduced(91,zones=16,width=32)
        c.learning_enabled=False
        c.chemistry_actuation_enabled=enabled
        c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
        before=digest(c)
        def old():
            return float(c.chemistry.f_mod()),float(c.life.modulator_bundle(c)["f_mod"])
        def new():
            post=c.life.modulator_bundle(c)
            return float(post["raw_f_mod"]),float(post["f_mod"])
        assert old()==new()
        rows=[]
        for trial in range(-1,32):
            row={}
            for key,fn in ((("old",old),("new",new)) if trial%2==0 else (("new",new),("old",old))):
                start=time.perf_counter_ns()
                for _ in range(200):
                    fn()
                row[key]=(time.perf_counter_ns()-start)/200/1e3
            if trial>=0:
                rows.append(row)
        assert digest(c)==before
        results.append(dict(enabled=enabled,old_us=statistics.median(x["old"] for x in rows),
                            new_us=statistics.median(x["new"] for x in rows),
                            paired_ratio=statistics.median(x["old"]/x["new"] for x in rows),
                            rows=rows))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench",action="store_true")
    parser.add_argument("--gate",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(gate_benchmark() if args.gate else benchmark() if args.bench else parity(),sort_keys=True))
