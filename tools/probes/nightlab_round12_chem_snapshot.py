"""Actual same-owner tick snapshot and Mesh chemistry packing controls."""
import argparse
import ast
import json
import random
import statistics
import subprocess
import time
from contextlib import ExitStack,contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_v19_spiking_language import tiny_core
from test_scco_integration import reduced
from ziwago.organism.trainer_handoff import data_sha256
import ziwago.organism.integrated as integrated
import ziwago.cortex.moe_cortex as moe

BASELINE="1c4a760c7f26fe6581be765cecfebda326ebfb00"


def old_methods(module,cls,filename,names):
    source=subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"show",
         BASELINE+":"+filename],text=True)
    klass=next(n for n in ast.parse(source).body
               if isinstance(n,ast.ClassDef) and n.name==cls.__name__)
    ns=dict(vars(module))
    for node in klass.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),"exact-baseline-method","exec"),ns)
    return {name:ns[name] for name in names}


@contextmanager
def old_arm():
    with ExitStack() as stack:
        for module,cls,filename,names in (
                (integrated,integrated.IntegratedOrganism,"ziwago/organism/integrated.py",
                 ("export_tick_snapshot","restore_tick_snapshot")),
                (moe,moe.SparselyGatedCorticalMoE,"ziwago/cortex/moe_cortex.py",("step",))):
            for name,method in old_methods(module,cls,filename,names).items():
                stack.enter_context(patch.object(cls,name,method))
        yield


def parity():
    rows=[]
    for seed in (73,941):
        for case in ("awake","phase_boundary","chemistry_gap"):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            c=tiny_core()
            c.enable_integrated_organism(config=integrated.IntegrationConfig(
                ticks_per_token=1,dual_hippocampus_enabled=False))
            c.life.training_active=(case=="awake")
            c.chemistry.reward(-1.)
            if case=="phase_boundary":
                c.chemistry.request_sleep()
                c.chemistry.phase_elapsed_ms=c.chemistry.physiology_cfg.nrem_min_ms-.25
            elif case=="chemistry_gap":
                c.chemistry.advance(torch.zeros(2),dt_ms=.5)
            c.chemistry.zone_ado[0]=-0.0
            c.chemistry.s.da_phasic=-0.0
            g=torch.Generator().manual_seed(seed)
            cues=[torch.randn(64,generator=g)*.2 for _ in range(3)]
            anchor=c.life.export_tick_snapshot(c)
            anchor_sha=data_sha256(anchor)
            def arm():
                state0=c.life.export_tick_snapshot(c)
                assert data_sha256(state0)==anchor_sha
                records=[]
                for cue in cues:
                    out=c.life.tick(c,cue,route_lock_ids=[0,1])
                    records.append(dict(tick=c.chemistry.tick,phase=c.chemistry.phase,
                        time=c.chemistry.time_ms,clock=c.moe_cortex.global_clock_tick,
                        snapshot=data_sha256(c.life.export_tick_snapshot(c)),
                        output=data_sha256(moe.export_runtime_tree(out))))
                c.life.restore_tick_snapshot(c,state0)
                assert data_sha256(c.life.export_tick_snapshot(c))==anchor_sha
                assert torch.signbit(c.chemistry.zone_ado[0])
                return records
            with old_arm():
                old=arm()
            new=arm()
            assert old==new,(seed,case,old,new)
            rows.append(dict(seed=seed,case=case,anchor=anchor_sha,records=new))
    return rows


def benchmark():
    c=reduced(91,zones=16,width=32)
    c.learning_enabled=False
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    p=c.chemistry
    before=data_sha256(c.life.export_tick_snapshot(c))
    device=torch.device("cpu")
    def old():
        atp=p.zone_atp.to(device=device,dtype=torch.float32)
        ado=p.zone_ado.to(device=device,dtype=torch.float32)
        load=p.zone_load.to(device=device,dtype=torch.float32)
        return torch.stack((atp,ado,load),dim=1).detach()
    def new():
        return moe._pack_mesh_chemical_snapshot(p.zone_atp,p.zone_ado,p.zone_load,device)
    assert data_sha256(old())==data_sha256(new())
    rows=[]
    for i in range(-1,32):
        row={}
        for name,fn in ((("old",old),("new",new)) if i%2==0 else (("new",new),("old",old))):
            start=time.perf_counter_ns()
            for _ in range(200):
                fn()
            row[name]=(time.perf_counter_ns()-start)/200/1e3
        if i>=0:rows.append(row)
    assert data_sha256(c.life.export_tick_snapshot(c))==before
    return dict(old_us=statistics.median(x["old"] for x in rows),
                new_us=statistics.median(x["new"] for x in rows),
                paired_ratio=statistics.median(x["old"]/x["new"] for x in rows),
                wins=sum(x["old"]>x["new"] for x in rows),rows=rows)


def snapshot_cost():
    c=tiny_core()
    c.enable_integrated_organism()
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    old=old_methods(integrated,integrated.IntegratedOrganism,"ziwago/organism/integrated.py",
                    ("export_tick_snapshot",))["export_tick_snapshot"]
    a=old(c.life,c)
    sha=data_sha256(a)
    assert sha==data_sha256(c.life.export_tick_snapshot(c))
    result={}
    for group,fn,loops in (
            ("export",{"old":lambda:old(c.life,c),"new":lambda:c.life.export_tick_snapshot(c)},10),
            ("admit",{"new":lambda:c.life._admit_tick_chemistry_structure(a["roots"])},1000)):
        rows=[]
        for trial in range(-1,8):
            row={}
            order=tuple(fn) if trial%2==0 else tuple(reversed(fn))
            for key in order:
                start=time.perf_counter_ns()
                for _ in range(loops):
                    fn[key]()
                row[key]=(time.perf_counter_ns()-start)/loops/1e3
            if trial>=0:
                rows.append(row)
        result[group]={"median_us":{key:statistics.median(x[key] for x in rows) for key in fn},
                       "rows":rows}
    assert sha==data_sha256(c.life.export_tick_snapshot(c))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench",action="store_true")
    parser.add_argument("--snapshot-cost",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(snapshot_cost() if args.snapshot_cost else benchmark() if args.bench else parity(),sort_keys=True))
