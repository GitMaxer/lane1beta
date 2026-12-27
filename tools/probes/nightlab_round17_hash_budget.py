"""Independent R17 CPU digest cost, no production changes or G3 stage.

Actual tiny Flat staged protocol plus full-artifact synthetic decoder shapes.
The large arrays are not admissible candidates and are never installed.
"""
from __future__ import annotations

import ast
import copy
import json
import random
import statistics
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch

from ziwago.organism import trainer_handoff as th
from test_wave39_native_handoff import native_fixture, probe as physical_probe, warmup as physical_warmup

PRIOR = "0c79da9d3798c06abfe514c7b555b0cef2665e96"


def baseline_chunks():
    source=subprocess.check_output(["git","show",PRIOR+":ziwago/organism/trainer_handoff.py"],text=True)
    parsed=ast.parse(source)
    node=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=="_tensor_chunks")
    ctx=dict(vars(th))
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<pinned prior byte chunks>","exec"),ctx)
    return ctx[node.name]


def actual_stage():
    random.seed(317);np.random.seed(317);torch.manual_seed(317)
    c,plan,export,candidate=native_fixture()
    original=th.data_sha256(c.export_runtime_state())
    expected=th._staged_artifact_pins(export,candidate)
    original_pins=th._staged_artifact_pins
    times=[];callback_times={"probe":[],"warmup":[]};during_callback=False
    def pins(e,b):
        assert not during_callback
        start=time.perf_counter()
        values=original_pins(e,b)
        times.append(time.perf_counter()-start)
        assert values==expected
        return values
    def monitor(name,fn,*args):
        nonlocal during_callback
        during_callback=True;start=time.perf_counter()
        try:return fn(*args)
        finally:
            callback_times[name].append(time.perf_counter()-start)
            during_callback=False
    def run(instrument):
        start=time.perf_counter()
        context=patch.object(th,"_staged_artifact_pins",pins) if instrument else patch.object(th,"_staged_artifact_pins",original_pins)
        with context:
            r=th.run_staged_trial(c,export,candidate,plan,
                probe=(lambda *a:monitor("probe",physical_probe,*a)) if instrument else physical_probe,
                advance_warmup=(lambda *a:monitor("warmup",physical_warmup,*a)) if instrument else physical_warmup,
                evaluation_dataset_sha256=plan["dataset_sha256"],disposable=True)
        elapsed=time.perf_counter()-start
        assert th.data_sha256(c.export_runtime_state())==original
        norm={k:v for k,v in r.items() if not (k.startswith("measured_") or k=="total_trial_wall_seconds")}
        return dict(total_caller_seconds=elapsed,reported_trial_wall_seconds=r["total_trial_wall_seconds"],
            reported_physical_warmup_wall_seconds=r["measured_total_warmup_wall_seconds"],
            normalized_sha=th.data_sha256(norm),receipt_status=r["status"],x_ticks=r["x_ticks"])
    try:
        unwrapped=run(False)
        measured=run(True)
        assert unwrapped["normalized_sha"]==measured["normalized_sha"]
        assert th._staged_artifact_pins(export,candidate)==expected
        return dict(anchor_sha=original,restored_sha=th.data_sha256(c.export_runtime_state()),
            pins_per_trial=len(times),pin_seconds=times,pins_total_seconds=sum(times),
            pin_fraction_of_caller_wall=sum(times)/measured["total_caller_seconds"],
            probe_calls=len(callback_times["probe"]),warmup_calls=len(callback_times["warmup"]),
            probe_wall_seconds=sum(callback_times["probe"]),warmup_wall_seconds=sum(callback_times["warmup"]),
            full_artifact_pins=expected,unwrapped=unwrapped,instrumented=measured),export,candidate
    finally:
        c.close()


def source_artifacts(export,candidate,width,layout="contiguous"):
    """Real fixture metadata + synthetic owner arrays to measure raw hash only."""
    a=copy.deepcopy(export);b=copy.deepcopy(candidate)
    # Different allocations and opposite values; no shared source storage.
    if layout=="strided":
        ea=torch.arange(width*516,dtype=torch.float32).reshape(width,516).T
        cb=(-ea.T).contiguous().T
    elif layout=="contiguous":
        ea=torch.arange(width*516,dtype=torch.float32).reshape(516,width)
        cb=-ea
    else:raise ValueError("unknown layout")
    ea.div_(max(width*516,1));cb.div_(max(width*516,1))
    a["base_weights"]["w_projector"]=ea
    b["weights"]["w_projector"]=cb
    # Deliberately keep an explicit non-admission label. Hash timing only,
    # no fake tokenizer contract or claim of valid export/candidate.
    a["format"]="SYNTHETIC_HASH_COST_ONLY"
    b["format"]="SYNTHETIC_HASH_COST_ONLY"
    return a,b


def byte_volume(value):
    seen=set()
    def visit(v):
        if isinstance(v,torch.Tensor):
            if id(v) in seen:return 0
            seen.add(id(v));return v.numel()*v.element_size()
        if isinstance(v,dict):return sum(visit(x) for x in v.values())
        if isinstance(v,(list,tuple)):return sum(visit(x) for x in v)
        return 0
    return visit(value)


def hash_pair_bench(e,b,*,reps=6,calls=2):
    old=baseline_chunks();new=th._tensor_chunks
    expected=th._staged_artifact_pins(e,b)
    timings=[[],[]]
    for i,func in enumerate((old,new)):
        with patch.object(th,"_tensor_chunks",func):
            assert th._staged_artifact_pins(e,b)==expected
    for rep in range(reps):
        order=(0,1) if rep%2==0 else (1,0)
        for arm in order:
            with patch.object(th,"_tensor_chunks",(old,new)[arm]):
                start=time.perf_counter()
                for _ in range(calls):
                    result=th._staged_artifact_pins(e,b)
                    assert result==expected
                timings[arm].append((time.perf_counter()-start)/calls)
    med=[statistics.median(v) for v in timings]
    return dict(raw_seconds=timings,median_seconds=med,old_over_new=med[0]/med[1],
        reps=reps,calls_per_rep=calls,full_artifact_pins=expected,
        tensor_byte_volume=byte_volume(e)+byte_volume(b),digest_parity=True)


def main():
    torch.set_num_threads(1)
    actual,e,b=actual_stage()
    rows=[]
    for width,layout in ((2,"contiguous"),(8192,"contiguous"),(50257,"contiguous"),(8192,"strided")):
        a,c=source_artifacts(e,b,width,layout)
        r=hash_pair_bench(a,c)
        r.update(shape=[516,width],layout=layout,
            not_a_valid_native_export=True,
            same_pin_count_arithmetic_only_seconds=r["median_seconds"][1]*actual["pins_per_trial"],
            same_pin_count_tensor_byte_volume=r["tensor_byte_volume"]*actual["pins_per_trial"])
        rows.append(r)
        del a,c
    print(json.dumps(dict(torch=torch.__version__,threads=torch.get_num_threads(),
        actual_tiny_stage=actual,synthetic_full_artifact_hashes=rows,
        scope="CPU isolated complete-pair hash; no full G3 stage, trainer or GPU measurement"),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
