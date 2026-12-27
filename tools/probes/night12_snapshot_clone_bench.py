"""Actual CPU Flat restore and overlap-clone allocation benchmark."""
import ast
import json
import statistics
import subprocess
import time
from unittest.mock import patch

import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256
from test_night12_snapshot_overlap import fixture, prepare_swap

BASELINE='1c4a760c7f26fe6581be765cecfebda326ebfb00'


def reference():
    source=subprocess.check_output(['git','show',BASELINE+':ziwago/cortex/moe_cortex.py']).decode()
    node=next(n for n in ast.parse(source).body
              if isinstance(n,ast.FunctionDef) and n.name=='_prepare_overlap_safe_sources')
    module=ast.Module(body=[node],type_ignores=[])
    namespace=dict(vars(mc))
    exec(compile(module,'<exact-baseline-overlap>','exec'),namespace)
    return namespace[node.name]


def measured(call,reps,calls):
    values=[[],[]]
    for rep in range(reps):
        order=(0,1) if rep%2==0 else (1,0)
        for arm in order:
            durations=[]
            for _ in range(calls):
                durations.append(call(arm))
            values[arm].append(statistics.mean(durations)*1000)
    med=[statistics.median(v) for v in values]
    return dict(raw_ms=values,median_ms=med,speedup=med[0]/med[1],
                reps=reps,calls_per_rep=calls)


def main():
    old=reference();new=mc._prepare_overlap_safe_sources
    x=torch.arange(262144,dtype=torch.float32);y=x+1
    extra=24
    saved={'a':x,'b':y,'aliases':[y]*extra}
    current={'a':y,'b':x,'aliases':[torch.empty_like(y) for _ in range(extra)]}
    expect={id(x):data_sha256(x),id(y):data_sha256(y)}
    functions=[old,new]
    def isolated(arm):
        memo={};begin=time.perf_counter()
        functions[arm](current,saved,memo)
        duration=time.perf_counter()-begin
        copies=memo[mc._RUNTIME_OVERLAP_SOURCE_COPIES]
        assert {k:data_sha256(v) for k,v in copies.items()}==expect
        return duration
    preflight=measured(isolated,8,8)
    core=fixture()
    def actual(arm):
        snapshot=prepare_swap(core,x,y,extra)
        want=data_sha256(snapshot)
        with patch.object(mc,'_prepare_overlap_safe_sources',functions[arm]),patch(
                'ziwago.organism.flat._prepare_overlap_safe_sources',functions[arm]):
            begin=time.perf_counter()
            core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
            duration=time.perf_counter()-begin
        assert data_sha256(core.export_runtime_state())==want
        assert core._night12_a is y and core._night12_b is x
        assert all(t is x for t in core._night12_aliases)
        return duration
    runtime=measured(actual,8,2)
    print(json.dumps(dict(preflight=preflight,actual_restore=runtime,
          source_size_bytes=x.numel()*x.element_size(),repeated_saved_aliases=extra,
          clone_count_old=extra+2,clone_count_new=2,threads=torch.get_num_threads()),sort_keys=True))


if __name__=='__main__':
    main()
