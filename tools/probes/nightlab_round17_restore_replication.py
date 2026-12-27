"""Reproduce actual R12 overlap clone counts and ordinary restore control."""
from __future__ import annotations

import json
import statistics
import time
from unittest.mock import patch

import torch

from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256
from test_night12_snapshot_overlap import fixture, parity_receipt
from tools.probes.night12_snapshot_clone_bench import reference


def clone_counts():
    old=reference();new=mc._prepare_overlap_safe_sources
    rows=[]
    for f in (old,new):
        with patch.object(mc,"_prepare_overlap_safe_sources",f),patch(
                "ziwago.organism.flat._prepare_overlap_safe_sources",f):
            rows.append(parity_receipt())
    left,right=rows
    assert left["clones"]==[1,8] and right["clones"]==[1,1]
    assert left["raw_sha"]==right["raw_sha"]
    assert {k:v for k,v in left.items() if k!="clones"}=={k:v for k,v in right.items() if k!="clones"}
    return dict(prior=left,current=right,exact_payload_alias_version_parity=True)


def ordinary_restore(*,reps=6,calls=2):
    old=reference();new=mc._prepare_overlap_safe_sources
    c=fixture()
    snapshot=c.export_runtime_state()
    want=data_sha256(snapshot)
    durations=[[],[]]
    try:
        # Snapshot clones with no controlled overlapping aliases.
        for rep in range(reps):
            for arm in ((0,1) if rep%2==0 else (1,0)):
                f=(old,new)[arm]
                group=[]
                for _ in range(calls):
                    with patch.object(mc,"_prepare_overlap_safe_sources",f),patch(
                            "ziwago.organism.flat._prepare_overlap_safe_sources",f):
                        start=time.perf_counter()
                        c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
                        group.append(time.perf_counter()-start)
                    assert data_sha256(c.export_runtime_state())==want
                durations[arm].append(statistics.mean(group))
        med=[statistics.median(v) for v in durations]
        return dict(raw_seconds=durations,median_seconds=med,old_over_new=med[0]/med[1],
            reps=reps,calls_per_rep=calls,raw_state_sha=want,
            all_restores_exact=True,scope="native tiny CPU ordinary restore; excludes disk transaction")
    finally:
        c.close()


if __name__=="__main__":
    torch.set_num_threads(2)
    print(json.dumps(dict(torch=torch.__version__,threads=torch.get_num_threads(),
        clone_counts=clone_counts(),ordinary_restore=ordinary_restore()),sort_keys=True))
