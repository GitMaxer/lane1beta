"""Measure prior/candidate decoder observation only on a real frozen CPU receipt."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import time

import torch

from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round05_native_response import fixture,controlled_inputs


def prior_module(path,name):
    spec=importlib.util.spec_from_file_location("ziwago.cognition.language."+name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def run(prior_root):
    torch.set_num_threads(1)
    old_trace=prior_module(prior_root/"speech_trace.py","_nightlab_prior_speech_trace")
    old_module=prior_module(prior_root/"coincidence_sll.py","_nightlab_prior_coincidence_sll")
    old_module.grounded_zone_trace=old_trace.grounded_zone_trace
    old_module.source_clock_binding=old_trace.source_clock_binding
    c=fixture(19,capacitance=2.,ff_strength=.05,dwell=6)
    out=c.life.present(c,controlled_inputs(1)[0],plastic_override=False,
                       hippocampal_learning_override=False,route_lock_ids=[0,1])
    out.language_onset=True
    prior=old_module.CoincidenceLanguageLoop(c.moe_cortex,seed=20)
    new=CoincidenceLanguageLoop(c.moe_cortex,seed=20)
    rows=[]
    for role in (False,True):
        trace=torch.zeros(8,256)
        if role:
            for i in range(8):trace[i,5*i:5*i+5]=1.
        for loop in (prior,new):loop._active_role_aligned_trace=trace if role else None
        a=lambda:prior.cortical_features(out)
        b=lambda:new.cortical_features(out)
        for _ in range(5):assert torch.equal(a(),b())
        samples=[]
        for i in range(10):
            times={}
            for name,fn in ([("prior",a),("candidate",b)] if i%2==0 else [("candidate",b),("prior",a)]):
                start=time.perf_counter()
                for _ in range(50):result=fn()
                times[name]=(time.perf_counter()-start)*20  # ms/call
            samples.append(times)
        assert torch.equal(a(),b())
        rows.append(dict(role=role,native_frames=len(out.zone_event_frames),
                         prior_ms=statistics.median(s["prior"] for s in samples),
                         candidate_ms=statistics.median(s["candidate"] for s in samples),
                         paired_ratio=statistics.median(s["candidate"]/s["prior"] for s in samples),
                         feature_sha=data_sha256(a())))
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior-language",required=True);a=p.parse_args()
    print(json.dumps(run(Path(a.prior_language)),sort_keys=True,separators=(",",":")))
