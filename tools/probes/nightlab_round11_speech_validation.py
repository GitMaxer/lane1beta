"""CPU packed speech validation microbench on actual native physical windows.
No physical clock inside timed loop, no training or production checkpoint.
"""
from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch
import torch

from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
from ziwago.organism.trainer_handoff import data_sha256
import ziwago.cognition.language.coincidence_sll as coincidence
from ziwago.cognition.language.speech_trace import grounded_zone_trace, _grounded_zone_trace_reference


def run(dwell,reps=8,iterations=20):
    core=fixture(19,capacitance=.1,ff_strength=2.,dwell=dwell);loop=core.spiking_language_loop
    out=core.life.present(core,controlled_inputs(1)[0],plastic_override=False,
                          hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=True
    frames=tuple(out.zone_event_frames);assert len(frames)==dwell
    anchor=core.export_runtime_state();before=data_sha256(anchor)
    kw={'n_zones':core.moe_cortex.n_columns,'width':64,'bins':loop.temporal_bins,
        'expected_population':loop.mesh_population_size}
    expected=_grounded_zone_trace_reference(frames,**kw);actual=grounded_zone_trace(frames,**kw)
    assert torch.equal(actual,expected)
    methods={'reference':_grounded_zone_trace_reference,'packed':grounded_zone_trace}
    times={k:[] for k in methods}; direct={k:[] for k in methods}; digests={k:[] for k in methods}
    for i in range(reps):
        for name in (('reference','packed') if i%2==0 else ('packed','reference')):
            op=methods[name]
            # Same actual receipt and exact restored native state for each arm.
            core.load_runtime_state(anchor,remove_missing_attributes=True)
            assert data_sha256(core.export_runtime_state())==before
            for _ in range(3):op(frames,**kw)
            t=perf_counter()
            for _ in range(iterations):field=op(frames,**kw)
            direct[name].append((perf_counter()-t)*1e3/iterations)
            assert torch.equal(field,expected)
            with patch.object(coincidence,'grounded_zone_trace',op):
                for _ in range(2):loop.predict(out,loop.token_ids)
                t=perf_counter()
                for _ in range(iterations):scores=loop.predict(out,loop.token_ids)
                times[name].append((perf_counter()-t)*1e3/iterations)
            digests[name].append({'raw_state':data_sha256(core.export_runtime_state()),
                                  'feature':data_sha256(loop.last_features),'score':data_sha256(scores)})
    assert digests['reference']==digests['packed']
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==before
    return {'dwell':dwell,'zones':3,'population':128,'physical_ticks':list(f.tick_id for f in frames),
            'anchor_sha':before,'restored_sha':data_sha256(core.export_runtime_state()),'field_sha':data_sha256(expected),
            'raw_state_and_outputs_exact':True,'digests':digests,'reps':reps,'iterations_per_rep':iterations,
            'validation_pooling_ms':direct,'native_predict_ms':times,
            'validation_pooling_median_ms':{k:median(v) for k,v in direct.items()},
            'native_predict_median_ms':{k:median(v) for k,v in times.items()},
            'validation_pooling_ratio':median(direct['reference'])/median(direct['packed']),
            'native_predict_ratio':median(times['reference'])/median(times['packed'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reps',type=int,default=8);parser.add_argument('--iterations',type=int,default=20);args=parser.parse_args()
    torch.set_num_threads(1)
    reports=[run(d,args.reps,args.iterations) for d in (3,6,17)]
    print(json.dumps(reports,sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
