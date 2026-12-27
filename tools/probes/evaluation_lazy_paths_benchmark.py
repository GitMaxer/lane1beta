"""Read-only native evaluation benchmark, real public BPE, no private owner.

Run unchanged from paired pinned checkouts; measure entry/native decoding/
rollback separately. Full BPE input inventory, constrained 5-token output
for a bounded non-learning workload; no language score claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
try:
    import resource
except ImportError:  # Windows does not provide getrusage
    resource = None
import statistics
import time

import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--zones',type=int,default=2)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--recovery',type=int,default=0)
    p.add_argument('--budget-bytes',type=int,default=None)
    a=p.parse_args()
    if a.repeats<3:raise ValueError('need warm repeat measurements')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(1)
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,
        cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
    try:
        labels=[c.encode_text(w) for w in ('green','yellow','orange','purple')]
        assert all(len(x)==1 for x in labels)
        ids=[x[0] for x in labels]+[int(c.eos_token_id)]
        c.spiking_language_loop.ensure_tokens(ids)
        c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
        c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
        digest=lambda: data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
        before=digest();rows=[]
        prompts=('The cloth is green. Name its color.','A yellow lamp glows. Name the color.',
                 'The orange shell rests here. Which color is it?')
        with ExternalEvaluationBackupCache() as cache:
            for i in range(a.repeats):
                prompt=prompts[i%len(prompts)]
                opts={};budget=None
                if a.budget_bytes is not None:
                    from ziwago.cortex.generation_snapshot_budget import GenerationSnapshotBudget
                    budget=GenerationSnapshotBudget(a.budget_bytes)
                    opts['generation_snapshot_budget']=budget
                t0=time.perf_counter()
                with c.evaluation_context(external_backup_cache=cache,strict_content=False,**opts):
                    t1=time.perf_counter();tick=int(c.chemistry.tick)
                    result=c.pure_neural_generate_response(prompt,max_tokens=2,beam_width=1,branch_factor=1,
                        mesh_recovery_extra_windows=a.recovery)
                    trace=[(r.get('decision'),r.get('mesh_event_available')) for r in c.last_token_evidence_trace]
                    ticks=int(c.chemistry.tick)-tick;t2=time.perf_counter()
                t3=time.perf_counter();after=digest();assert before==after
                accounting=budget.report() if budget is not None else None
                if accounting is not None:
                    assert not accounting['evaluation_active']
                    assert accounting['peak_reserved_payload_bytes']<=a.budget_bytes
                rows.append(dict(prompt=prompt,entry_s=t1-t0,decode_s=t2-t1,exit_s=t3-t2,total_s=t3-t0,
                                 budget=accounting,
                                 ticks=ticks,ids=ids,trace_sha=data_sha256(trace),
                                 response=result['pure_weight_generated_response'],
                                 finish=result['generation_finish_reason'],anchor_sha=after))
            info=dict(cache_hits=cache.hits,cache_misses=cache.misses)
        fields=('entry_s','decode_s','exit_s','total_s')
        report=dict(seed=a.seed,shape=[a.zones,a.width],tokenizer_sha256=c.tokenizer_sha256,
                    input_vocab=len(c._id_to_token_raw),output_vocab=len(ids),recovery=a.recovery,restore_exact=True,
                    rows=rows,peak_rss_kib=(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        if resource is not None and sys.platform.startswith('linux') else None),
                    warm_median={k:statistics.median(r[k] for r in rows[1:]) for k in fields},**info)
        print(json.dumps(report,indent=2))
    finally:c.close()

if __name__=='__main__':main()
