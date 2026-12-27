"""Compare default native tiny training across two exact source checkouts.

This records the whole raw core fingerprint but does not hide timestamp or
process-local metadata differences. Exact component hashes cover full cortex,
SLL, RNG and canonical free native receipt (not wall clock timing).
"""
from __future__ import annotations
import json
from tools.probes.cam_native_phase2 import _build
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256


def run(seed):
    c=_build(seed)
    raw=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
    pairs=[TokenizedDialogPair('cam_default_training_parity',c.encode_text(q),c.encode_text(a),2.5,split='train') for q,a in raw]
    initial=data_sha256(c.export_runtime_state())
    r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=['spiking','dendritic','hippocampus'])
    state=c.export_runtime_state();s=data_sha256(state)
    free=run_native_generation_probe(c,[GenerationCase('c','f','basal integrate',('dendrites',))],max_tokens=4,release_adaptation=True)
    return {'initial':initial,'post_raw_runtime':s,'restored_raw_runtime':data_sha256(c.export_runtime_state()),
            'cortex':data_sha256(state['moe_cortex']),'sll':data_sha256(state['spiking_language_loop']),
            'rng':data_sha256(state['rng']),'clock':int(c.chemistry.tick),
            'spiking_metrics':{k:v for k,v in r.items() if k.startswith('spiking_') and type(v) in (int,float)},
            'native_rollout_sha256':data_sha256(free['rows'][0])}


if __name__=='__main__':print(json.dumps({str(s):run(s) for s in (17,31,53)},sort_keys=True))
