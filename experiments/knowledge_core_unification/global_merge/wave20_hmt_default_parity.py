"""Independent stock path parity: HMT opt-in never called."""
import json, tempfile, pathlib, random, sys, hashlib
import numpy as np
import torch
from test_v19_spiking_language import tiny_core
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.organism.trainer_handoff import data_sha256

def run(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp); (p/'vocab.json').write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3,'bc':4,'abc':5})); (p/'merges.txt').write_text('#version: 0.2\na b\nb c\nab c\n')
        c=tiny_core(); c.vsa_encoder=CompositionalVSABPEEncoder(str(p/'vocab.json'),str(p/'merges.txt'),n_base=3,seed=seed)
        c._vec64_cache={}; c.spiking_language_loop.ensure_tokens(list(range(6))); c.life.cfg.ticks_per_token=1
        table=c.vsa_encoder.compile_cortical_table(list(range(6)))
        def state():
            v=capture_native_checkpoint(c);return [v.tick,v.state['runtime_sha256']]
        steps=[state()]
        for i,k in enumerate([0,3,1,4,5,2,0,4,1,5,3,2]):
            c.life.present(c,c.vsa_encoder.project_token_to_cortex(k).float(),plastic_override=(i>=6),hippocampal_learning_override=(i>=6),dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
            steps.append(state())
        return {'seed':seed,'native_steps':steps,'table_sha256':data_sha256(table),'projection_sha256':data_sha256(c.vsa_encoder.w_proj)}
print(json.dumps([run(s) for s in (1901,1907)],indent=2,sort_keys=True))
