"""Exposed 12047 native local credit replay on exact detached HMT12 fallback.
This is a sparse local score carrier, not a proof of 256D/512D HKB storage.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from .exposed_requal import CHECKPOINT_SHA,OLD_PIN,SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS
from ..purple_hmt_native_qualification_p367 import isolated_context_pa as prior
from ..purple_vsa2_transactional_sparse_pa_p353 import bank
from ..purple_vsa2_retention_admission_p347 import gate
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
CANDIDATE=('e08d83d4a274a2f9086aacdf2771605553eae015253f218b12c488fb2fc1f6ee',255)
PRIOR_SHA='5b58a0a31deaa2566551e4ce278122e808e9dea3cbad85802c59b0f5b161aa1b'
BANK_SHA='30beab79f21cbdfffdffc4746cad6e81aa28aaf7d256962694dedc23b579f977'
GATE_SHA='ef3c5d9e5f61ce1d48ec7b75166da6ba5c309961574b3a08403d734befdfd152'

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runtime=runtime_package_sha256(a.root)
    assert runtime==CANDIDATE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    assert sha(Path(prior.__file__))==PRIOR_SHA and sha(Path(bank.__file__))==BANK_SHA and sha(Path(gate.__file__))==GATE_SHA
    q=json.loads(a.qualification.read_text());assert q['scope']=='exposed old owner source migration diagnostic only' and q['seed']==12047 and q['runtime']==list(SOURCE) and q['loaded_pin']==q['old_state_pin']==OLD_PIN and q['exact_state'] and q['qualification'] and q['scores']=={'old':6,'monitor':6,'confirmation':5}
    assert sha(a.checkpoint)==CHECKPOINT_SHA
    for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
    torch.set_num_threads(1);random.seed(12047);np.random.seed(12047);torch.manual_seed(12047);core=Flat(a.assets,workers=1,cpu_threads=1,seed=12047,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        result=prior.run(core,torch,a.checkpoint,'isolated-cortex-pa',a.out.with_suffix('.journal.json'),runtime)
        assert result['pin']==OLD_PIN and result['global_cortical_W_exact'] and result['independent_B_baseline']==5
        obj=dict(scope='exposed P389 local sparse credit replay, not independent HKB storage or acquisition',runtime=runtime,qualification_sha=sha(a.qualification),prior_script_sha=PRIOR_SHA,bank_sha=BANK_SHA,gate_sha=GATE_SHA,seed=12047,result=result)
        a.out.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
