"""Read-only full-vocabulary HMT12 fallback requalification of exposed old P389 owner.
Not an independent new knowledge test or proof of native transfer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from .birth import CURRENT_COMMON
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

SOURCE=('d47b05ee0e471cc8ec1b75b83cd6e92988d8edb84f5d7fd4df0a8624a7c99288',255)
CHECKPOINT_SHA='606cad56a2e146b8ba4243ab1486dc4f0ce5855c6aa89cd6f726f7eb1fafc070'
OLD_PIN='aa2888ce55458913c6f8b403f7d7e0ab3f200b293831943c8bd9ab710c007801'

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runtime=runtime_package_sha256(a.root)
    if runtime!=SOURCE or Path(ziwago.__file__).resolve().parents[1]!=a.root.resolve():raise ValueError('wrong exact detached HMT12 fallback source')
    if sha(a.checkpoint)!=CHECKPOINT_SHA:raise ValueError('unexpected exposed checkpoint bytes')
    for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
    seed=12047;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        assert obj['seed']==seed and obj['pin']==OLD_PIN and data_sha256(obj['state'])==OLD_PIN
        core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
        pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        loaded=pin();baseW=data_sha256(core.spiking_language_loop.w_projector)
        report=dict(scope='exposed old owner source migration diagnostic only',seed=seed,runtime=runtime,old_state_pin=OLD_PIN,loaded_pin=loaded,exact_state=loaded==OLD_PIN,physical_ticks=0,qualification=False)
        if loaded!=OLD_PIN:
            report['refusal']='state_migration_changed_exact_pin';saved_json(a.out,report);return
        groups={}
        for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
            groups[name]=test_rows(core,cases,torch)
            if pin()!=loaded or data_sha256(core.spiking_language_loop.w_projector)!=baseW:raise RuntimeError('read-only exact rollback violated')
            report['physical_ticks']+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in groups[name]);print(name,sum(r['free_correct'] for r in groups[name]),flush=True)
        scores={g:sum(r['free_correct'] for r in rows) for g,rows in groups.items()}
        report.update(groups=groups,scores=scores,qualification=scores['old']==6 and scores['monitor']==6,global_readout_W=baseW,global_W_exact=True)
        saved_json(a.out,report)
    finally:core.close()

if __name__=='__main__':main()
