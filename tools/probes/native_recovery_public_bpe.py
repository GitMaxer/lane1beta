"""Actual public-BPE bounded recovery observation, no language-fit claim."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,default=71)
    a=p.parse_args();torch.set_num_threads(1);reports=[]
    for zones,width in ((2,128),(4,256)):
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,
              cortical_shape=(zones,width),speech_representation='coincidence',collect_telemetry=False)
        try:
            words=('green','yellow','orange','purple');ids=[core.encode_text(w) for w in words]
            assert all(len(x)==1 for x in ids)
            ids=[x[0] for x in ids]+[core.eos_token_id];core.spiking_language_loop.ensure_tokens(ids)
            core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
            core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
            cases=[GenerationCase(f'p{i}',f'public{i}',f'The cloth is {color}. Name its color.',(color,)) for i,color in enumerate(words)]
            digest=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
            before=digest();report=run_native_generation_probe(core,cases,max_tokens=2,mesh_recovery_extra_windows=1,
                release_adaptation=True,max_physical_ticks=128,max_seconds=60.)
            assert before==digest();reports.append(dict(shape=[zones,width],full_window=core.life.cfg.language_full_window,
                tokenizer_sha256=core.tokenizer_sha256,input_vocab=len(core._id_to_token_raw),output_vocab=len(ids),restore_exact=True,
                actual_frames=sum(len(r['physical_observation']['physical_frame_ticks']) for case in report['rows'] for r in case['raw_decisions']),
                decoder_visible_frames=sum(len(r['physical_observation']['frame_ticks']) for case in report['rows'] for r in case['raw_decisions']),
                recovery_windows=sum(case['declared_recovery']['extra_windows_used'] for case in report['rows']),report=report))
        finally:core.close()
    print(json.dumps(dict(scope='disposable CPU public BPE, five output candidates, no fit or new runtime physiology',
                          runtime_source_sha256=runtime_source_sha256(),seed=a.seed,reports=reports),indent=2))

if __name__=='__main__':main()
