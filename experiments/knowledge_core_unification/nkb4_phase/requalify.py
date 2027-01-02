"""Independent fresh Y575 owner: exact capture only after original held-C gate.

Private checkpoint, no changes to source, solver or gate. Requalification is
legacy baseline only, not NKB4 acquisition and not independent HKB speech.
"""
import argparse,random,json
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y427.native_adapter import scoped
from experiments.knowledge_core_unification.yellow.y434.calibration import state_hash,clocks,rng_pin
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.memory.native_knowledge_core import Layout


def run(seed,assets,directory):
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/f'{seed}-qualified-runtime-local.pt'
    assert not checkpoint.exists()
    original_route=y575.route;original_count=y575.counted_observe;live={}
    @contextmanager
    def route(core,lex,session,receipts):
        live['session']=session
        with original_route(core,lex,session,receipts):yield
    def count(core,cases,fit,receipts,ledger):
        result=original_count(core,cases,fit,receipts,ledger)
        if ledger['name']=='held_C':
            _,ok,stats=y575.witnesses(core,result,cases)
            if ok:
                session=live['session'];proofs={n:carrier(session['memory'],y575.key(n),Layout())[1] for n in session['reserved']}
                state=dict(runtime=core.export_runtime_state(),torch_rng=torch.random.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),owner_sha=state_hash(core),rng_sha=rng_pin(),clock=clocks(core),projector_sha=y575.data_sha256(core.spiking_language_loop.w_projector),source_proofs=proofs)
                torch.save(state,checkpoint)
                (directory/'qualification.json').write_text(json.dumps(dict(seed=seed,complete=True,ticks=ledger['ticks'],cases=len(stats),checkpoint_created=True)))
                del state
        return result
    with scoped(y575,'route',route),scoped(y575,'counted_observe',count):y575.run(seed,assets,directory)
    assert checkpoint.is_file(),'native Y575 qualification refused; no replacement owner'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--directory',type=Path,required=True);p.add_argument('--seed',type=int,choices=(28461,28463),required=True);a=p.parse_args();run(a.seed,a.assets,a.directory)
