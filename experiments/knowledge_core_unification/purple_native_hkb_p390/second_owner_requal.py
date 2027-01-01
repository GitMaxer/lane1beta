"""Private-manifest verified read-only second exposed native owner replay."""
import argparse,hashlib,json,random
from pathlib import Path
import numpy as np
from .exposed_requal import SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

HISTORICAL=('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
SEED=11867

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser()
    for arg in ('assets','checkpoint','manifest','root','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--arm',choices=('historical','current-fallback'),required=True)
    p.add_argument('--historical-receipt',type=Path)
    a=p.parse_args()
    runtime=runtime_package_sha256(a.root);required=HISTORICAL if a.arm=='historical' else SOURCE
    assert runtime==required and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    manifest=json.loads(a.manifest.read_text())
    assert manifest['repository']=='GitMaxer/lane1beta' and manifest['branch']=='multidimensional-purple' and manifest['bpe']==ASSETS
    entry=[e for e in manifest['files'] if e['name']==a.checkpoint.name]
    assert len(entry)==1
    assert entry[0]['metadata']['kind']=='historical behavioral requalification' and entry[0]['metadata']['runtime']==HISTORICAL[0]
    assert entry[0]['bytes']==a.checkpoint.stat().st_size and sha(a.checkpoint)==entry[0]['sha256']
    for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
    hist=None
    if a.arm=='current-fallback':
        assert a.historical_receipt is not None
        hist=json.loads(a.historical_receipt.read_text());assert hist['seed']==SEED and hist['exact_state'] and hist['runtime']==list(HISTORICAL) and hist['archive_manifest_verified'] and hist['scores']['old']==6
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        # Only the SHA-verified, self-generated private archive member in manifest.
        obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        owner_pin=obj['pin'];assert obj['seed']==SEED and data_sha256(obj['state'])==owner_pin
        if hist:assert hist['owner_pin']==owner_pin
        core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
        pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
        loaded=pin();baseW=data_sha256(core.spiking_language_loop.w_projector)
        report=dict(scope='distinct historically exposed seed, second-owner source migration diagnostic only',arm=a.arm,seed=SEED,runtime=runtime,owner_pin=owner_pin,loaded_pin=loaded,exact_state=loaded==owner_pin,archive_manifest_verified=True,physical_ticks=0,qualification=False)
        if loaded!=owner_pin:
            report['refusal']='state_migration_changed_exact_pin';saved_json(a.out,report);return
        groups={}
        for name,cases in [('old',OLD+OLD_HELD),('monitor',A),('confirmation',B)]:
            groups[name]=test_rows(core,cases,torch)
            assert pin()==loaded and data_sha256(core.spiking_language_loop.w_projector)==baseW
            report['physical_ticks']+=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in groups[name])
            print(name,sum(r['free_correct'] for r in groups[name]),flush=True)
        scores={g:sum(r['free_correct'] for r in rows) for g,rows in groups.items()}
        report.update(groups=groups,scores=scores,qualification=scores['old']==6 and scores['monitor']==6,global_readout_W=baseW,global_W_exact=True)
        saved_json(a.out,report)
    finally:core.close()
if __name__=='__main__':main()
