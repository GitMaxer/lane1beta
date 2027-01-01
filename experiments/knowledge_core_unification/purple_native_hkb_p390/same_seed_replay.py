"""Exposed same-seed NEW STATE continuation diagnostic after raw-pin refusal.
Never treat matching outputs/receipts as exact prior physiology identity.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import random
import numpy as np
from . import continuation as panel
from .birth import CURRENT_COMMON
from ..purple_hmt_native_qualification_p367 import hmt3_requal as baseline
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEED=12607
CAPS=(0,1,2)

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--prior-b',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert runtime_package_sha256(a.root)==CURRENT_COMMON and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    prior=json.loads(a.prior.read_text());prior_b=json.loads(a.prior_b.read_text());assert prior['seed']==prior_b['seed']==SEED and prior['runtime']==list(CURRENT_COMMON) and prior['confirmation_sha']==sha256(a.prior_b.read_bytes()).hexdigest()
    assert prior['result']['final_pin']==panel.PIN and not prior['qualified']
    torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);c=Flat(a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        birth=baseline.run(c,torch,SEED,'exposed-new-state-reproduction');check={k:birth[k]==prior['result'][k] for k in ('initial','waves','evaluations','physical_ticks')};status=dict(scope='exposed same-seed new-state diagnostic after strict raw-pin refusal',source=SEED,runtime=CURRENT_COMMON,old_pin=prior['result']['final_pin'],new_pin=birth['final_pin'],exact_old_raw_state=birth['final_pin']==prior['result']['final_pin'],matched_birth=check,birth_reproduction=birth)
        if not all(check.values()):status['refusal']='birth_receipt_mismatch';saved_json(a.out,status);return
        panel.PIN=birth['final_pin'];panel.SEED=SEED;panel.CAPS=CAPS;result=panel.run(c,torch)
        # Do not use prior B to select or change policy. Fixed observational
        # condition: cap0 must reproduce the published prior free rows exactly.
        groups={'old':prior['result']['evaluations'][-1]['groups']['old']+prior['result']['evaluations'][-1]['groups']['held'],'monitor':prior['monitor'],'confirmation':prior_b['rows']}
        cap0=[r for r in result['results'] if r['cap']==0];reference=[r for g in ('old','monitor','confirmation') for r in groups[g]]
        exact=[a['source']==b['source'] and a['expected']==b['target'] and a['actual']==b['free_ids'] and a['eos']==b['free_eos'] and a['finish']==b['finish'] and a['physical_ticks']==b['free_physical_ticks'] for a,b in zip(cap0,reference,strict=True)]
        status.update(panel=result,exact_prior_cap0_rows=exact,comparable_trajectory=all(exact),physical_ticks_including_birth=result['physical_ticks']+birth['physical_ticks'])
        saved_json(a.out,status)
    finally:c.close()
if __name__=='__main__':main()
