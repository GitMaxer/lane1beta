"""Naturally admitted tagged replay workload, reduced host, synthetic sensory cues.
No direct chemistry writes. record_credit uses measured prediction loss, not an
assertion of external reward or evidence of learned language. Paired seeds.
"""
from pathlib import Path
import sys,json,hashlib
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'tests'))
from test_scco_integration import reduced
from run_integration_06 import MODES

def run(mode):
    torch.set_num_threads(1)
    seed=2017;c=reduced(seed,3,64);MODES['center_fast_gain'].apply_fresh(c)
    c.learning_enabled=True;c.life.learning_enabled=True;c.life.training_active=False
    # Deterministic sensory stream with no training gate. Queue 12 real cues
    # and measured current-token diagnostic losses; no manual tag injection.
    g=torch.Generator().manual_seed(seed+7);cue=torch.zeros(64)
    history=[]
    for i in range(1200):
        if i%12==0:cue=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0)
        out=c.life.tick(c,cue)
        if i>=1056 and i%12==11:
            loss=float(out.mean_apical_fep_error+out.mean_somatic_fep_error)
            c.life.record_credit(c,cue,out,loss);history.append(loss)
    assert len(c.life.replay)==12
    before=dict(tick=c.chemistry.tick,atp=float(c.chemistry.zone_atp.mean()),ado=float(c.chemistry.zone_ado.mean()),queue=len(c.life.replay),losses=history)
    c.scco_metabolic_mode=mode;c.chemistry.request_sleep();samples=[];events=[];last=0
    for i in range(6000):
        chem=c.chemistry;old_release=float((chem.zone_atp/(1+(chem.zone_ado/.35)**2)).min());out=c.life.tick(c,torch.zeros(64));
        rel=chem.zone_atp/(1+(chem.zone_ado/.35)**2);eff=chem.zone_load+chem.physiology_cfg.calcium_load_gain*chem.last_inputs['calcium_load_signal'];
        sample=dict(tick=int(chem.tick),phase=chem.phase,min_release=float(rel.min()),max_load=float(eff.max()),mean_load=float(eff.mean()),atp=float(chem.zone_atp.mean()),ado=float(chem.zone_ado.mean()),queue=len(c.life.replay),replay_events=c.life.replay_events)
        samples.append(sample)
        if c.life.replay_events!=last:
            assert c.life.replay_events==last+1 and sample['min_release']>=.65 and sample['max_load']<=.35
            assert all(col._mod_ctx.get('scco_ca_scale',1.)==1. for col in c.moe_cortex.columns)
            events.append(sample);last=c.life.replay_events
        if (i+1)%500==0 or chem.phase=='awake':print(mode,i+1,sample,flush=True)
        if chem.phase=='awake':break
    return dict(mode=mode,seed=seed,before=before,after=samples[-1],rest_ticks=len(samples),events=events,replay_synapses=c.life.replay_synapses,transitions=c.chemistry.phase_events,mean_effective_load=float(np.mean([x['mean_load'] for x in samples])),samples=samples)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as p:r=list(p.map(run,['phase','calcium']))
    (ROOT/'results/tagged_13.json').write_text(json.dumps({'runs':r,'note':'Synthetic sensory stream; losses are actual measured apical+somatic error, not external task reward. No intentional synapse tagging or host training; admission is not evidence of useful transfer.'},indent=2,allow_nan=False))
