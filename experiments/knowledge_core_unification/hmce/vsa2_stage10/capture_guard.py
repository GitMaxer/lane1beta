"""Bounded real-owner compound credit integrity fixture, not semantic training.

Uses the current exact checkout and hash-checked GPT-2 assets in a disposable
2x128 Flat. Only 9-tick exposures, no checkpoint or default changes.
"""
from __future__ import annotations
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage7.physical import readonly
from ..vsa2_stage8.event_credit import scope as capture
from .paths import paths,learn

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def run(seed,*,phase='all'):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    need(all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items()),'BPE asset mismatch')
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        readonly(c);torch.manual_seed(seed)
        pin=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
        x=c.compute_stimulus_vec64(c.encode_text('What is the reported charge?'));y=c.compute_stimulus_vec64(c.encode_text('Please explain the other charge.'))
        # Keep injected-failure exposure independent of an earlier successful
        # credit mutation when both diagnostics are requested in one CLI run.
        anchor=c.export_runtime_state();anchor_pin=pin();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        def show():
            with paths(c,'stock',authorize_commit=True) as ps:
                with capture(c,'stock',authorize_commit=True) as es:
                    for i in range(9):c._single_tick_cortical_step(x if i<3 else y,hippocampal_learning_override=False)
            need(len(ps)==len(es)==9,'complete exposure')
            return ps,es
        out={'seed':seed,'runtime':runtime_package_sha256(ROOT),'scope':'disposable compound learning guard only','execution_permitted':False}
        if phase in ('basic','all'):
            ps,es=show();eligible=sum(r['eligible'] for r in ps);need(eligible>0,'nonempty recurrent evidence')
            def refused(fn,needle):
                try:fn()
                except ValueError as ex:need(needle in str(ex),'unexpected refusal');return
                raise RuntimeError('invalid capture accepted')
            refused(lambda:learn(c,list(ps),dendrite_events=es),'issued owner-local')
            initial=pin();r=learn(c,ps,dendrite_events=es);need(pin()!=initial and r['updates'] and len(r['dendritic_credit'])>0,'real compound updates required')
            refused(lambda:learn(c,ps,dendrite_events=es),'issued owner-local')
            ps,es=show();ps[0]['credit'][0]+=1.;before=pin()
            refused(lambda:learn(c,ps,dendrite_events=es),'altered path capture');need(pin()==before,'tamper refusal mutated owner')
            out['basic']={'physical_ticks':18,'eligible_ticks':eligible,'learning':r,'copy_refused':True,'replay_refused':True,'tamper_refused':True,'owner_exact_after_refusal':True}
        if phase in ('rollback','all'):
            if phase=='all':
                c.load_runtime_state(anchor,remove_missing_attributes=True,_transactional=False)
                torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
                need(pin()==anchor_pin,'fresh fault injection owner rollback')
            ps,es=show();need(any(r['eligible'] and bool(r['eligibility'].any()) and bool(r['credit'].any()) for r in ps),'real recurrent update needed')
            before=pin();original=CorticalSynapticMesh.learn;called=[]
            def fail_after(owner,*a,**kw):
                gain=original(owner,*a,**kw);called.append(float(gain));raise RuntimeError('injected failure after actual recurrent learn')
            try:
                CorticalSynapticMesh.learn=fail_after
                try:learn(c,ps,dendrite_events=es)
                except RuntimeError as ex:need(str(ex)=='injected failure after actual recurrent learn','unexpected failure, compound rollback unverified')
                else:raise RuntimeError('fault injection not reached')
            finally:CorticalSynapticMesh.learn=original
            need(called and called[0]>0 and pin()==before,'full compound rollback mismatch')
            try:learn(c,ps,dendrite_events=es)
            except ValueError as ex:need('issued owner-local' in str(ex),'unexpected retry status')
            else:raise RuntimeError('failed consumed lease replayed')
            out['rollback']={'physical_ticks':9,'actual_native_gain_before_injected_failure':called[0],'exact_owner_rollback':True,'failed_receipt_consumed':True}
        return out
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=8311);p.add_argument('--phase',choices=('all','basic','rollback'),default='all');a=p.parse_args()
    r=run(a.seed,phase=a.phase);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(r,flush=True)
if __name__=='__main__':main()
