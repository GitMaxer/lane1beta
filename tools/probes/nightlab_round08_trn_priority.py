"""Reproduce TRN relative-priority boundary on actual reduced native Flat.

Compare pinned old TRN.step and current TRN.step on the same runtime source
and seed. This is a physical relay admission witness, not a language score
or full organism invariance to all AST amplitude changes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch

from test_scco_integration import reduced
from ziwago.thalamus.trn import TRN
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):return data_sha256(export_runtime_tree(owner))


def pinned_method(path):
    spec=importlib.util.spec_from_file_location('round08_baseline_trn',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.TRN.step


def receipt(c,out):
    frame=out.zone_event_frames[0]
    return dict(tick=c.chemistry.tick,frame_tick=frame.tick_id,
                native_state_sha=data_sha256(c.export_runtime_state()),
                trn_state_sha=digest(c.life.trn),fo_state_sha=digest(c.life.fo),
                gate_head=c.life.trn.gate[:4].tolist(),
                gate_sha=data_sha256(c.life.trn.gate),
                zero_gate_sectors=int(torch.count_nonzero(c.life.trn.gate==0.)),
                fo_gate_owner_matches=c.life.fo._gate is c.life.trn.gate,
                fo_gate_sha=data_sha256(c.life.fo._gate),
                relay_norm=c.life.last_relay_norm,
                active=out.active_expert_ids,router_weights=out.gating_weights.tolist(),
                afferents=[dict(zone=z,head=c.moe_cortex.columns[z]._last_x_ff[0,:4].tolist(),
                                sha=data_sha256(c.moe_cortex.columns[z]._last_x_ff),
                                zero_sectors=int(torch.count_nonzero(c.moe_cortex.columns[z]._last_x_ff==0.)))
                           for z in out.active_expert_ids],
                spike_sha=data_sha256(frame.spikes_by_zone),mesh_sha=data_sha256(frame.mesh_activity))


def witness(method,mode):
    with patch.object(TRN,'step',method):
        c=reduced(seed=314,zones=3,width=32)
        c.learning_enabled=False;c.life.training_active=False
        p=torch.tensor([0.,.5,1.,.25]).repeat(16)
        if mode=='tiny':p*=2.**-30
        if mode=='zero':p.zero_()
        c.life.ast_priority=p
        out=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
        return receipt(c,out)


def schedule(method,seed,zones,width):
    """Ordinary owner state parity with varied valid profiles and phases."""
    with patch.object(TRN,'step',method):
        c=reduced(seed=seed,zones=zones,width=width)
        c.learning_enabled=True;c.life.training_active=False
        rng=torch.Generator().manual_seed(seed+500)
        rows=[]
        for i in range(12):
            if i==4:c.life.training_active=True
            if i==8:c.chemistry.request_sleep()
            if i%4==1:c.life.ast_priority=torch.linspace(0,1,64)
            if i%4==2:c.life.ast_priority=torch.zeros(64)
            if i%4==3:c.life.ast_priority=torch.full((64,),.25)
            out=c.life.tick(c,torch.randn(64,generator=rng),
                            route_lock_ids=[i%zones,(i+1)%zones])
            rows.append(receipt(c,out))
        return rows


def owner_scale_parity():
    rows=[]
    p=torch.tensor([0.,.25,.5,1.],dtype=torch.float32)
    for exponent in (-28,-30,-70,-100,-126,-147):
        q=p*2.**exponent
        if not torch.equal(q/q.max(),p):
            rows.append(dict(exponent=exponent,status='not_representable'));continue
        a,b=TRN(4),TRN(4);ticks=[]
        for i in range(12):
            l6=torch.tensor([.1,.2,.3,.4])*(i+1)/12.
            sensory=torch.tensor([.8,.7,.5,.4])*(12-i)/12.
            x=a.step(l6,p,sensory_drive=sensory,vigilance=.5)
            y=b.step(l6,q,sensory_drive=sensory,vigilance=.5)
            ticks.append(dict(tick=i+1,unit_sha=digest(a),scaled_sha=digest(b),
                              exact_gate=torch.equal(x,y),zero_sector=float(y[0])==0.))
        rows.append(dict(exponent=exponent,peak=float(q.max()),ticks=ticks))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-source',required=True)
    opt=parser.parse_args()
    patched=TRN.step;old=pinned_method(opt.baseline_source)
    legacy={mode:witness(old,mode) for mode in ('unit','tiny','zero')}
    current={mode:witness(patched,mode) for mode in ('unit','tiny','zero')}
    if legacy['unit']!=current['unit'] or legacy['zero']!=current['zero']:
        raise RuntimeError('Ordinary or zero native witness changed')
    if legacy['tiny']!=legacy['zero']:
        raise RuntimeError('Pinned defect witness did not reproduce')
    for key in ('gate_sha','trn_state_sha','fo_state_sha','fo_gate_sha','relay_norm','afferents'):
        # The same routed set and same true relay for constant physical inputs,
        # not necessarily equal downstream expert weights (separate AST branch).
        if key=='afferents':
            aa=sorted(current['unit'][key],key=lambda x:x['zone'])
            bb=sorted(current['tiny'][key],key=lambda x:x['zone'])
        else:aa,bb=current['unit'][key],current['tiny'][key]
        if aa!=bb:raise RuntimeError('Patched TRN seam differs under exact scale')
    parity=[]
    for zones,width in [(2,32),(3,64),(4,32),(5,64),(8,32)]:
        for seed in [11,314]:
            a=schedule(old,seed,zones,width);b=schedule(patched,seed,zones,width)
            if a!=b:raise RuntimeError('Ordinary native state/event parity failed')
            parity.append(dict(zones=zones,width=width,seed=seed,exact=True,ticks=b))
    scaled=owner_scale_parity()
    if any(not t['exact_gate'] or t['unit_sha']!=t['scaled_sha'] or not t['zero_sector']
           for row in scaled for t in row.get('ticks',[])):
        raise RuntimeError('Scaled relative TRN state parity failed')
    print(json.dumps(dict(baseline_source_sha=hashlib.sha256(Path(opt.baseline_source).read_bytes()).hexdigest(),
                          device='cpu',torch=torch.__version__,legacy=legacy,patched=current,
                          ordinary_native_parity=parity,owner_scale_parity=scaled,
                          limits=['TRN relative priority only','separate absolute AST router bias unchanged',
                                  'no G3 or GPU validation']),indent=2,allow_nan=False))

if __name__=='__main__':main()
