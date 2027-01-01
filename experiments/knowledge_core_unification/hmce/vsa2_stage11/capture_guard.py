"""Bounded exact HMT11 owner-local margin/branch transaction smoke."""
import json, random
import numpy as np
import torch
from pathlib import Path
from unittest.mock import patch
from .credit import margin_scope,commit_joint
from ..vsa2_stage8.event_credit import scope as capture
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage12.semantic import make
from ..vsa2_stage10.paths import _owner_pin
from ..vsa2_stage3.native_input import ROOT
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.cortex.moe_cortex import CorticalSynapticMesh

def run(seed=8311):
    c=make(seed)
    try:
        readonly(c);q=c.compute_stimulus_vec64(c.encode_text('The bird moves above the garden.'))
        base=c.export_runtime_state();basepin=_owner_pin(c);rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
        start=clock(c)
        def reset():
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            assert _owner_pin(c)==basepin and clock(c)==start
        def expose():
            with margin_scope(c,'stock',authorize_commit=True) as rows:
                with capture(c,'stock',authorize_commit=True) as events:
                    for _ in range(4):c._single_tick_cortical_step(q,hippocampal_learning_override=False)
            assert clock(c)==tuple(t+4 for t in start)
            return rows,events
        def refuse(fn):
            try:fn()
            except ValueError:return True
            return False
        rows,events=expose()
        pre=_owner_pin(c);copied=refuse(lambda:commit_joint(c,list(rows),events,(0,1,2,3,4,5,6)))
        assert copied and _owner_pin(c)==pre
        rec,local=commit_joint(c,rows,events,(0,1,2,3,4,5,6));after=_owner_pin(c)
        replay=refuse(lambda:commit_joint(c,rows,events,(0,)))
        assert replay and _owner_pin(c)==after
        reset();rows,events=expose();pre=_owner_pin(c)
        # Exact donor data mutated before consumption must not become credit.
        rows[0]['credit'][0]+=.001
        tamper=refuse(lambda:commit_joint(c,rows,events,(0,)))
        assert tamper and _owner_pin(c)==pre
        reset();rows,events=expose();pin=_owner_pin(c)
        # Force a fault after real selective dendritic proposal application.
        from . import credit
        original=credit._branch_apply
        called=[]
        def fault(*args,**kw):
            result=original(*args,**kw);called.extend(result);raise RuntimeError('injected after native branch proposal')
        try:
            with patch.object(credit,'_branch_apply',fault):commit_joint(c,rows,events,(0,1,2,3,4,5,6))
            raise AssertionError('fault missing')
        except RuntimeError as err:
            if str(err)!='injected after native branch proposal':raise
        rollback=_owner_pin(c)==pin;replay_fault=refuse(lambda:commit_joint(c,rows,events,(0,)))
        assert rollback and replay_fault
        reset()
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=12,copy_refused=copied,replay_refused=replay,tamper_refused=tamper,rollback_exact=rollback,failed_lease_consumed=replay_fault,recurrent=rec,branch_calls=len(local),branch_updates=sum(v['alpha_delta']+v['synapse_delta']>0 for v in local),fault_branch_calls=len(called),detail=local)
    finally:c.close()
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
