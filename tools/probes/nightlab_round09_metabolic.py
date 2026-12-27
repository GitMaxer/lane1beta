"""Read-only ATP admission parity and valid ATP heterogeneity controls.

Same-owner paired native physical paths. No mining of actual checkpoints.
"""
import ast
import json
import random
import subprocess
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch

from test_nightlab_round09_metabolic_admission import configured
import ziwago.organism.integrated as integrated
import ziwago.organism.physiology as physiology
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

BASELINE="6a96b858cf2ecc0ca84bc3a9ee229e640f9ae02f"


def old_methods(module,cls,filename,names):
    source=subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"show",
         BASELINE+":"+filename],text=True)
    klass=next(n for n in ast.parse(source).body
               if isinstance(n,ast.ClassDef) and n.name==cls.__name__)
    ns=dict(vars(module))
    for node in klass.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),"exact-baseline-method","exec"),ns)
    return {name:ns[name] for name in names}


def arm(c,cues):
    rows=[]
    for cue in cues:
        pre=(c.chemistry.bundle(),c.chemistry.f_mod(energy_ok=.7),
             c.life.allocate_dwell_budget(c,.65),c._language_learning_gain())
        out=c.life.tick(c,cue,route_lock_ids=[0,1])
        row=dict(tick=c.chemistry.tick,pre=data_sha256(pre),
                 raw_applied_post_gates=[c.life.last_tick[k] for k in (
                     "raw_plasticity_gate","applied_plasticity_gate","post_tick_global_plasticity_gate","post_tick_effective_plasticity_gate")],
                 zone_atp=c.chemistry.zone_atp.tolist(),
                 zone_math=c.life.last_tick["zone_f_mod"],
                 zone_admission=c.life.last_tick["zone_learning_enabled"],
                 observed_somatic=[col.dendrite.last_somatic_fep_error_available for col in c.moe_cortex.columns],
                 physical_output=data_sha256(export_runtime_tree(out)),
                 state=data_sha256(c.export_runtime_state()))
        rows.append(row)
    return rows


def run():
    old_p=old_methods(physiology,physiology.OrganismPhysiology,"ziwago/organism/physiology.py",
                     ("f_mod","bundle","_validate_owned_state"))
    old_i=old_methods(integrated,integrated.IntegratedOrganism,"ziwago/organism/integrated.py",
                     ("allocate_dwell_budget","modulator_bundle"))
    result=[]
    for enabled in (True,False):
        for atp in ([1.,1.],[.1,1.],[.05,.05]):
            random.seed(73); np.random.seed(73); torch.manual_seed(73)
            c=configured(enabled)
            c.chemistry.zone_atp[:]=torch.tensor(atp,dtype=torch.float64)
            c.life.training_active=True
            rng=torch.Generator().manual_seed(941)
            cues=[torch.randn(64,generator=rng)*.2 for _ in range(3)]
            anchor=c.export_runtime_state()
            anchor_sha=data_sha256(anchor)
            with ExitStack() as stack:
                for cls,methods in ((physiology.OrganismPhysiology,old_p),(integrated.IntegratedOrganism,old_i)):
                    for name,method in methods.items():
                        stack.enter_context(patch.object(cls,name,method))
                old=arm(c,cues)
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            assert data_sha256(c.export_runtime_state())==anchor_sha
            new=arm(c,cues)
            assert old==new,(enabled,atp,old,new)
            expected=([True,True] if atp==[1.,1.] else
                      [False,True] if atp==[.1,1.] else [False,False])
            for row in new:
                assert row["zone_admission"]==row["observed_somatic"]==expected,row
            result.append(dict(actuation=enabled,initial_atp=atp,anchor=anchor_sha,
                               raw_exact_A_B=True,records=new))
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True))
