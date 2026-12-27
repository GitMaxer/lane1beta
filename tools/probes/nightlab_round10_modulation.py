"""Actual signed DA and phase receipt chronology; exact same-owner A/B.

No source or durable learning policy change. The source of a reward impulse,
its transient limbic/hippocampal actuation and the subsequent raw owner
are separate evidence, not automatically interchangeable.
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

from test_v19_spiking_language import tiny_core
import ziwago.organism.integrated as integrated
import ziwago.organism.physiology as physiology
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256

BASELINE="801dbae4789897b401818626866c82b080418c0c"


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


def configured(enabled,case):
    random.seed(73); np.random.seed(73); torch.manual_seed(73)
    c=tiny_core()
    c.enable_integrated_organism(config=integrated.IntegrationConfig(
        ticks_per_token=4,dual_hippocampus_enabled=True))
    c.chemistry_actuation_enabled=enabled
    c.life.training_active=True
    if case=="positive":
        c.chemistry.reward(1.)
    elif case=="negative":
        c.chemistry.reward(-1.)
    else:
        c.chemistry.reward(-1.)
        c.chemistry.request_sleep()
        c.chemistry.phase_elapsed_ms=c.chemistry.physiology_cfg.nrem_min_ms-.25
    return c


def arm(c,cues):
    records=[]
    for cue in cues:
        pre_bundle=c.chemistry.bundle()
        pre_budget=c.life.allocate_dwell_budget(c,.65)
        out=c.life.tick(c,cue,route_lock_ids=[0,1])
        frame=out.zone_event_frames[0]
        chem=frame.chemistry
        raw=c.chemistry.s.da_phasic
        valence=c.life._last_limbic.valence
        novelty=c.life._last_hippo.hippo.vta_da_burst
        expected=(raw+c.life.cfg.limbic_da_valence_gain*valence
                  +c.life.cfg.hippo_novelty_da_gain*novelty
                  if c.chemistry_actuation_enabled else 0.)
        contexts=[float(c.moe_cortex.columns[i]._mod_ctx["da_phasic"]) for i in out.active_expert_ids]
        actual=c.life.last_tick["da_phasic"]
        assert actual==expected==chem.global_state["da_phasic"]
        assert all(v==actual for v in contexts)
        assert chem.tick_id==frame.tick_id==c.chemistry.tick
        assert chem.phase==c.chemistry.phase
        assert pre_budget["da_phasic"]==(pre_bundle["da_phasic"] if c.chemistry_actuation_enabled else 0.)
        # Raw phase gate and actual actuation permission are distinct. Neither
        # a nonzero global scalar nor an active route alone proves teaching.
        row=dict(tick=c.chemistry.tick,pre_phase=pre_bundle["phase"],phase=chem.phase,
                 pre_reward_raw_da_phasic=pre_bundle["da_phasic"],
                 pre_dwell_da_phasic=pre_budget["da_phasic"],
                 post_raw_da_phasic=raw,limbic_valence=valence,hippo_vta_burst=novelty,
                 actual_frame_da_phasic=actual,active_zone_context_da=contexts,
                 fresh_post_bundle_da_phasic=c.modulator_bundle()["da_phasic"],
                 raw_applied_post_gates=[c.life.last_tick[k] for k in (
                     "raw_plasticity_gate","applied_plasticity_gate","post_tick_global_plasticity_gate","post_tick_effective_plasticity_gate")],
                 zone_permission=c.life.last_tick["zone_learning_enabled"],
                 observed_somatic=[col.dendrite.last_somatic_fep_error_available for col in c.moe_cortex.columns],
                 phase_receipts=c.life.telemetry(c)["phase_events"],
                 telemetry_receipt=data_sha256(c.life.telemetry(c)),
                 physical_output=data_sha256(export_runtime_tree(out)),
                 raw_state=data_sha256(c.export_runtime_state()))
        records.append(row)
    return records


def run():
    old_p=old_methods(physiology,physiology.OrganismPhysiology,"ziwago/organism/physiology.py",
                     ("bundle","_validate_owned_state","telemetry"))
    old_i=old_methods(integrated,integrated.IntegratedOrganism,"ziwago/organism/integrated.py",
                     ("allocate_dwell_budget","modulator_bundle","telemetry"))
    result=[]
    for enabled in (True,False):
        for case in ("positive","negative","boundary"):
            c=configured(enabled,case)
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
            assert old==new,(enabled,case,old,new)
            result.append(dict(actuation=enabled,case=case,anchor=anchor_sha,
                               raw_exact_A_B=True,records=new))
    return result


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True))
