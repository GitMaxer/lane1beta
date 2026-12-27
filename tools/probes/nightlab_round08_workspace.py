"""Observe actual missing FEP evidence; compare workspace receipt isolation A/B.

No training rule, state admission, missing-value substitution or physiology
changes. This standalone CPU tiny-Flat probe records actual per-zone facts.
"""
import ast
import json
import math
import random
import subprocess
import typing
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from test_nightlab_round08_workspace import configured
from ziwago.consciousness.workspace import GlobalWorkspace,GWOut
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.integrated import IntegratedOrganism

BASELINE="b8313049d89285f1c2289bab0896d6671bea8397"


def old_method(filename,classname,name,**globals_):
    source=subprocess.check_output(
        ["git","-C",str(Path(__file__).resolve().parents[2]),"show",
         BASELINE+":"+filename],text=True)
    cls=next(n for n in ast.parse(source).body
             if isinstance(n,ast.ClassDef) and n.name==classname)
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    ns=dict(vars(typing),torch=torch,math=math,**globals_)
    exec(compile(ast.Module(body=[method],type_ignores=[]),"exact-baseline-method","exec"),ns)
    return ns[name]


def digest(value):
    return data_sha256(export_runtime_tree(value))


def arm(c, stimulate):
    records=[]
    for cue in stimulate:
        output=c.life.present(c,cue)
        life=c.life
        meta=c.son_column.organism_reflection["meta"]
        active=output.active_expert_ids
        rec={"tick":c.chemistry.tick,"active":list(active),
             "somatic_observed":[bool(c.moe_cortex.columns[i].dendrite.last_somatic_fep_error_available) for i in active],
             "apical_observed":[bool(c.moe_cortex.columns[i].dendrite.last_apical_fep_error_available) for i in active],
             "reported_somatic":output.mean_somatic_fep_error,
             "reported_apical":output.mean_apical_fep_error,
             "meta_actual_error":life.previous_error,
             "meta_history_last":c.son_column.meta_head.err_hist[-1],
             "confidence":meta.confidence,"surprise":meta.surprise,
             "priority_pending":life._meta_replay_priority_pending,
             "zone_prediction_residual":[float(output.zone_prediction_error[i]) for i in active],
             "workspace_receipt":digest(c.son_column.organism_reflection["gw"]),
             "public_workspace_telemetry":digest(life.telemetry(c)["global_workspace"])}
        if c.learning_enabled:
            life.record_credit(c,cue,output,loss=.25)
            item=life.replay[-1]
            rec["credited_meta_priority"]=item["meta_replay_priority"]
        records.append(rec)
    return records,data_sha256(c.export_runtime_state())


def run():
    old_compete=old_method("ziwago/consciousness/workspace.py","GlobalWorkspace","compete",GWOut=GWOut)
    old_telemetry=old_method("ziwago/organism/integrated.py","IntegratedOrganism","telemetry",asdict=asdict)
    rows=[]
    for seed in (73,941):
        for mode in ("frozen", "training", "credit_without_tree_learning"):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            c=configured(seed)
            c.learning_enabled=mode!="frozen"
            c.life.training_active=mode=="training"
            rng=torch.Generator().manual_seed(seed)
            cues=[torch.randn(64,generator=rng) for _ in range(4)]
            anchor=c.export_runtime_state()
            anchor_sha=data_sha256(anchor)
            with patch.object(GlobalWorkspace,"compete",old_compete), patch.object(IntegratedOrganism,"telemetry",old_telemetry):
                old,old_state=arm(c,cues)
            c.load_runtime_state(anchor,remove_missing_attributes=True)
            assert data_sha256(c.export_runtime_state())==anchor_sha
            new,new_state=arm(c,cues)
            assert old==new and old_state==new_state,(seed,mode,old,new,old_state,new_state)
            for rec in new:
                expected_observed=mode=="training"
                assert all(x == expected_observed for x in rec["somatic_observed"]+rec["apical_observed"])
                if mode!="training":
                    assert rec["meta_actual_error"]==rec["meta_history_last"]==0.0
            assert new[1]["zone_prediction_residual"]==[1.0,1.0]
            if mode=="training":
                assert new[1]["meta_actual_error"]==1.0
            if mode!="frozen":
                assert new[0]["credited_meta_priority"]==0.0
                for prior,current in zip(new,new[1:]):
                    assert current["credited_meta_priority"]==prior["priority_pending"]
            rows.append(dict(seed=seed,mode=mode,anchor=anchor_sha,
                             full_state=new_state,records=new))
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(),sort_keys=True))
