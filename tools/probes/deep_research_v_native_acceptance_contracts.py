#!/usr/bin/env python3
"""Actual native kernel immutability and fresh diagnostic fixture initialization.

No native core mutation, no missing historical runner reconstruction; explicitly
do not treat a fresh in-memory fixture as a persisted checkpoint migration.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np,random
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from ziwago.core.synapse import GenesisSynapse,USSynapseCfg
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.native_acceptance_contracts import explicit_keyword_contract
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.integrated import IntegratedOrganism
from test_v19_spiking_language import tiny_core
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
def kernel():
    out=[];g=torch.Generator().manual_seed(5491)
    for pre,post in ((257,32),(1024,64)):
        # Two independent owner objects; canonical branch geometry is shared
        # but inspection writes must not alter private native state/drive.
        a=GenesisSynapse(pre,post,USSynapseCfg(),seed=5491);b=GenesisSynapse(pre,post,USSynapseCfg(),seed=5497)
        x=torch.rand(post,pre,generator=g);expected=a.branch_kernel.clone();base=a._cooperative_drive(x)
        torch.testing.assert_close(base,x@expected,rtol=1e-6,atol=1e-7)
        before=data_sha256(export_runtime_tree(a));other=data_sha256(export_runtime_tree(b))
        tests=[]
        for kind in ("in_place","numpy","data"):
            v=a.branch_kernel
            if kind=="in_place":v[0,-1]=.9
            elif kind=="numpy":v.numpy()[0,-1]=.2
            else:v.data[0,-1]=.1
            if not torch.equal(a._cooperative_drive(x),base) or not torch.equal(a.branch_kernel,expected) or not torch.equal(b.branch_kernel,expected):raise RuntimeError("actual diagnostic write changed private native geometry")
            if data_sha256(export_runtime_tree(a))!=before or data_sha256(export_runtime_tree(b))!=other:raise RuntimeError("diagnostic write changed native owner")
            tests.append(kind)
        a.branch_kernel=expected.clone()
        try:a.branch_kernel=torch.zeros_like(expected)
        except ValueError:pass
        else:raise RuntimeError("noncanonical legacy branch kernel accepted")
        state=export_runtime_tree(a);r=GenesisSynapse(pre,post,USSynapseCfg(),seed=5491);load_runtime_tree(r,state,_reuse_current_tensors=True,_remove_missing_attributes=True)
        if data_sha256(export_runtime_tree(r))!=before or not torch.equal(r._cooperative_drive(x),base):raise RuntimeError("actual shared geometry reload")
        out.append(dict(pre=pre,post=post,snapshot_writes_refused_semantically=tests,noncanonical_assignment_refused=True,canonical_assignment_accepted=True,native_full_state_exact=True,dense_comparator_max_abs=float((base-x@expected).abs().max()),owner_scope="isolated fixture; no real source clock"))
    return out
def fresh_fixture():
    seed=20261206;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=tiny_core()
    try:
        # Legacy fixture bypasses __init__, not a user checkpoint. Confirm
        # missing reference fails closed; initialize only this new fixture's
        # original current raw chemistry BEFORE training, as constructor does.
        # After the fixture is aligned, explicitly remove only its fresh
        # disposable reference to reproduce the fail-closed negative.
        if getattr(core,"_neuromod_reference",None) is not None:del core._neuromod_reference
        try:core.neuromodulatory_gains()
        except RuntimeError as exc:missing=str(exc)
        else:raise RuntimeError("missing reference accepted")
        raw=dict(core._raw_neuromod_gains());core._neuromod_reference=raw.copy()
        ref=core.neuromodulatory_gains();initial=bool(all(q in (0.,1.) for q in ref.values()))
        if not initial:raise RuntimeError("fixture initial neutral reference")
        t=core.chemistry.tick
        stats=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair("diagnostic-fixture",[1,3],[1,2,3,4,5,6,7],2.5)])
        ticks=core.chemistry.tick-t
        with patch.object(IntegratedOrganism,"dwell_refractory_continuation_enabled",True):
            result=core.pure_neural_generate_response("What sensory signals?",max_tokens=8,use_ngrams=False,enable_multi_hop=False,enable_active_inference=False,enable_episode_chain=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1)
        if not result["mesh_recovery"]["enabled"] or any("continuation_ticks" in row.get("adaptive_dwell",{}) for row in result.get("token_evidence_trace",[])):raise RuntimeError("legacy recovery and new continuation stacked")
        return dict(missing_reference_refused=missing,only_fresh_fixture_initialized=True,initial_neutral_reference=initial,actual_training_ticks=ticks,actual_token_updates=stats.get("spiking_token_updates"),actual_legacy_recovery_enabled=True,continuation_not_stacked=True,actual_generation_ticks=result.get("physical_ticks"),teacher_fixture_only=True)
    finally:
        if hasattr(core,"close"):core.close()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--kernel-only",action="store_true");a=q.parse_args();torch.set_num_threads(1)
    report=dict(native_vote_ancestry=explicit_keyword_contract(ZiwagoPureSynapticDialogueOrganismV14._episodic_language_votes,("capture_vote_ancestry",)),kernel=kernel(),release_permitted=False)
    if not a.kernel_only:
        try:report["fresh_fixture"]=fresh_fixture()
        except Exception as exc:report["fresh_fixture"]=dict(terminal_failure=type(exc).__name__+": "+str(exc),execution_permitted=False)
    a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print(report,flush=True)
if __name__=="__main__":main()
