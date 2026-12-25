"""Contract tests with actual cortical/Mesh/SLL components and a small shell.

No native language-quality or physiological acceptance claim. This shell
provides explicit snapshot and token-table interfaces without GPT2 assets.
"""
from types import SimpleNamespace as NS
import copy
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex import full_flat_trainer as trainer
from ziwago.organism.native_slot_bundle import (
    export_native_bundle, make_native_bundle, make_native_ablation, run_native_ablation, HandoffError,
)
from ziwago.organism.trainer_handoff import data_sha256


class Shell:
    def __init__(self):
        self.seed=19
        self.tokenizer_sha256="b"*64
        self.chemistry=NS(tick=0)
        self.moe_cortex=SparselyGatedCorticalMoE(2,128,64,seed=19)
        self.spiking_language_loop=CoincidenceLanguageLoop(NS(n_in=64,n_columns=2,neurons_per_column=128))
        self.spiking_language_loop.ensure_tokens(list(range(8)))
        self.table=torch.randn(8,64,generator=torch.Generator().manual_seed(7))
        self.vsa_encoder=NS(project_token_to_cortex=lambda i:self.table[i])
        self.marker=torch.tensor([1.])
    def export_runtime_state(self,reuse_tensors=True,versions=None):
        def view(t):
            if versions is not None:
                versions[id(t)]=(t,t._version)
            return t
        cols=[{"attributes":{name:{"attributes":{"w_slow":view(getattr(c,name).w_slow)}}
                     for name in ("w_ff","w_fb","w_rec")}} for c in self.moe_cortex.columns]
        mesh=self.moe_cortex.synaptic_mesh
        return {"runtime_version":19,"tick":self.chemistry.tick,"marker":view(self.marker),
                "moe_cortex":{"state":{"attributes":{"columns":cols,
                "synaptic_mesh":{"attributes":{n:view(getattr(mesh,n)) for n in
                    ("zone_connection_weights","recurrent_connection_weights")}}}}},
                "spiking_language_loop":{"w_projector":view(self.spiking_language_loop.w_projector),
                                          "token_ids":list(self.spiking_language_loop.token_ids)}}

    def _apply_runtime_state_snapshot(self,before,remove_missing_attributes=True):
        # The real transaction restores tensor backing bytes first; only the
        # fixture's scalar state must be reset here.
        self.chemistry.tick=before["tick"]


def test_causal_mask_and_exact_attempt_cap():
    table=torch.randn(10,64)
    x=torch.tensor([[1,2,3],[4,5,6]])
    mask=torch.tensor([[True,True,True],[True,True,False]])
    aff=trainer.causal_afferents(table,x,mask)
    xx=x.clone();xx[:,2]=7
    assert torch.equal(aff[:,:2],trainer.causal_afferents(table,xx,mask)[:,:2])
    assert not aff[~mask].any()
    assert trainer._trim_mask(mask,4).tolist()==[[True,True,True],[True,False,False]]


def test_ablation_is_subset_of_exact_candidate_and_rejects_tamper():
    core=Shell()
    exp=export_native_bundle(core)
    p=copy.deepcopy(exp["weights"])
    w=p["decoder_sll"]["w_projector"];w.zero_();w[0,:]=1.
    slot="cortex/0";name="w_ff";limit=exp["constraints"][slot][name]
    p[slot][name][limit["mutable"]]=.3*limit["low"]+.7*limit["high"]
    cand=make_native_bundle(exp,p,learning_rule_id="test-only",live_refinement_mode="chemistry_gain_only")
    dec=make_native_ablation(core,exp,cand,["decoder_sll"])
    for s,weights in exp["weights"].items():
        expected=p[s] if s=="decoder_sll" else weights
        assert data_sha256(dec["packages"][s]["payload"])==data_sha256(expected)
    assert export_native_bundle(core)["export_sha256"]==exp["export_sha256"]
    with pytest.raises(HandoffError):
        make_native_ablation(core,exp,cand,["unknown"])
    cand["packages"][slot]["payload"][name].zero_()
    with pytest.raises(HandoffError):
        make_native_ablation(core,exp,cand,["decoder_sll"])


@pytest.mark.parametrize("backend",["exact_chunked","dense_amp"])
def test_portable_trainer_accepted_positions_full_slot_export(tmp_path,monkeypatch,backend):
    core=Shell()
    # Explicit fixture vocabulary only, never production default. EOS remains
    # corpus-native, so use a synthetic data iterator with no EOS targets.
    monkeypatch.setattr(trainer,"VOCAB",8)
    class FixtureWindows:
        def __init__(self, path, split, seq, **kwargs):
            self.manifest={"tokenizer_sha256":core.tokenizer_sha256,"scope":"test shell","train":{"token_sha256":"a"*64}}
    def fixture_batches(*a,**k):
        for _ in range(2):
            x=torch.tensor([[1,2,3],[4,5,6]])
            y=torch.tensor([[2,3,4],[5,6,7]])
            valid=torch.ones(2,3,dtype=torch.bool)
            if backend=="exact_chunked":
                yield x,y,valid,torch.tensor([[False,True,True],[False,True,True]])
            else:
                yield x,y,valid
    monkeypatch.setattr(trainer,"DocumentWindows",FixtureWindows)
    monkeypatch.setattr(trainer,"ContextDocumentWindows",FixtureWindows)
    monkeypatch.setattr(trainer,"iter_document_batches",fixture_batches)
    config=trainer.FlatFitConfig(groups=16,sequence_length=3,batch_size=2,target_positions=7,
        max_seconds=30,backend=backend,heldout_batches=1,chunk=3,
        context_tokens=1 if backend=="exact_chunked" else 0,
        recurrent_backend="composed" if backend=="exact_chunked" else "factorized",
        recompute_recurrence=backend=="exact_chunked",alignment_mode="balanced_zone")
    cal={"runtime_sha256":export_native_bundle(core)["original"]["runtime_sha256"],
         "train_token_sha256":"a"*64,
         "traces":[(torch.ones(2,64),torch.zeros(2,516),torch.zeros(2,2,128))]}
    with pytest.raises(ValueError,match="Calibration"):
        trainer.fit_full_flat(core,tmp_path,config=config,device="cpu",
                              calibration={**cal,"train_token_sha256":"bad"})
    exp,candidate,report=trainer.fit_full_flat(core,tmp_path,config=config,device="cpu",calibration=cal)
    assert report["attempted_positions"]==7
    assert 0<report["accepted_eventful_positions"]<=report["accepted_batch_positions"]<=7
    assert report["actual_native_ticks"]==0 and report["x"] is None
    assert report["calibration_positions"]==2
    assert report["status"]=="NOT_ACCEPTED" and report["after"]["positions"]==(4 if backend=="exact_chunked" else 6)
    assert set(candidate["packages"])=={"cortex/0","cortex/1","mesh","decoder_sll"}
    assert "decoder_sll" in report["changed_slots"]
    assert export_native_bundle(core)["export_sha256"]==exp["export_sha256"]

def test_ablation_trial_matched_rng_and_rollback():
    import random
    import numpy as np
    core=Shell()
    exp=export_native_bundle(core)
    p=copy.deepcopy(exp["weights"])
    w=p["decoder_sll"]["w_projector"];w.zero_();w[0,:]=1.
    cand=make_native_bundle(exp,p,learning_rule_id="test-only",live_refinement_mode="chemistry_gain_only")
    original_rng=torch.get_rng_state().clone()
    def probe(c):
        c.chemistry.tick+=2
        c.marker.add_(1.)
        return {"random":[random.random(),float(np.random.rand()),float(torch.rand(()))],
                "projector_is_candidate":bool(torch.equal(c.spiking_language_loop.w_projector,w))}
    result=run_native_ablation(core,exp,cand,probe,disposable=True)
    arms=result["arms"]
    assert arms["decoder_only"]["probe"]["projector_is_candidate"]
    assert arms["full"]["probe"]["projector_is_candidate"]
    assert not arms["no_op"]["probe"]["projector_is_candidate"]
    assert not arms["cortex_mesh_only"]["probe"]["projector_is_candidate"]
    assert len({tuple(a["probe"]["random"]) for a in arms.values()})==1
    assert torch.equal(original_rng,torch.get_rng_state())
    assert export_native_bundle(core)["export_sha256"]==exp["export_sha256"]
    assert not result["assimilation_claimed"]
