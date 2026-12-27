"""Contract-level 16x1024 admission using an actual small SLL payload.

The topology is a stand-in to avoid G3 allocation; the receiver of the
authoritative projector is a real native CPU SLL (not a fake update).
"""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from test_wave39_native_handoff import native_core
from ziwago.organism.flat import (
    CheckpointCompatibilityError, ZiwagoPureSynapticDialogueOrganismV14,
)
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.role_vsa import operator_sha256


def fixture():
    core = native_core()
    loop = core.spiking_language_loop
    loop.w_projector.copy_(torch.nn.functional.normalize(loop.w_projector,dim=0))
    outer = loop.export_state_dict()
    columns = [{"attributes": {k: {"attributes": {
        "eligibility_threshold": .15, "hetero_ltd_suppress_inactive_pre": True}}
        for k in ("w_ff","w_fb","w_rec")}} for _ in range(16)]
    moe = {"state": {"attributes": {
        "columns": columns, "n_columns": 16, "neurons_per_column": 1024}}}
    contract = {"format":"ziwago.knowledge-pack.v1",
        "topology":{"columns":16,"neurons_per_column":1024},
        "d_vsa":2048,"d_features":516,
        "sll_architecture_id":loop.architecture_id,
        "role_operator_sha256":operator_sha256(),
        "runtime_constraints":{"use_ngrams":False,"use_manual_domain_bias":False,
                               "router_credit_enabled":False}}
    payload = {"knowledge_pack_contract":contract, "spiking_language_state":outer,
        "moe_cortex_state":moe,
        "core_runtime_state":{"spiking_language_loop":outer,"moe_cortex":moe}}
    calls = []
    def load(_path, **kwargs):
        # The real v19 dispatcher uses this same authoritative field, not
        # spiking_language_state. Exercise an actual SLL restore on CPU.
        calls.append(True)
        loop.load_state_dict(kwargs["preloaded_payload"]["core_runtime_state"]["spiking_language_loop"])
        return {"restored":True}
    receiver = SimpleNamespace(spiking_language_loop=loop, _evaluation_depth=0,
        moe_cortex=SimpleNamespace(n_columns=16,neurons_per_column=1024,use_manual_domain_bias=True),
        use_ngrams=True,load_self_contained_checkpoint=load)
    return receiver,payload,calls


@pytest.mark.parametrize("defect",["nonunit","changed_unit","tiny_nonzero","policy","topology","token_ids"])
def test_authoritative_nested_pack_contradiction_rejected_before_restore(tmp_path, defect):
    receiver,payload,calls=fixture()
    loop=receiver.spiking_language_loop
    before=data_sha256(loop.export_state_dict())
    nested=deepcopy(payload["core_runtime_state"])
    payload["core_runtime_state"]=nested
    sll=nested["spiking_language_loop"]
    attrs=nested["moe_cortex"]["state"]["attributes"]
    if defect == "nonunit":
        sll["w_projector"].mul_(2.)
    elif defect == "changed_unit":
        sll["w_projector"][:,0].neg_()
    elif defect == "tiny_nonzero":
        sll["w_projector"][:,0].fill_(1e-20)
    elif defect == "policy":
        attrs["columns"][0]["attributes"]["w_ff"]["attributes"]["eligibility_threshold"]=.2
    elif defect == "topology":
        attrs["neurons_per_column"]=512
    else:
        sll["token_ids"][0]=8;sll["token_to_col"]={8:0,9:1}
    path=tmp_path/"pack.pt";torch.save(payload,path)
    with pytest.raises(CheckpointCompatibilityError,match="normalized|disagree|policy|topology"):
        ZiwagoPureSynapticDialogueOrganismV14.load_knowledge_pack(receiver,path)
    assert not calls and data_sha256(loop.export_state_dict())==before


@pytest.mark.parametrize("alias",[False,True])
def test_valid_authoritative_and_compatibility_states_agree(tmp_path,alias):
    receiver,payload,calls=fixture()
    if not alias:
        payload["core_runtime_state"]=deepcopy(payload["core_runtime_state"])
    path=tmp_path/"good.pt";torch.save(payload,path)
    receipt=ZiwagoPureSynapticDialogueOrganismV14.load_knowledge_pack(receiver,path)
    assert receipt["knowledge_pack_loaded"] and receipt["projector_nonzero_columns"]==2
    assert receipt["synapse_instances_checked"]==48 and calls==[True]
