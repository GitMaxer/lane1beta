"""Cause and integrity checks for calibrated profiles, without a model run."""
from types import SimpleNamespace
import pytest
import torch

from tools.voice_revision import check_receipt, key_for, receipt_hash
from ziwago.cognition.language.contrast_memory import ContrastMemory
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat


def test_receipt_identity_rejects_wrong_owner_or_reused_learning_credit():
    key = key_for("Where is Nova?")
    item = dict(row=3, targets=[8, 8, 17], features=torch.eye(3))
    model = dict(episodes={key: receipt_hash(key, item)})
    check_receipt(model, key, item)
    for wrong in [dict(item, row=1), dict(item, targets=[7, 8, 17]),
                  dict(item, features=torch.ones(3, 3))]:
        with pytest.raises(ValueError):
            check_receipt(model, key, wrong)
    with pytest.raises(ValueError):
        check_receipt(model, key_for("Where is Mira?"), item)
    model["episodes"][key] = receipt_hash(key, dict(item, features=torch.ones(3, 3)))
    with pytest.raises(ValueError):
        check_receipt(model, key, item)


def test_frame_completion_is_opt_in_and_discriminates_new_owner():
    bank = torch.eye(4)
    contrasts = [(0, "Where is Mira?", "Where is Terra?", bank[2])]
    memory = ContrastMemory.fit(bank, contrasts, bind_context=True)
    no_frame = ContrastMemory.fit(bank, contrasts)
    for row in (-1, 1):
        a, report = memory.transmit(row, "WHERE is Nova?", bank[1])
        assert torch.equal(a, bank[2]) and report["context_rows"] == [0]
        for question in ("Is Nova busy?", "Where is Mira?"):
            a, _ = memory.transmit(row, question, bank[1])
            assert torch.equal(a, bank[1])
        assert torch.equal(no_frame.transmit(row, "Where is Nova?", bank[1])[0], bank[1])
    memory.bind_new(3, "Where is Nova?", bank[3])
    restored = ContrastMemory.restore(bank, memory.state_dict())
    assert torch.equal(restored.transmit(3, "Tell me about Nova", bank[3])[0], bank[3])
    assert torch.equal(restored.transmit(3, "Where is Vega?", bank[3])[0], bank[2])


def test_transmission_precedes_physical_preparation_and_decoder_preserves_single_cue():
    bank = torch.eye(4)
    memory = ContrastMemory.fit(bank, [(0, "Who is A?", "Who is B?", bank[1])])
    captured = []
    core = SimpleNamespace(QUERY_PREPARATION_MODES=("native",),
                           ca3_contrast_memory=memory, last_selected_ca3_pole_indices=[0],
                           compute_clause_attractor_poles=lambda *a, **k: [bank[0]],
                           encode_text=lambda text: [3], _language_concept_labels=lambda ids: [],
                           _prepare_language_sequence=lambda q, poles, **k: captured.append((q, poles)))
    for prompt, expected in (("Who is C?", bank[1]), ("Who is A?", bank[0])):
        q, poles, _ = Flat._prepare_language_query(core, prompt, bank[3])
        assert torch.equal(q, expected)
        assert captured[-1][0] is q and captured[-1][1][0] is q
        assert Flat._decoder_query(q, poles) is q
    core.compute_clause_attractor_poles = lambda *a, **k: [bank[0], bank[2]]
    q, poles, _ = Flat._prepare_language_query(core, "Who is C?", bank[3])
    assert torch.equal(q, bank[0]) and len(poles) == 2 and core.last_cue_support is None
