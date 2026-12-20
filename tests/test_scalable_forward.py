"""Preserve the accepted physical event and the uncommitted parent."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_coincidence_sll import _loop, _out


def test_packed_snapshot_keeps_aliases_bits_and_mutable_resources():
    from ziwago.cortex.moe_cortex import export_runtime_paths, load_runtime_paths
    r = torch.ones(512,512)
    r[0,0] = -0.
    e = torch.randn(512,512)
    root = SimpleNamespace(u_syn=r, other=r, eligibility=e)
    paths = [("u_syn",),("eligibility",),("other",)]
    saved = export_runtime_paths(root,paths,pack_synapses=True)
    plain = export_runtime_paths(root,paths)
    assert saved["values"][0] is saved["values"][2]
    assert len(saved["values"][0].data)<r.numel()
    versions = r._version, e._version
    load_runtime_paths(root,saved,reuse_current_tensors=True)
    assert (r._version,e._version)==versions
    r[0,0]=0.
    e.zero_()
    root.other=e
    load_runtime_paths(root,saved,reuse_current_tensors=True)
    assert root.other is root.u_syn is r
    assert root.eligibility is e
    for path, target in zip(paths,plain["values"]):
        assert torch.equal(getattr(root,path[0]).view(torch.int32),target.view(torch.int32))


def test_coincidence_credit_is_for_one_forward_only():
    loop = _loop()
    loop.ensure_tokens([17, 18])
    out = _out()
    prev = loop.last_features[64:128].clone()
    logits = loop.predict(out, [17, 18])
    def consume(row):
        return loop.learn_prediction(row, 17, [17,18], logits, prev,
                                     task_modulation=1., modulators={})
    with patch.object(loop, "_learn_token", return_value="consumed") as learn:
        with pytest.raises(ValueError):
            consume(_out(tick=2))
        assert not learn.called
        assert consume(out)=="consumed"
        with pytest.raises(ValueError):
            consume(out)
        assert learn.call_count==1
        loop.trace_control = "no-history"
        with pytest.raises(ValueError,match="native"):
            consume(_out())


@pytest.mark.parametrize("fail",[False,True])
def test_greedy_carries_state_but_preserves_transaction(fail):
    torch.set_num_threads(1)
    core=tiny_core()
    initial=core.chemistry.tick
    frame=SimpleNamespace(active_expert_names=[], gating_weights=torch.ones(2),
                          zone_spikes=torch.zeros(2,1,32),zone_prediction_error=torch.zeros(2))
    def distribute(q,prefix,pos):
        assert core.chemistry.tick==initial+pos
        core.chemistry.tick+=1
        if fail and pos==1:
            raise RuntimeError("interrupted")
        core.spiking_language_loop.last_spike_nonzero=True
        return [17],torch.tensor([1.]),frame,torch.ones(64)

    core._language_token_distribution=distribute
    core.decode_token=lambda i:"word"
    core.get_vec64=lambda i:torch.ones(64)
    def run():
        return core._synthesize_neural_beam_search(q_vec=torch.ones(64),l5_vec=torch.ones(64),
                    max_tokens=3,beam_width=1,branch_factor=1)
    with patch.object(core,"export_language_dynamic_state",wraps=core.export_language_dynamic_state) as snapshot, \
         patch.object(core.son_column,"observe_and_reflect_step",
                      return_value=SimpleNamespace(son_motor_stop_triggered=False,son_free_energy_F=0.)):
        if fail:
            with pytest.raises(RuntimeError,match="interrupted"):
                run()
            assert snapshot.call_count==1
        else:
            chosen=run()[0]
            assert snapshot.call_count==2
        assert core.chemistry.tick==initial
    if not fail:
        core.load_language_branch_state(chosen["dynamic_state"])
        assert core.chemistry.tick==initial+3
