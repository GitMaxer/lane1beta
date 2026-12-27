"""Source-clock features and donor interventions affect the intended block only."""
import pytest
import torch
from types import SimpleNamespace
from tools.replay_voice_roles import swap_delay, swap_support, Packet, packets
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop


def _frame(tick, index=None, zone=0):
    spikes = torch.zeros(2, 1, 128)
    act = torch.zeros(1,128)
    source = torch.full((1,128),-1,dtype=torch.long)
    if index is not None:
        spikes[zone,0,0]=1.
        act[0,index]=0.5
        source[0,index]=zone
    return Packet(tick, spikes, act, source, torch.arange(128.).view(2,1,64))


def _loop(code="native"):
    loop=CoincidenceLanguageLoop(SimpleNamespace(n_in=64,n_columns=2,neurons_per_column=128))
    loop.select_onset_code(code)
    return loop


def test_archived_frame_keeps_singleton_batch():
    f=_frame(9,12)
    sample=dict(raster=f.spikes_by_zone[None], tick=[9], mesh=f.mesh_activity[None],
                source=f.mesh_final_source[None], ff=f.zone_afferents[None])
    frame,=packets(sample)
    x=_loop().cortical_features(SimpleNamespace(zone_event_frames=(frame,),language_onset=True))
    assert x[:64].norm().item()==pytest.approx(1.0)
    with pytest.raises(ValueError,match="batch"):
        packets(dict(sample,ff=sample["ff"].unsqueeze(2)))


@pytest.mark.parametrize("code",["source-clock","unit-population"])
def test_scoped_to_population_and_onset(code):
    base=_loop()
    candidate=_loop(code)
    assert candidate.architecture_id!=base.architecture_id
    out=SimpleNamespace(zone_event_frames=(_frame(3),_frame(4,17)),language_onset=True)
    for loop in (candidate,base):
        loop.predict(out,[])
    torch.testing.assert_close(candidate.last_features[:384],base.last_features[:384],atol=0,rtol=0)
    torch.testing.assert_close(candidate.last_features[512:],base.last_features[512:],atol=0,rtol=0)
    if code == "source-clock":
        assert not torch.equal(candidate.last_features[384:512],base.last_features[384:512])
    else:
        # The current native forward already normalizes its population block.
        # This historical unit-population choice is consequently equivalent
        # on the eventful fixture; do not assume two names mean two mechanisms.
        torch.testing.assert_close(candidate.last_features[384:512],base.last_features[384:512],atol=1e-7,rtol=1e-6)
    assert candidate.last_features[384:512].norm().item()==pytest.approx(1.0)
    out.language_onset=False
    torch.testing.assert_close(candidate.cortical_features(out),base.cortical_features(out),atol=0,rtol=0)
    out.language_onset=True
    candidate.trace_control="no-post"
    assert not candidate.cortical_features(out)[384:].count_nonzero()
    candidate.trace_control="native"
    out.zone_event_frames=(_frame(5),)
    assert not candidate.cortical_features(out).count_nonzero()


def test_code_rejects_mismatched_learned_profile():
    a=_loop("source-clock")
    b=_loop()
    a.ensure_tokens([10,11])
    with pytest.raises(ValueError):
        a.select_onset_code("native")
    with pytest.raises(ValueError,match="architecture|different|incompatible"):
        b.validate_state_dict(a.export_state_dict())


def test_swapping_addresses_preserves_activity_and_respects_zone():
    a=(_frame(7),_frame(8,3))
    b=(_frame(12,9),)
    a[-1].mesh_final_source[0,9]=-2
    a[-1].mesh_activity[0,9]=0.2
    swapped=swap_support(a,b)
    assert swapped[-1].mesh_activity[0,3]==pytest.approx(0.2)
    assert swapped[-1].mesh_activity[0,9]==0.5
    assert swapped[-1].mesh_final_source[0,9]==0
    assert swapped[-1].mesh_final_source[0,3]==-2
    assert a[-1].mesh_final_source[0,3]==0
    assert swap_support(a,(_frame(22,4,1),)) is None
    assert swap_support(a,a) is None
    assert swap_delay(a,b)==a[-1:]
    extended=swap_delay(b,a)
    assert len(extended)==len(a)
    assert extended[-1] is b[-1]
    assert (extended[0].mesh_final_source==-1).all()
    assert not extended[0].mesh_activity.count_nonzero()
