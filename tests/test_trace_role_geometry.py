"""CPU tests: compare native post-event role-gate code, not full physiology."""
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language import coincidence_sll
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.trace_role_geometry import (
    RoleTraceBatch, apply_native_role_gate, native_nll_lower_bound,
    projector_tangent_step, raw_scaled_metrics, role_geometry_loss,
)


def _fixture():
    g = torch.Generator().manual_seed(411)
    f = torch.randn(4, 516, generator=g)
    mesh = torch.randn(4, 3, 256, generator=g)
    role = torch.rand(4, 8, 256, generator=g)
    event = torch.tensor([True, False, True, True])
    present = torch.tensor([True, True, False, True])
    valid = torch.tensor([[True, True, False], [True, False, False], [True]*3, [False]*3])
    # Fourth row has an explicit present but unsupported role trace.
    return f, mesh, role, event, present, valid


def _native_post_gate(monkeypatch, feature, bins, event, role, mode):
    loop = coincidence_sll.CoincidenceLanguageLoop(SimpleNamespace(n_in=64, n_columns=2, neurons_per_column=128))
    # Feed the exact intermediate inputs to the production post-event method.
    # Earlier Mesh integration, source capture and clocks are explicitly fake.
    frame = SimpleNamespace(tick_id=17, mesh_final_source=torch.full((1, 128), -1),
                            spikes_by_zone=torch.zeros(2, 1, 128))
    out = SimpleNamespace(language_onset=True, zone_event_frames=(frame,))
    def parent(self, cortical_out, mode=None):
        self.last_mesh_vector_bins = bins.clone()
        self.last_mesh_vector_tick_ids = (17,)
        self.last_spike_nonzero = bool(event)
        return torch.zeros(516)
    monkeypatch.setattr(SpikingLanguageLoop, "cortical_features", parent)
    monkeypatch.setattr(coincidence_sll, "grounded_zone_trace", lambda *a, **k: torch.zeros(1))
    monkeypatch.setattr(loop, "_event_code", lambda *a: feature.clone())
    loop._active_role_aligned_trace = role
    return loop.cortical_features(out, mode=mode), loop


@pytest.mark.parametrize("mode", ["normal", "disabled", "shuffled", "constant"])
def test_batched_gate_matches_native_post_event_code(monkeypatch, mode):
    f, mesh, role, event, present, ticks = _fixture()
    native = []
    for i in range(len(f)):
        row, loop = _native_post_gate(monkeypatch, f[i], mesh[i, ticks[i]], event[i],
                                      role[i].flatten() if present[i] else None, mode)
        native.append(row)
    batch = RoleTraceBatch(mesh, event, role, ticks, present)
    kwargs = ({"shuffle_indices": loop.shuffle_indices} if mode == "shuffled"
              else {"constant_features": loop.constant_features} if mode == "constant" else {})
    actual = apply_native_role_gate(f, batch, mode=mode, **kwargs)
    torch.testing.assert_close(actual, torch.stack(native), atol=2e-7, rtol=2e-6)
    assert torch.count_nonzero(actual[1]) == 0
    assert torch.equal(actual[3, 128:384], torch.zeros(256)) if mode == 'normal' else True


def test_extra_axes_gradient_and_ignored_ragged_padding():
    f, mesh, role, event, present, valid = _fixture()
    f, mesh, role = (v.detach().requires_grad_() for v in (f, mesh, role))
    # Grouped window inputs preserve arbitrary extra lead axes, including empty
    # role support and silently gated rows.
    batch = RoleTraceBatch(mesh.reshape(2, 2, 3, 256), event.reshape(2, 2),
                           role.reshape(2, 2, 2048), valid.reshape(2, 2, 3), present.reshape(2, 2))
    before=f.detach().clone()
    out = apply_native_role_gate(f.reshape(2, 2, 516), batch, normalize_population=False)
    torch.testing.assert_close(out[1, 0], f[2])
    torch.testing.assert_close(out[0, 0, 384:], f[0, 384:])
    torch.testing.assert_close(out[1, 1, :128], f[3, :128] * .25)
    assert torch.count_nonzero(out[1, 1, 128:384])==0
    assert torch.equal(f, before)
    out.sum().backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in (f, mesh, role))
    assert torch.count_nonzero(f.grad[1])==0 and torch.count_nonzero(role.grad[1])==0
    assert torch.count_nonzero(mesh.grad[0, 2])==0


def test_absent_trace_and_explicit_empty_trace_are_distinct():
    f = torch.ones(1, 516)
    event = torch.ones(1, dtype=torch.bool)
    mesh = torch.empty(1, 0, 256)
    zero = torch.zeros(1, 8, 256)
    no = apply_native_role_gate(f, RoleTraceBatch(mesh, event), normalize_population=False)
    yes = apply_native_role_gate(f, RoleTraceBatch(mesh, event, zero), normalize_population=False)
    assert torch.equal(no, f)
    assert torch.equal(yes[:, :128], f[:, :128] * .25)
    assert torch.count_nonzero(yes[:, 128:384])==0


@pytest.mark.parametrize("which", ["negative", "nonfinite", "shape", "tick", "event", "missing", "shuffled", "constant", "mode"])
def test_gate_rejects_malformed_controls(which):
    f, mesh, role, event, present, valid = _fixture()
    kwargs = {}
    if which == "negative": role[0,0,0] = -1
    if which == "nonfinite": mesh[0,0,0] = float('nan')
    if which == "shape": role = role[..., :255]
    if which == "tick": valid = valid[:,:2]
    if which == "event": event = event.float()
    if which == "missing": role = None
    if which == "shuffled": kwargs = {"mode":"shuffled", "shuffle_indices":torch.zeros(516,dtype=torch.long)}
    if which == "constant": kwargs = {"mode":"constant"}
    if which == "mode": kwargs = {"mode":"non-native"}
    with pytest.raises(ValueError):
        apply_native_role_gate(f, RoleTraceBatch(mesh, event, role, valid, present), **kwargs)


def test_role_loss_exact_full_vocab_and_raw_margin_gradients():
    torch.manual_seed(62)
    x=torch.randn(2,3,7,requires_grad=True)
    w=F.normalize(torch.randn(7,13),dim=0).requires_grad_()
    y=torch.tensor([[0,1,2],[5,11,-1]])
    valid=y>=0; events=torch.tensor([[True,False,True],[True,True,False]])
    foils=torch.tensor([[[1,2],[3,4],[12,8]],[[3,-1],[0,2],[-9,-9]]])
    mask=foils>=0
    loss=role_geometry_loss(x,w,y,valid=valid,eventful=events,scale=3.,foils=foils,
                            foil_mask=mask,margin=.5,margin_weight=.7,chunk=4)
    loss.backward();gx=x.grad.clone();gw=w.grad.clone();x.grad=w.grad=None
    a=valid&events; logits=x[a]@w; correct=logits.gather(1,y[a].unsqueeze(-1));
    ids=torch.where(mask[a],foils[a],torch.zeros_like(foils[a]))
    wrong=logits.gather(1,ids)
    expected=F.cross_entropy(logits*3,y[a])+.7*F.relu(.5-correct+wrong)[mask[a]].mean()
    expected.backward()
    torch.testing.assert_close(loss,expected,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(gx,x.grad,rtol=2e-5,atol=2e-6)
    torch.testing.assert_close(gw,w.grad,rtol=2e-5,atol=2e-6)
    assert torch.count_nonzero(gx[~a])==0


def test_loss_zero_event_and_missing_or_leaking_foils_fail_closed():
    read=torch.ones(3,5,requires_grad=True); w=torch.ones(5,7,requires_grad=True)
    target=torch.tensor([1,2,3]);silent=torch.zeros(3,dtype=torch.bool)
    loss=role_geometry_loss(read,w,target,eventful=silent)
    loss.backward(); assert loss==0 and torch.count_nonzero(read.grad)==0 and torch.count_nonzero(w.grad)==0
    with pytest.raises(ValueError): role_geometry_loss(read,w,target,foils=target[:,None],margin_weight=1.)
    with pytest.raises(ValueError): role_geometry_loss(read,w,target,margin_weight=1.)


def test_raw_scaled_chunked_metrics_counts_silence_and_matches_dense_ties():
    # Equal logit columns at indices 0 and 1 test deterministic earliest-column
    # argmax and rank; all-silent rows are never credited as correct.
    x=torch.tensor([[1.,0.],[99.,99.],[0.,1.],[2.,2.]])
    w=torch.tensor([[1.,1.,-1.,0.],[0.,0.,0.,1.]])
    t=torch.tensor([1,0,3,-1]);valid=t>=0;event=torch.tensor([True,False,True,False])
    r=raw_scaled_metrics(x,w,t,valid=valid,eventful=event,scale=8.,chunk=2)
    raw=x[valid].clone();raw[~event[valid]]=0;logits=raw@w
    ce=F.cross_entropy(logits,t[valid]);scaled=F.cross_entropy(logits*8,t[valid])
    assert r['positions']==3 and r['eventful_positions']==2 and r['correct']==1
    assert r['mean_rank_eventful']==1.5 and r['mean_margin_eventful']==.5
    assert r['mean_nll']==pytest.approx(float(ce),rel=1e-6)
    assert r['mean_scaled_nll']==pytest.approx(float(scaled),rel=1e-6)
    assert r['mean_nll']>=r['mean_raw_nll_floor']-1e-6


def test_native_lower_bound_extremal_full_vocab():
    norm=torch.tensor([1.46,2.,2.01,3.],dtype=torch.float64)
    floor=native_nll_lower_bound(norm,50257)
    logits=-norm[:,None].expand(-1,50257).clone();logits[:,0]=norm
    expected=torch.logsumexp(logits,1)-logits[:,0]
    torch.testing.assert_close(floor,expected)
    assert floor[1]==pytest.approx(6.82597103270177)
    assert native_nll_lower_bound(norm*0,50257)[0]==pytest.approx(math.log(50257))


def test_tangent_step_protects_zero_frozen_and_normalizes():
    w=torch.tensor([[1.,0.,0.],[0.,0.,1.]],dtype=torch.float64)
    g=torch.tensor([[7.,1.,8.],[2.,2.,3.]],dtype=torch.float64)
    new=projector_tangent_step(w,g,learning_rate=.1,mutable=torch.tensor([True,True,False]))
    torch.testing.assert_close(new[:,0],F.normalize(torch.tensor([1.,-.2],dtype=torch.float64),dim=0))
    assert torch.equal(new[:,1:],w[:,1:]) and not torch.equal(new,w)
    torch.testing.assert_close(new.norm(dim=0),w.norm(dim=0))
    with pytest.raises(ValueError): projector_tangent_step(w*2,g,learning_rate=.1)
