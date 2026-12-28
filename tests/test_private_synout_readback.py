"""Detached readback comparator parity, public API and observer contracts."""
from contextlib import nullcontext
import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core import synapse as sm
from ziwago.cortex import column as cm
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.private_synout_readback import (
    compile_readback_clone, private_readback_scope, return_site_trace,
)


def owner(telemetry=True, cls=sm.GenesisSynapse):
    syn=cls(3,2,USSynapseCfg(density=1.),seed=71,collect_telemetry=telemetry)
    syn.w_slow.fill_(.1)
    syn.w_fast.zero_()
    return syn


def digest(s):
    return data_sha256(export_runtime_tree(s))


def version_snapshot(s):
    return {k:(v,int(v._version)) for k,v in vars(s).items()
            if isinstance(v,torch.Tensor)}


def version_deltas(s,before):
    result={}
    after=version_snapshot(s)
    for k in sorted(set(before)|set(after)):
        if k not in before:result[k]=('added',after[k][1])
        elif k not in after:result[k]=('removed',None)
        else:
            v,n=before[k];w,m=after[k]
            result[k]=(v is w,m-n if v is w else None)
    return result


def events(quiet=False):
    return ((torch.zeros(1,2),torch.zeros(1,3),torch.zeros(1,2)) if quiet else
            (torch.tensor([[.4,.2]]),torch.tensor([[1.,.2,.7]]),torch.ones(1,2)))


def equivalent_synout(a,b):
    assert isinstance(a,sm.SynOut) and isinstance(b,sm.SynOut)
    assert type(a.w_mean) is type(b.w_mean) is float
    assert type(a.dw_mean) is type(b.dw_mean) is float
    assert a.w_mean==b.w_mean and a.dw_mean==b.dw_mean
    assert data_sha256(a.ltp_mask)==data_sha256(b.ltp_mask)


@pytest.mark.parametrize("mode",["discard","quiet"])
@pytest.mark.parametrize("branch",["disabled","legacy_closed","external_closed",
                                  "legacy_quiet","legacy_active","external_active"])
@pytest.mark.parametrize("telemetry",[False,True])
def test_exact_public_and_private_return_branches(mode,branch,telemetry):
    a,b=owner(telemetry),owner(telemetry)
    quiet=branch=="legacy_quiet"
    args=events(quiet)
    kw={"f_mod":0. if "closed" in branch else .7,
        "ca_plateau_fraction":.4,"ltd_shunt":.3,"da_phasic":.2}
    for s in (a,b):
        s.externally_clocked=branch.startswith("external")
        s.learning_enabled=branch!="disabled"
        if s.externally_clocked:s.advance_time(s_pre=args[1],s_post=args[2])
    av,bv=version_snapshot(a),version_snapshot(b)
    expected=a.learn(*args,**kw)
    result=compile_readback_clone(mode)(b,*args,**kw)
    assert type(expected) is sm.SynOut
    if mode=="discard":assert result is None
    else:equivalent_synout(expected,result)
    assert digest(a)==digest(b)
    assert version_deltas(a,av)==version_deltas(b,bv)
    assert float(a.last_ca_gain)==float(b.last_ca_gain)
    assert float(a.last_shunt_gain)==float(b.last_shunt_gain)


@pytest.mark.parametrize("mode",["discard","quiet"])
@pytest.mark.parametrize("da",[-1.,0.,1.])
def test_external_silence_preserves_signed_delayed_da_and_versions(mode,da):
    a,b=owner(),owner()
    args=events(True)
    for s in (a,b):
        s.externally_clocked=True
        s.eligibility.fill_(1.)
        s.advance_time()
    before=a.w.clone()
    av,bv=version_snapshot(a),version_snapshot(b)
    expected=a.learn(*args,f_mod=.7,da_phasic=da)
    result=compile_readback_clone(mode)(b,*args,f_mod=.7,da_phasic=da)
    if mode=="quiet":equivalent_synout(expected,result)
    assert digest(a)==digest(b)
    assert version_deltas(a,av)==version_deltas(b,bv)
    if da!=0:assert bool(((a.w-before)*da>0).all())


@pytest.mark.parametrize("mode",["discard","quiet"])
def test_autocast_recursive_reentry_and_actual_site_count(mode):
    a,b=owner(),owner()
    args=events()
    for s in (a,b):s.externally_clocked=True
    with torch.autocast("cpu",dtype=torch.bfloat16):
        public=a.learn(*args,f_mod=.7)
        with private_readback_scope(mode) as (stats,clone,dispatch):
            with return_site_trace(clone,dispatch,mode) as receipt:
                assert cm._column_learn(b,*args,f_mod=.7) is None
    assert type(public) is sm.SynOut and digest(a)==digest(b)
    assert stats=={"eligible_calls":1,"fallback_calls":0}
    assert receipt["autocast_reentries"]==1
    assert receipt["column_wrapper_calls"]==1
    if mode=="discard":
        assert receipt["column_discard_returns"]=={"active":1}
        assert receipt["column_w_mean_host_reads"]==0
    else:
        assert receipt["column_quiet_returns"]=={"active":1}
        assert receipt["column_w_mean_host_reads"]==1
        assert receipt["column_dw_mean_host_reads"]==1
        assert receipt["external_quiet_first_read_skipped"]==1


@pytest.mark.parametrize("mode",["discard","quiet"])
@pytest.mark.parametrize("bad",["nan_gain","bad_axis","bad_event"])
def test_invalid_inputs_preserve_preflight_guards(mode,bad):
    a,b=owner(),owner()
    args=events()
    kw={"f_mod":.7}
    if bad=="nan_gain":kw["f_mod"]=torch.tensor(float("nan"))
    if bad=="bad_axis":kw.update(ltp_field=torch.ones(3),ltp_field_axis=None)
    if bad=="bad_event":args=(args[0],args[1].clone(),args[2]);args[1][0,0]=float("nan")
    before=digest(a)
    for s,fn in ((a,a.learn),(b,lambda *x,**k:compile_readback_clone(mode)(b,*x,**k))):
        with pytest.raises(ValueError):fn(*args,**kw)
        assert digest(s)==before


@pytest.mark.parametrize("mode",["discard","quiet"])
def test_instance_subclass_and_public_constructor_observers_fallback(mode,monkeypatch):
    s=owner()
    args=events()
    original=s.learn
    seen=[]
    def observer(*a,**kw):
        result=original(*a,**kw)
        seen.append(result)
        return result
    monkeypatch.setattr(s,"learn",observer)
    class Custom(sm.GenesisSynapse):
        def learn(self,*a,**kw):
            out=super().learn(*a,**kw)
            seen.append(out)
            return out
    subclass=owner(cls=Custom)
    with private_readback_scope(mode) as (stats,_,_):
        assert cm._column_learn(s,*args,f_mod=.7) is None
        assert cm._column_learn(subclass,*args,f_mod=.7) is None
    assert stats=={"eligible_calls":0,"fallback_calls":2}
    assert all(type(x) is sm.SynOut for x in seen)
    original_out=sm.SynOut
    plain=owner()
    def observe_out(*a,**kw):
        out=original_out(*a,**kw)
        seen.append(out)
        return out
    monkeypatch.setattr(sm,"SynOut",observe_out)
    with private_readback_scope(mode) as (stats,_,_):
        cm._column_learn(plain,*args,f_mod=.7)
    assert stats["fallback_calls"]==1 and len(seen)==3


def test_foreign_column_observer_is_not_replaced(monkeypatch):
    original=cm._column_learn
    def observer(*a,**kw):return original(*a,**kw)
    monkeypatch.setattr(cm,"_column_learn",observer)
    with pytest.raises(RuntimeError,match="observer"):
        with private_readback_scope("discard"):pass
    assert cm._column_learn is observer


@pytest.mark.parametrize("mode",["discard","quiet"])
def test_binding_restored_after_exception(mode):
    original=cm._column_learn
    with pytest.raises(ValueError,match="sentinel"):
        with private_readback_scope(mode):
            raise ValueError("sentinel")
    assert cm._column_learn is original


@pytest.mark.parametrize("mode",["discard","quiet"])
def test_class_learn_observer_falls_back(mode,monkeypatch):
    s=owner()
    original=sm.GenesisSynapse.learn
    seen=[]
    def observer(self,*a,**kw):
        out=original(self,*a,**kw)
        seen.append(out)
        return out
    monkeypatch.setattr(sm.GenesisSynapse,"learn",observer)
    with private_readback_scope(mode) as (stats,_,_):
        cm._column_learn(s,*events(),f_mod=.7)
    assert stats=={"eligible_calls":0,"fallback_calls":1}
    assert len(seen)==1 and type(seen[0]) is sm.SynOut


@pytest.mark.parametrize("mode",["discard","quiet"])
def test_direct_public_learn_is_not_rewritten_inside_private_scope(mode):
    s=owner()
    original=sm.GenesisSynapse.learn
    with private_readback_scope(mode) as (stats,clone,dispatch):
        with return_site_trace(clone,dispatch,mode) as receipt:
            out=s.learn(*events(),f_mod=.7)
        assert sm.GenesisSynapse.learn is original
    assert type(out) is sm.SynOut
    assert stats=={"eligible_calls":0,"fallback_calls":0}
    assert receipt["other_public_synout_returns"]=={"active":1}
    assert receipt["other_synout_host_reads"]==2
