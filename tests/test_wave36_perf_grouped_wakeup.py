"""Independent scalar comparison of mixed-age CPU analytic wakeups."""
import copy
from unittest.mock import patch
import pytest
import torch
from ziwago.core.multirate import MinicolumnStateHierarchy, TIER_COLD, TIER_HOT
from test_wave35_perf_wakeup import Reference, fixture, same, versions

@pytest.mark.parametrize('n', [512,1024,1025])
@pytest.mark.parametrize('case', ['interleaved','contiguous','partial','unknown','mixed_tiers','singleton','nonfinite','alias','elapsed_clamp'])
def test_grouped_native_tick_exact(n,case):
    a,args=fixture(MinicolumnStateHierarchy,n,16);b,_=fixture(Reference,n,16)
    x=torch.ones(1,n);v,ad,*g=args
    for o in (a,b):
        if case in {'interleaved','partial','unknown','mixed_tiers','nonfinite','alias'}:
            o.tile_t_sleep[::2]=1
        elif case=='contiguous': o.tile_t_sleep[:o.n_tiles//2]=1
        elif case=='singleton': o.tile_t_sleep.copy_(torch.arange(o.n_tiles))
        elif case=='elapsed_clamp': o.tile_t_sleep[::2]=10;o.tile_t_sleep[1::2]=11
        if case=='partial':x[:,:64]=0
        elif case=='unknown':o.tile_sleep_conductances_known[0:2]=False
        elif case=='mixed_tiers':o.tile_tier[0:2]=TIER_HOT
        elif case=='nonfinite':o.v_sleep.view(torch.int32)[0]=0x7FC00001
        elif case=='alias':o.pending_wakeup_v=o.v_sleep
        o.adapt_sleep[::11]=-0.
    host=a._tier_host_values(x[0],x[0]);assert a._same_age_wakeup(host,10) is None
    plan=a._grouped_wakeup(host,10)
    assert bool(plan)==(case not in {'nonfinite','alias'} and not (case=='singleton' and n<128))
    if case=='partial':assert all(i>=4 for i in plan)
    if case in {'unknown','mixed_tiers'}: assert not any(i<2 for i in plan)
    if case=='singleton':
        # Distinct future anchors coalesce to elapsed=1 under established max(1, dt).
        assert min(plan)>=9
    va,vb=versions(a),versions(b)
    ra=a.update_tiers(10,x,x,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2]);rb=b.update_tiers(10,x,x,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2])
    same(ra,rb);same(vars(a),vars(b))
    assert {k:x-va[k] for k,x in versions(a).items()}=={k:x-vb[k] for k,x in versions(b).items()}
    xa,xb=v.clone(),v.clone();ya,yb=ad.clone(),ad.clone()
    assert a.apply_pending_wakeup(xa,ya)==b.apply_pending_wakeup(xb,yb)
    same(xa,xb);same(ya,yb);same(vars(a),vars(b))


def test_grouped_exception_preserves_prior_publications():
    a,args=fixture(MinicolumnStateHierarchy,512);b,_=fixture(Reference,512)
    x=torch.ones(1,512);v,ad,*g=args
    for o in (a,b):
        o.tile_tier[0]=TIER_HOT;o.tile_t_sleep[::2]=1;o.tau_m=0.
    host=a._tier_host_values(x[0],x[0]);assert a._grouped_wakeup(host,10)=={}
    for o in (a,b):
        with pytest.raises(ValueError,match='tau_m must be finite and positive'):
            o.update_tiers(10,x,x,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2])
    same(vars(a),vars(b))


def test_actual_column_step_grouped_wakeup_exact():
    from ziwago.config import USSynapseCfg, USNeuronCfg, ZoneCfg
    from ziwago.cortex.column import CorticalColumn
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from ziwago.organism.trainer_handoff import data_sha256
    col=CorticalColumn(ZoneCfg(name='SENS',g=.5,n_neurons=256,n_pv=16,n_sst=16,n_vip=8),
        256,256,USNeuronCfg(stochastic=False),USSynapseCfg(density=1.),seed=73,collect_telemetry=True)
    col.reset_state(1,device='cpu')
    for syn in (col.w_ff,col.w_fb,col.w_rec): syn.enable_scaffold=True;syn.externally_clocked=True
    h=col.minicolumn_hierarchy
    h.tile_tier.fill_(TIER_COLD);h.tile_t_sleep[::2]=1;h.tile_sleep_conductances_known.fill_(True)
    h.wake_threshold=-1.
    ref=copy.deepcopy(col);ctx=dict(clock_tick=10,learning_enabled=False,a1_gain=1.,is_sleep_tick=False)
    col._mod_ctx=ctx.copy();ref._mod_ctx=ctx.copy();x=torch.ones(1,256);fb=torch.ones(1,256)
    with patch.object(MinicolumnStateHierarchy,'_grouped_wakeup', lambda self,host,tick:{}):
        a=ref.step(x,fb,f_mod=.5,vip_mod=.2,learn=False)
    orig=MinicolumnStateHierarchy._grouped_wakeup;used=[]
    def monitor(self,host,tick):
        result=orig(self,host,tick);used.append(len(result));return result
    with patch.object(MinicolumnStateHierarchy,'_grouped_wakeup',monitor):
        b=col.step(x,fb,f_mod=.5,vip_mod=.2,learn=False)
    assert used==[16]
    for k in ('s','error','l5_drive','v_s','ca','rate_d','formal_l5_drive'):same(getattr(a,k),getattr(b,k))
    assert data_sha256(export_runtime_tree(col))==data_sha256(export_runtime_tree(ref))


def test_residency_rejects_external_overlapping_storage_before_move():
    from ziwago.cortex.column_accelerator import resident_synapses
    from test_column_accelerator import _column
    col=_column();rec=col.w_rec;original=rec.w_slow
    # Separate storage wrappers and starting pointers, overlapping ranges.
    raw=bytearray(20)
    rec.external_a=torch.frombuffer(raw,dtype=torch.float32,count=4)
    rec.external_b=torch.frombuffer(raw,dtype=torch.float32,count=4,offset=4)
    aa,bb=rec.external_a,rec.external_b
    assert aa.untyped_storage().data_ptr()!=bb.untyped_storage().data_ptr()
    with pytest.raises(ValueError,match='storage ranges overlap'):
        with resident_synapses([col], 'cpu', paths=('w_rec',)):
            pytest.fail('overlapping state must not be staged independently')
    assert rec.w_slow is original and rec.external_a is aa and rec.external_b is bb
    aa[1]=7.;assert bb[0].item()==7.
    # Adjacent non-overlapping wrappers are valid and no busy-state leaked.
    rec.external_b=torch.frombuffer(bytearray(16),dtype=torch.float32,count=4)
    with resident_synapses([col], 'cpu', paths=('w_rec',)) as stats:
        assert rec.w_slow is not original
    assert rec.w_slow is original and stats['written_bytes']==0
