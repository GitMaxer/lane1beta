"""CPU exact simultaneous wakeup tests including tensor versions and fallback."""
import copy
import struct
import torch
import pytest
from ziwago.core.multirate import MinicolumnStateHierarchy, TIER_COLD, TIER_HOT

class Reference(MinicolumnStateHierarchy):
    # Subclasses retain the original one-tile calculation. Prevent any later
    # optimization from accidentally weakening this independent control.
    def _same_age_wakeup(self, host, tick):
        return None


def same(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and a.shape==b.shape
        assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif type(a) is float: assert struct.pack('d',a)==struct.pack('d',b)
    else: assert a==b


def versions(o): return {k:v._version for k,v in vars(o).items() if isinstance(v,torch.Tensor)}


def fixture(cls,n=1024,tile=16):
    o=cls(n,tile_size=tile,warm_silence_ticks=1,cold_silence_ticks=2)
    rng=torch.Generator().manual_seed(7)
    zeros=torch.zeros(1,n); v=torch.randn((1,n),generator=rng)*2-70
    g=tuple(torch.randn((1,n),generator=rng) for _ in range(3)); ad=torch.randn((1,n),generator=rng)
    for t in (1,2): o.update_tiers(t,zeros,zeros,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2])
    assert (o.tile_tier==TIER_COLD).all()
    return o, (v,ad,*g)


@pytest.mark.parametrize('n,tile', [(64,16),(128,16),(1023,16),(1024,16),(1025,16),(513,7)])
@pytest.mark.parametrize('case', ['normal','signed_zero','nan','staggered','unobserved','partial','alias','external_alias'])
def test_wakeup_state_parity(n,tile,case):
    a,args=fixture(MinicolumnStateHierarchy,n,tile);b,_=fixture(Reference,n,tile)
    active=torch.ones((1,n));v,ad,*g=args
    for o in (a,b):
        if case=='signed_zero':
            o.adapt_sleep[::7]=-0.
            o.g_ampa_sleep[::5]=-0.
        elif case=='nan':
            # Different raw NaN payloads, and infinities, including tail lanes.
            o.v_sleep.view(torch.int32)[::9]=0x7FC00001
            o.g_nmda_sleep.view(torch.int32)[::13]=0x7FC00002
            o.g_ampa_sleep[::7]=float('inf')
            o.adapt_sleep.view(torch.int32)[::17]=0x7FC00003
        elif case=='staggered': o.tile_t_sleep[-1]+=1
        elif case=='unobserved': o.tile_sleep_conductances_known[0]=False
        elif case=='partial': active[:,0:tile]=0
        elif case=='alias': o.pending_wakeup_v=o.v_sleep
        elif case=='external_alias':
            # Different Storage objects, overlapping physical host ranges.
            buf=bytearray((n+1)*4)
            view=torch.frombuffer(buf,dtype=torch.float32,count=n)
            view.copy_(o.v_sleep);o.v_sleep=view
            o.pending_wakeup_v=torch.frombuffer(buf,dtype=torch.float32,count=n,offset=4)
    host=a._tier_host_values(active[0],active[0]);batch=a._same_age_wakeup(host,10)
    expected=(a.n_tiles>=8 and case in {'normal','signed_zero'})
    assert (batch is not None)==expected
    va,vb=versions(a),versions(b)
    ra=a.update_tiers(10,active,active,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2])
    rb=b.update_tiers(10,active,active,v,ad,g_ampa=g[0],g_nmda=g[1],g_gaba=g[2])
    same(ra,rb);same(vars(a),vars(b))
    assert {k:x-va[k] for k,x in versions(a).items()}=={k:x-vb[k] for k,x in versions(b).items()}
    # Actual explicit pending apply() remains independently reversible and exact.
    xa,xb=v.clone(),v.clone();ya,yb=ad.clone(),ad.clone()
    assert a.apply_pending_wakeup(xa,ya)==b.apply_pending_wakeup(xb,yb)
    same(xa,xb);same(ya,yb);same(vars(a),vars(b))


def test_actual_column_step_same_age_wake_exact():
    from unittest.mock import patch
    from ziwago.config import USSynapseCfg, USNeuronCfg, ZoneCfg
    from ziwago.cortex.column import CorticalColumn
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from ziwago.organism.trainer_handoff import data_sha256
    col=CorticalColumn(ZoneCfg(name='SENS',g=.5,n_neurons=128,n_pv=16,n_sst=16,n_vip=8),
        128,128,USNeuronCfg(stochastic=False),USSynapseCfg(density=1.),seed=73,collect_telemetry=True)
    col.reset_state(1,device='cpu')
    for syn in (col.w_ff,col.w_fb,col.w_rec): syn.enable_scaffold=True;syn.externally_clocked=True
    h=col.minicolumn_hierarchy
    h.tile_tier.fill_(TIER_COLD);h.tile_t_sleep.fill_(0);h.tile_sleep_conductances_known.fill_(True)
    # Deliberately force the engineering fixture through simultaneous wakeup;
    # no change to default physiological threshold or actual native checkpoint.
    h.wake_threshold=-1.
    ref=copy.deepcopy(col)
    ctx=dict(clock_tick=10,learning_enabled=False,a1_gain=1.,is_sleep_tick=False)
    col._mod_ctx=ctx.copy();ref._mod_ctx=ctx.copy()
    x=torch.ones(1,128);fb=torch.ones(1,128)
    with patch.object(MinicolumnStateHierarchy,'_same_age_wakeup', lambda self,host,tick:None):
        a=ref.step(x,fb,f_mod=.5,vip_mod=.2,learn=False)
    orig=MinicolumnStateHierarchy._same_age_wakeup;used=[]
    def monitor(self,host,tick):
        result=orig(self,host,tick);used.append(result is not None);return result
    with patch.object(MinicolumnStateHierarchy,'_same_age_wakeup',monitor):
        b=col.step(x,fb,f_mod=.5,vip_mod=.2,learn=False)
    assert used==[True]
    for k in ('s','error','l5_drive','v_s','ca','rate_d','formal_l5_drive'):
        same(getattr(a,k),getattr(b,k))
    assert data_sha256(export_runtime_tree(col))==data_sha256(export_runtime_tree(ref))
