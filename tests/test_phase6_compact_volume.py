"""Compact sources, full physical fields; never change native default routing."""
from copy import deepcopy
import random

import pytest
import torch

from ziwago.chemistry.volume import VolumeTransmission
from ziwago.organism.integrated import IntegratedOrganism
from ziwago.organism.trainer_handoff import data_sha256
from nightlab_native_fixtures import fixture, son_fixture

FIELDS = ('no', 'h2s', 'ecb_field', 'attract_dur', 'last_eject')


def same(a, b):
    for key in FIELDS:
        x, y = getattr(a, key), getattr(b, key)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), key


@pytest.mark.parametrize('width,nz', [(32, 4), (128, 6), (1024, 16)])
@pytest.mark.parametrize('seed', [17, 29, 53])
def test_full_state_exact_compact_native_fields(width, nz, seed):
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    dense = VolumeTransmission(nz*width)
    dense.no.fill_(.3); dense.h2s.fill_(.6); dense.ecb_field.fill_(.7); dense.attract_dur.fill_(200)
    compact = deepcopy(dense)
    for t in range(32):
        ids = tuple(rng.sample(range(nz), rng.randrange(1, nz))) if t else (2,)
        ca = torch.rand(1, len(ids), width, generator=g)
        sp = torch.rand(1, len(ids), width, generator=g)
        ca[..., 2] = torch.finfo(torch.float32).tiny; sp[..., 2] = torch.finfo(torch.float32).tiny
        ca[..., 0] = 4.; sp[..., 3] = 1.
        if t % 7 == 6: ca.zero_(); sp.zero_()
        full_ca = torch.zeros(1, nz, width); full_ca[:, ids] = ca
        full_sp = torch.zeros_like(full_ca); full_sp[:, ids] = sp
        dt = (.25, 1., 3., 1e-5)[t%4]
        # Avoid clock-stall in intentionally tiny dt steps if active durations
        # are too large; a separate test checks that failure atomicity.
        if t%4 == 3: sp.zero_(); full_sp.zero_()
        dense.step(full_ca.flatten(1), full_sp.flatten(1), dt)
        compact.step(ca.flatten(1), sp.flatten(1), dt, source_zones=ids, source_zone_width=width)
        same(dense, compact)
        if t == 0:
            passive = width*2-1
            assert compact.no[passive] > .3 * torch.exp(torch.tensor(-dt/dense.tau_no))
            assert compact.attract_dur[passive] == 0 and compact.last_eject[passive] == 0
            assert compact.h2s[passive] < .6


@pytest.mark.parametrize('scenario', ['bad_zones', 'bad_width', 'missing_width', 'bad_dtype', 'batch',
                                      'nonfinite', 'bad_kernel', 'bad_field', 'clock_stall', 'gradient'])
def test_compact_rejection_before_any_field_write(scenario):
    v = VolumeTransmission(128)
    ca = torch.ones(1, 32); sp = torch.ones_like(ca)
    kw = dict(source_zones=(2,), source_zone_width=32)
    dt = 1.
    if scenario == 'bad_zones': kw['source_zones'] = (True,)
    if scenario == 'bad_width': kw['source_zone_width'] = 32.
    if scenario == 'missing_width': kw.pop('source_zone_width')
    if scenario == 'bad_dtype': ca=ca.half();sp=sp.half()
    if scenario == 'batch': ca=ca.expand(2,-1).clone(); sp=sp.expand_as(ca).clone()
    if scenario == 'nonfinite': ca[0,0]=float('nan')
    if scenario == 'bad_kernel': v.kernel[0]=-1.
    if scenario == 'bad_field': v.h2s[0]=-1.
    if scenario == 'clock_stall': v.attract_dur[64]=1e8
    if scenario == 'gradient': ca.requires_grad_(True)
    old = {key:getattr(v,key) for key in FIELDS}
    snapshot=data_sha256(old)
    with pytest.raises(ValueError): v.step(ca,sp,dt,**kw)
    assert all(getattr(v,key) is value for key,value in old.items())
    assert data_sha256(old)==snapshot


@pytest.mark.parametrize('seed', [17, 29, 53])
@pytest.mark.parametrize('learning', [False, True])
@pytest.mark.parametrize('h2s_enabled', [False, True])
@pytest.mark.parametrize('zones', [3, 6])
def test_full_native_tick_owner_state_compact_exact(monkeypatch, seed, learning, h2s_enabled, zones):
    original_distribute = IntegratedOrganism._distribute_volume_fields
    original_step = VolumeTransmission.step
    def run(compact):
        core = (fixture(seed, capacitance=.1, ff_strength=2., dwell=3)
                if zones==3 else son_fixture(seed))
        core.learning_enabled=learning; core.life.learning_enabled=learning
        core.life.cfg.volume_h2s_nmda_enabled=h2s_enabled
        core.life.volume.h2s.fill_(.6);core.life.volume.ecb_field.fill_(.5)
        core.life.volume.attract_dur.fill_(200.)
        rows = [data_sha256(core.export_runtime_state())]; called=[]
        def dist(self, core, out):
            return original_distribute(self, core, out, compact_sources=compact)
        def step(self, ca, spikes, *a, **k):
            called.append((ca.shape[-1], k.get('source_zones')))
            return original_step(self, ca, spikes, *a, **k)
        with monkeypatch.context() as patch:
            patch.setattr(IntegratedOrganism,'_distribute_volume_fields',dist)
            patch.setattr(VolumeTransmission,'step',step)
            routes = ([0,1],[1,2],[0,2],[2,1]) if zones==3 else ([0,5],[1,4],[0,3],[2,5])
            for i, ids in enumerate(routes):
                x=torch.linspace(.05,.4,64)*(i+1)
                out=core.life.tick(core,x,route_lock_ids=ids)
                rows.append(data_sha256((core.export_runtime_state(),out.combined_spikes,
                                          out.spike_count_window,torch.get_rng_state())))
        assert len(called)==4
        assert all(w==256 and z is not None for w,z in called) if compact else all(w==zones*128 and z is None for w,z in called)
        return rows
    assert run(False) == run(True)


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('tau', [60000., 1e300])
def test_compact_fp32_amp_and_exceptional_kinetics(amp, tau):
    dense = VolumeTransmission(128, h2s_tau=tau)
    compact = deepcopy(dense)
    ca = torch.zeros(1, 32); ca[0,0]=2.;ca[0,1]=1e-8
    sp = torch.ones_like(ca);sp[0,1]=1e-8
    ca_full=torch.zeros(1,128);ca_full[:,64:96]=ca
    sp_full=torch.zeros_like(ca_full);sp_full[:,64:96]=sp
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        for dt in (1.,.125,7.):
            dense.step(ca_full,sp_full,dt)
            compact.step(ca,sp,dt,source_zones=(2,),source_zone_width=32)
            same(dense,compact)
