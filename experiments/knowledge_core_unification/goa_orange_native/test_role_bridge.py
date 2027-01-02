"""Synthetic owner/frame unit tests; do not treat as physical evidence."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import json
import pytest
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, HarmonicCode, Event, Layout, ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory import native_knowledge_port as port
from .role_bridge import prepare_native_read, open_native_read, _audit_window, ReadAuditError

ATLAS='a'*64


class Owner:
    def __init__(self,zones):
        self.moe_cortex=SimpleNamespace(n_columns=zones,columns=[],_last_col_spikes={})


def acquire(bank,key,seed,tick,zone=0):
    rng=np.random.default_rng(seed)
    h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])
    p=bank.plan(h,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones)
    # Synthetic Event strictly for component contract fixtures.
    assert bank.acquire(key,h,p,Event(h.fingerprint,tick,zone,1,1,.9,True))
    return h


def fixture(width=256,zones=2):
    owner=Owner(zones);bank=NativeKnowledgeCore(zones,Layout(width=width))
    for i,role in enumerate(ROLES):
        acquire(bank,role,123+i,i+1,i%zones)
    view=CoordinateView(owner,bank);a=NKB2GeometryPort(owner,bank,view)
    refs=tuple(view.address(r,r) for r in ROLES)
    return a,refs


@pytest.mark.parametrize('width',[256,512])
def test_exact_lease_pins_role_local_64d_no_hkb_or_zap_change(width):
    a,refs=fixture(width);bank=a.bank;before=bank.fingerprint()
    r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    assert r.source==r.lease.h.fingerprint and len(np.concatenate(r.lease.h.fields))==64
    for i,p in enumerate(r.role_pins):
        page=next(x for x in bank.pages if x.key==ROLES[i]);field=page.payload[bank.layout.slices[i]]
        assert p.role==p.key==ROLES[i] and p.page_sha==page.fingerprint and p.event==page.event
        assert p.zone==i%2 and p.page_revision==0 and field.tobytes()==r.lease.h.fields[i].tobytes()
    with open_native_read(a,r,budget=2) as result:
        assert result==[] and port._SESSION.get().owner is a.owner
    assert len(result)==1 and result[0].windows==() and result[0].mode=='observe'
    assert result[0].native_utility_qualified is False and result[0].execution_permitted is False
    assert not hasattr(result[0],'learn_observed') and bank.fingerprint()==before
    assert port._SESSION.get() is None


def test_refuses_foreign_stale_or_altered_selection_and_scope_restores():
    a,refs=fixture();b,other=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    for rows in (refs[::-1],other,refs[:2],[1,2,3]):
        with pytest.raises(ValueError):prepare_native_read(a,rows,atlas_digest=ATLAS)
    with pytest.raises(ValueError):prepare_native_read(a,refs,atlas_digest='wrong')
    for bad in (replace(r,atlas_digest='b'*64),replace(r,source='b'*64),
                replace(r,role_pins=tuple(reversed(r.role_pins))),replace(r,selection_pin='b'*64)):
        with pytest.raises(ReadAuditError):
            with open_native_read(a,bad):pass
    with pytest.raises(ValueError):
        with open_native_read(b,r):pass
    original=port.Window
    with pytest.raises(RuntimeError,match='synthetic diagnostic failure'):
        with open_native_read(a,r) as receipt:
            raise RuntimeError('synthetic diagnostic failure')
    assert receipt==[] and port.Window is original and port._SESSION.get() is None
    a.view.remember_context(refs[2],200)
    with pytest.raises(ValueError):
        with open_native_read(a,r):pass


def test_stale_bank_change_between_prepare_and_open():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    acquire(a.bank,'later',42,4)
    with pytest.raises(ValueError):
        with open_native_read(a,r):pass


def test_no_collapsed_or_unknown_mode_no_invalid_budget():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    for opts in ({'mode':'flat'},{'mode':'B'},{'budget':False},{'budget':3},{'max_gain':.3}):
        with pytest.raises(ValueError):
            with open_native_read(a,r,**opts):pass


def capture(a, read, *, mode='CB', energy=(.9,.9), fit_pairs=()):
    """Use actual native port functions with explicitly synthetic tensors/frames."""
    torch=pytest.importorskip('torch')
    owner=a.owner;zones=a.bank.zones
    owner.chemistry=SimpleNamespace(tick=10,zone_atp=torch.tensor(energy),zone_ado=torch.zeros(zones),
                                    phase='awake',s=SimpleNamespace(ach=.1,ne=.1,da=.1,ht=.1))
    base=torch.ones((1,64));snapshots=[]
    with open_native_read(a,read,mode=mode,budget=zones,fit_pairs=fit_pairs) as receipt:
        with port.knowledge_window(owner,base,0) as win:
            frames=[]
            for t in range(11,15):
                owner.chemistry.tick=t
                for z in range(zones):
                    out=port.local_afferent(owner.moe_cortex,z,base,t)
                    if mode=='observe':assert torch.equal(out,base)
                frames.append(SimpleNamespace(tick_id=t,spikes_by_zone=torch.ones((zones,2,1)),
                                               mesh_activity=torch.ones(3),mesh_final_source=torch.tensor([0,1,0]),
                                               active_zone_ids=tuple(range(zones)),
                                               chemistry=SimpleNamespace(tick_id=t,phase='awake',zone_state=torch.stack((torch.tensor(energy),torch.zeros(zones)),dim=1))))
            win.finish(SimpleNamespace(zone_event_frames=frames))
            snapshots.extend(deepcopy(win.session.windows))
        assert receipt==[]
    return receipt[0],snapshots


def test_read_only_stock_port_and_role_time_join_with_synthetic_frames():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS);before=a.bank.fingerprint()
    no,windows=capture(a,r,mode='observe')
    assert no.count_effective_joins==0 and no.operator_calls==0
    assert len(no.windows)==1 and all(e.status=='zero_dose' for e in no.windows[0].exposures)
    yes,windows=capture(a,r)
    assert yes.count_effective_joins==8 and yes.operator_calls==0
    assert yes.windows[0].joined_roles==ROLES and yes.windows[0].active_pairs==(0,1,2)
    assert all(e.spikes_sha and e.mesh_sha and e.final_source_sha for e in yes.windows[0].exposures)
    assert yes.native_utility_qualified is False and a.bank.fingerprint()==before


def test_metabolic_dormancy_defers_role_and_fit_reorders_only_existing_lanes():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    got,rows=capture(a,r,energy=(.9,.01))
    assert got.windows[0].joined_roles==('object','context')
    assert tuple(x.role for x in got.windows[0].deferred)==('relation',)
    assert got.windows[0].active_pairs==(1,)
    raw,_=capture(a,r)
    fit=((0,'object',.1,1.,1.),(0,'context',.1,2.,1.))
    phase,rows=capture(a,r,fit_pairs=fit)
    assert phase.phase_pin!=raw.phase_pin
    assert phase.windows[0].exposures[0].role.role=='context'
    assert raw.windows[0].exposures[0].role.role=='object'
    assert phase.windows[0].joined_roles==ROLES


@pytest.mark.parametrize('mutation', ['source','fallback','geometry','duplicate','clock','tile','phase','defer','overdose','zero_hash'])
def test_malformed_trace_refused(mutation):
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    _,windows=capture(a,r)
    w=deepcopy(windows[0]);d=w['deliveries'][0]
    if mutation=='source':w['activation_source']='0'*64
    if mutation=='fallback':d['record']='source'
    if mutation=='geometry':d['geometry']='0'*64
    if mutation=='duplicate':w['deliveries'].append(deepcopy(d))
    if mutation=='clock':d['tick']=w['start']
    if mutation=='tile':d['tile']=1
    if mutation=='phase':w['phase_calibrated']=True
    if mutation=='defer':w['deferred'].append({'record':'object','role':'object'})
    if mutation=='overdose':d['dose']=d['base_norm']
    if mutation=='zero_hash':d['dose']=0.
    with pytest.raises(ReadAuditError):_audit_window(a,r,w,'CB',2,.1,None)


def test_missing_native_frame_is_unjoined_not_a_physical_success():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    _,windows=capture(a,r);w=windows[0];w['frames']=[]
    audit=_audit_window(a,r,w,'CB',2,.1,None)
    assert len(audit.exposures)==8 and all(x.status=='unjoined_dose' for x in audit.exposures)
    assert not audit.joined_roles


def test_stock_session_fingerprint_fence_detects_direct_zap_drift_without_revision():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS)
    revision=a.bank.revision;a.bank._gain[0] *= .9
    assert a.bank.revision==revision and a.view.validate(r.lease).fingerprint==r.source
    original=port.Window
    with pytest.raises(ReadAuditError,match='stock session bank/source'):
        with open_native_read(a,r):pytest.fail('stale geometry admitted to physical scope')
    assert port.Window is original and port._SESSION.get() is None


def test_compact_receipt_roundtrip_keeps_one_role_pin_table():
    a,refs=fixture();r=prepare_native_read(a,refs,atlas_digest=ATLAS);receipt,_=capture(a,r)
    tree=json.loads(receipt.wire())
    assert tree['bank_fingerprint']==r.bank_fingerprint and tree['bank_revision']==r.lease.bank_revision
    assert tree['native_utility_qualified'] is False and tree['execution_permitted'] is False
    assert len(tree['role_pins'])==3
    for w in tree['windows']:
        for row in w['exposures']:
            assert 'role' not in row and tree['role_pins'][row['role_index']]['role'] in ROLES
    with pytest.raises(ValueError):replace(receipt,native_utility_qualified=True)
