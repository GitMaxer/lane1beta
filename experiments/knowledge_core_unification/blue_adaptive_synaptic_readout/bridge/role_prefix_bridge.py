"""One causal pre-decode diagnostic bridge: RACR lease + ordered trace + ASAP.

This does not choose an operation. Native utility is unqualified; the
synthetic ASAP model cannot consume these observations. No additional HKB
copy, role authority, decoder call, score, or future route is created.
"""
from __future__ import annotations
from hashlib import sha256
import math
import numpy as np
from temporal_readout import Tape,encode,stream_moment,project_ca3,ROLE_NAMES
from physical_window_extension import Bits,PrefixReceipt
from role_window import RoleAdmission,AddressPin

DTYPE={'torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8',
       'torch.int32':'<i4','torch.bool':'?','torch.uint8':'u1'}

def array(b):
    if b is None:return None
    if not isinstance(b,Bits):raise TypeError('exact immutable physical bytes required')
    a=np.frombuffer(b.data,dtype=np.dtype(DTYPE.get(b.dtype,b.dtype))).reshape(b.shape)
    if not np.isfinite(a).all():raise ValueError('invalid native observation')
    return a

def address(a):
    if not isinstance(a,AddressPin):raise ValueError('exact role address required')
    return dict(role=a.role,record=a.record,page_revision=a.page_revision,page_sha=a.page_sha,event=a.event,field_sha=a.field_sha)

def observe(admission:RoleAdmission,prefix:PrefixReceipt,*,limit=8,ca3=None,ca3_axis=None):
    if type(admission) is not RoleAdmission or type(prefix) is not PrefixReceipt:
        raise TypeError('role admission and physical prefix required')
    if not (admission.input_source==admission.lease_source==admission.activation_source==prefix.source
            and admission.bank==prefix.bank and admission.revision==prefix.revision
            and admission.ca3==prefix.ca3 and admission.start==prefix.start and admission.position==prefix.position):
        raise ValueError('source/lease/ZAP/clock mismatch; do not relabel an activation')
    if prefix.resonances:raise ValueError('RACR does not have whole-page score metadata')
    if type(limit) is not int or not len(prefix.frames)<limit<=16:raise ValueError('remaining physical budget')
    # Only the existing immutable routes are considered. A candidate is not
    # a promise of future zone activity or future permission.
    def key(r):return r.zone,r.address.record,r.address.role,r.tile,r.geometry.sha,r.original_weight
    pins={key(r):r for r in admission.routes}
    if len(pins)!=len(admission.routes) or any(r.zone not in admission.active_zones for r in admission.routes):
        raise ValueError('invalid original role route inventory')
    tick_by={f.tick:f for f in prefix.frames}
    positive=set();last_energy={};dose={};direct=zero=0;slots=set()
    for d in prefix.deliveries:
        k=(d.zone,d.record,d.kind,d.tile,d.geometry.sha,d.original_weight)
        if k not in pins or d.applied_weight!=d.original_weight or d.source!=prefix.source:
            raise ValueError('non-leased or changed-weight delivery')
        slot=(d.tick,d.zone)
        if slot in slots or d.tick not in tick_by or d.zone not in tick_by[d.tick].active:
            raise ValueError('actual tick/zone provenance mismatch')
        slots.add(slot);last_energy[d.zone]=d.current_energy
        x=array(d.base).astype(np.float64);y=array(d.afferent).astype(np.float64);delta=array(d.actual_delta).astype(np.float64)
        if not np.array_equal(y-x,delta) or abs(float(np.linalg.norm(delta))-d.measured_delta_norm)>1e-8:
            raise ValueError('actual physical delta mismatch')
        if d.requested_dose>0:
            if d.measured_delta_norm<=0 or d.afferent==d.base:raise ValueError('nonphysical positive dose')
            direct+=1;positive.add(k);dose[k]=dose.get(k,0)+d.requested_dose
        else:zero+=1
    # Role metadata is attached only to observed positive actual direct
    # deliveries on the actual tick and zone. Recurrence-only mass is not a
    # direct role event. No missing afferent/tag is converted into zero.
    tape=[];roles=[];tagged=0;missing=0
    delivered_by_slot={(d.tick,d.zone):d for d in prefix.deliveries if d.requested_dose>0}
    for f in prefix.frames:
        ff=array(f.actual_afferents);mesh=array(f.mesh);tags=array(f.final_source)
        if ff is None or mesh is None or tags is None:
            missing+=1;continue
        if ff.ndim!=3 or ff.shape[1:]!=(1,64) or mesh.shape!=tags.shape:
            raise ValueError('unsupported actual frame geometry')
        local=np.zeros(ff.shape[0],dtype=np.float64);r=np.full(ff.shape[0],-1,dtype=np.int8)
        for z in range(len(local)):
            local[z]=float(mesh[tags==z].sum())
            d=delivered_by_slot.get((f.tick,z))
            if d is not None:
                if ff[z].tobytes()!=d.afferent.data:raise ValueError('native basal capture differs from delivery')
                if local[z]>0:
                    if d.kind not in ROLE_NAMES:raise ValueError('unknown direct role')
                    r[z]=ROLE_NAMES.index(d.kind);tagged+=1
        tape.append(local[:,None]*ff[:,0].astype(np.float64));roles.append(r)
    p=None
    if (ca3 is None)!=(ca3_axis is None):raise ValueError('CA3 context requires real vector and fixed axis')
    if ca3 is not None:
        v=np.asarray(ca3,dtype='<f4').reshape(-1)
        if v.shape!=(64,) or sha256(v.tobytes()).hexdigest()!=prefix.ca3:
            raise ValueError('raw CA3 context not equal to original window hash')
        p=project_ca3(v,np.asarray(ca3_axis))
    if missing==0 and tape:
        t=Tape(np.stack(tape),np.stack(roles),tuple(f.tick for f in prefix.frames),p)
        moment,storage=stream_moment(t);rc=encode(t,'role_context')
        features=dict(available=True,width=64,moment_sha=sha256(moment.tobytes()).hexdigest(),
                      moment_l2=float(np.linalg.norm(moment)),role_context_sha=sha256(rc.tobytes()).hexdigest(),
                      role_context_l2=float(np.linalg.norm(rc)),storage=storage,tagged_role_events=tagged)
    else:
        features=dict(available=False,missing_physical_frames=missing,width=None,reason='missing real basal capture or final mesh tag')
    return dict(schema='blue.role_prefix.no_native_utility.v1',source=prefix.source,lease=admission.lineage,
        bank=prefix.bank,revision=prefix.revision,epoch=admission.context_epoch,position=prefix.position,
        start=prefix.start,boundary=prefix.boundary,planned_remaining_ticks=limit-len(prefix.frames),
        numeric_ca3_available=p is not None,compact_temporal_diagnostics=features,
        direct_positive_deliveries=direct,source_fallback_deliveries=0,zero_dose_deliveries=zero,
        deferred=[address(a) for a in admission.deferred],
        candidates=[dict(address=address(r.address),zone=r.zone,tile=r.tile,geometry_sha=r.geometry.sha,
                        original_weight=r.original_weight,lease_authorized=True,previous_positive=k in positive,
                        actual_prior_dose=dose.get(k,0.),last_observed_energy=last_energy.get(r.zone),
                        next_naturally_active_unknown=True) for k,r in pins.items()],
        native_utility_qualified=False,action=None,reason='no qualified native paired continuation utility; diagnostics only')
