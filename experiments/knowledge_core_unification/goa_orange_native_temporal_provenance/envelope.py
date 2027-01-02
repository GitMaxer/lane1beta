"""N25: current page-revision record versus native clock provenance.

A Page.event key is a stored revision reference, NOT a per-role historical
acquisition event or physical-clock proof. No source mapping, decoder or tick.
Only a current exact N23/G05 native selection can issue this diagnostic.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json,weakref
from ..goa_orange_native_prepared_compatibility.adapter import PreparedNativeCompatibility,CompatibilitySelection
from ..goa_orange_reading.reading import _activation_pin
from ziwago.memory.native_knowledge_core import Activation,ROLES,digest
import numpy as np


def split_event(key):
    if type(key)is not str or len(key)>128:raise ValueError('bounded stock Event key required')
    fields=key.split(':')
    if len(fields)!=3:raise ValueError('malformed stored Event key')
    tick,zone,source=fields
    if (not tick.isascii() or not zone.isascii() or not tick.isdecimal() or not zone.isdecimal()
            or str(int(tick))!=tick or str(int(zone))!=zone
            or len(source)!=64 or set(source)-set('0123456789abcdef')):
        raise ValueError('noncanonical stored Event key')
    return int(tick),int(zone),source


@dataclass(frozen=True)
class TemporalRoleRecord:
    role:str
    page_key:str
    page_revision:int
    page_sha:str
    field_sha:str
    lane_sha:str
    page_zone:int
    page_revision_event_key:str
    page_event_tick_label:int
    page_event_zone:int
    page_event_source_sha:str
    role_record_origin:str
    # At revision zero this is the full-page acquisition record label only;
    # after any partial update the per-role origin cannot be reconstructed.
    full_page_birth_tick_label:int|None
    role_physical_acquisition_tick:int|None=field(default=None,init=False)
    physical_clock_incarnation:str|None=field(default=None,init=False)
    physical_origin_qualified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True,eq=False)
class TemporalEnvelope:
    bank_version:int
    bank_revision:int
    bank_fingerprint:str
    context_epoch:int
    selection_pin:str
    selection_lineage:str
    origin_activation_source:str
    origin_activation_pin:str
    native_lease_source:str
    roles:tuple
    native_observe_mode:str
    native_observed_windows:int
    physical_resonance_ticks:tuple
    owner_binding:str='current_call_local_coordinator_only'
    physical_clock_status:str='unqualified_no_clock_incarnation'
    physical_clock_incarnation:str|None=field(default=None,init=False)
    physical_origin_qualified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class TemporalComparison:
    status:str
    same_page_event:bool|None
    same_tick_label:bool|None
    physical_time_order:str='incomparable_unverified_clock_incarnation'
    execution_permitted:bool=field(default=False,init=False)


class TemporalProvenanceSession:
    """An exact current N23 coordinator, no third-party receipt input.

    Capture invokes only N23's existing observe-only scope with *no window*.
    It deliberately does not infer a clock ID from owner object, bank hash,
    view epoch, numeric tick, or archive seed. Those are different domains.
    """
    def __init__(self,coordinator):
        if type(coordinator)is not PreparedNativeCompatibility:raise ValueError('exact N23 coordinator required')
        self._c=coordinator;self._issued=weakref.WeakKeyDictionary()

    def _live(self,adapter,compat,activation):
        self._c._guard(adapter)
        if (type(compat)is not CompatibilitySelection or compat not in self._c._issued
                or compat.selection.status!='candidate_only' or compat.selection.prepared is None
                or type(activation)is not Activation or _activation_pin(activation)!=compat.activation_pin):
            raise ValueError('exact current issued compatibility selection and activation required')
        self._c.reader.qualify_results(*compat.receipts,activation=activation)
        read=compat.selection.prepared;h=adapter.validate(read.lease)
        # Whole current stock page census, reject malformed or internally
        # inconsistent archived event labels. This is data validation, not
        # authentication of event provenance (from_state lacks that proof).
        pages={p.key:p for p in adapter.bank.pages};labels={};seen=set()
        for p in pages.values():
            t,z,s=split_event(p.event)
            if z!=p.zone or s!=p.code.fingerprint or t>adapter.bank._last_event_tick[z] or (z,t)in seen:
                raise ValueError('inconsistent stored page Event label')
            seen.add((z,t));labels[p.key]=(t,z,s)
        records=[]
        for i,pin in enumerate(read.role_pins):
            p=pages[pin.key];t,z,s=labels[p.key];sl=adapter.bank.layout.slices[i];lane=np.zeros(64,np.float32);lane[sl]=p.payload[sl]
            if (pin.role,pin.page_revision,pin.page_sha,pin.event,pin.field_sha,pin.zone,pin.lane_sha)!=(ROLES[i],p.revision,p.fingerprint,p.event,digest(p.payload[sl]),p.zone,digest(lane)) or not np.array_equal(h.fields[i],p.payload[sl]):
                raise ValueError('changed exact selected role/page record')
            records.append(TemporalRoleRecord(pin.role,p.key,p.revision,p.fingerprint,pin.field_sha,pin.lane_sha,p.zone,p.event,t,z,s,
                'revision_zero_full_page_record_only' if p.revision==0 else 'role_origin_unrecoverable_after_page_revision',t if p.revision==0 else None))
        self._c._guard(adapter)
        return read,tuple(records)

    def capture(self,adapter,compat,*,activation,budget=1):
        read,roles=self._live(adapter,compat,activation)
        # No user callback and no physical window: the stock Session is
        # genuinely opened/closed read-only, not a synthetic window receipt.
        with self._c.open_observe(adapter,compat,activation=activation,budget=budget)as observed:pass
        if len(observed)!=1 or observed[0].windows or observed[0].mode!='observe' or observed[0].selection_pin!=read.selection_pin or observed[0].role_pins!=read.role_pins:
            raise ValueError('unexpected stock observe output')
        self._c._guard(adapter)
        row=TemporalEnvelope(adapter.bank.VERSION,adapter.bank.revision,adapter.bank.fingerprint(),read.lease.context_epoch,
               read.selection_pin,read.lease.lineage,activation.source,compat.activation_pin,read.source,roles,observed[0].mode,0,())
        self._issued[row]=compat;return row

    def requalify(self,adapter,envelope,*,activation):
        if type(envelope)is not TemporalEnvelope or envelope not in self._issued:
            raise ValueError('foreign or detached temporal envelope')
        read,records=self._live(adapter,self._issued[envelope],activation)
        if (envelope.roles!=records or envelope.selection_pin!=read.selection_pin or envelope.bank_fingerprint!=adapter.bank.fingerprint()
                or envelope.context_epoch!=read.lease.context_epoch):raise ValueError('changed temporal envelope')
        return envelope

    def compare(self,adapter,left,left_role,right,right_role,*,activation):
        if (type(left)is not TemporalEnvelope or type(right)is not TemporalEnvelope or left not in self._issued or right not in self._issued):
            return TemporalComparison('incomparable_unbound_owner_clock',None,None)
        self.requalify(adapter,left,activation=activation);self.requalify(adapter,right,activation=activation)
        if left_role not in ROLES or right_role not in ROLES:raise ValueError('typed role required')
        a=left.roles[ROLES.index(left_role)];b=right.roles[ROLES.index(right_role)]
        same=(a.page_key,a.page_revision,a.page_revision_event_key)==(b.page_key,b.page_revision,b.page_revision_event_key)
        tick=a.page_event_tick_label==b.page_event_tick_label
        return TemporalComparison('same_current_page_record'if same else 'distinct_event_records_same_tick_label'if tick else 'distinct_record_labels',same,tick)


def archived_windows(raw):
    """Detached historical N1 role receipt schema diagnostic, NOT live auth.

    No clock identity can be recovered by looking at integer tick labels.
    Window-relative ordering is checked locally; acquisition versus resonance
    physical clock comparison is explicitly absent.
    """
    data=json.loads(raw);rows=[]
    for r in data['rows']:
        for case in r['cases']:
            receipt=case['receipt'];pins=receipt['role_pins']
            if receipt['execution_permitted'] or receipt['native_utility_qualified']:raise ValueError('unexpected historical receipt authority')
            for w in receipt['windows']:
                prior=w['start'];seen=set()
                for e in w['exposures']:
                    p=pins[e['role_index']];tick,z,source=split_event(p['event'])
                    if z!=p['zone'] or not w['start']<e['tick']<=w['start']+w['ticks'] or e['tick']<prior or (e['tick'],z)in seen:raise ValueError('invalid archived local labels')
                    prior=e['tick'];seen.add((e['tick'],z))
                    rows.append(dict(experiment_seed=r['seed'],prompt=case['prompt'],role=p['role'],page=p['key'],page_event=p['event'],page_event_tick_label=tick,
                                     window_position=w['position'],window_start=w['start'],window_ticks=w['ticks'],resonance_tick_label=e['tick'],
                                     physical_clock_incarnation=None,physical_time_order='incomparable_unverified_clock_incarnation',execution_permitted=False))
    return dict(archive_sha256=sha256(raw).hexdigest(),rows=rows,execution_permitted=False)
