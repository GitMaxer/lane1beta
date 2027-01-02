"""Explicit one-time bounded canonical integrity admission for actual HKB Map.

Owner-side optional integrity boundary, NOT default query-time global scan.
No second graph/fact store: only streaming hashes, bounded sorted entity-key
references, per-scope SHA states and weak identity registry metadata.
Assumes trusted immutable process after admission; cannot authenticate
against arbitrary same-process mutation or establish empirical source truth.
"""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from weakref import WeakKeyDictionary,ref
import json
from .hkb_direct import HKBReadBinding,PINNED_CORE_SHA256,_binding_current
from .law_catalog import MAX_WORK

_FIELDS=('entities','roles','facts','schema','records','index','scope_versions')
_ROLE_FIELDS=('name','domain','target','functional')
_FACT_FIELDS=('key','scope','subject','role','obj','source','origin')
_HARD_FIELD=8192
_MAX_ADMISSION_WORK=300_000_000

@dataclass(frozen=True)
class CanonicalAdmissionBudget:
    max_work_units:int=30_000_000
    max_hash_bytes:int=32_000_000
    max_entities:int=100_000
    max_roles:int=512
    max_records:int=100_000
    max_index_slots:int=100_000
    max_scopes:int=4096
    max_field_chars:int=1024
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in vars(self).values()) or (
            self.max_work_units>_MAX_ADMISSION_WORK or self.max_hash_bytes>256_000_000 or
            self.max_entities>1_000_000 or self.max_roles>4096 or self.max_records>1_000_000 or
            self.max_index_slots>1_000_000 or self.max_scopes>65_536 or self.max_field_chars>_HARD_FIELD):
            raise ValueError('explicit bounded canonical Map admission limits required')

@dataclass(frozen=True)
class CanonicalShape:
    entities:int
    roles:int
    records:int
    index_slots:int
    scopes:int

@dataclass(frozen=True)
class CanonicalAdmissionCost:
    identity:int=0
    shape:int=0
    field_chars:int=0
    sorting:int=0
    record_checks:int=0
    index_checks:int=0
    scope_states:int=0
    digest_bytes:int=0
    @property
    def work_units(self):return sum(vars(self).values())
    @property
    def hash_bytes(self):return self.digest_bytes

class _Limit(Exception):pass
class _Invalid(Exception):pass
class _Meter:
    def __init__(self,limits):self.limits=limits;self.c={k:0 for k in vars(CanonicalAdmissionCost())};self.work=0
    def pay(self,k,n=1):
        if type(n)is not int or n<0:raise _Invalid('invalid_work')
        if self.work+n>self.limits.max_work_units:raise _Limit('admission_work_budget')
        if k=='digest_bytes' and self.c[k]+n>self.limits.max_hash_bytes:raise _Limit('admission_hash_byte_budget')
        self.work+=n;self.c[k]+=n
    def feed(self,h,raw):
        self.pay('digest_bytes',len(raw));h.update(raw)

@dataclass(frozen=True,eq=False)
class CanonicalMapLease:
    owner:str
    generation:str
    shape:CanonicalShape
    # Public data are descriptive, never proof of issuance. Registry identity
    # must match an independently stored immutable pin.

@dataclass(frozen=True)
class _LeasePin:
    owner:str
    generation:str
    shape:CanonicalShape
    world_ref:object
    binding_ref:object
    ids:tuple[int,...]
    classes:tuple[type,type]

_ISSUED=WeakKeyDictionary()

@dataclass(frozen=True)
class CanonicalAdmissionResult:
    status:str
    reason:str
    lease:CanonicalMapLease|None
    shape:CanonicalShape|None
    canonical_version_verified:bool
    scope_hashes_verified:bool
    index_integrity_verified:bool
    cost:CanonicalAdmissionCost
    execution_permitted:bool=False
    write_permitted:bool=False
    empirical_independence:bool=False
    @property
    def work_units(self):return self.cost.work_units

@dataclass(frozen=True)
class CanonicalLeaseCheck:
    ok:bool
    status:str
    reason:str
    work_units:int
    execution_permitted:bool=False

@dataclass(frozen=True)
class AdmittedObservedRead:
    status:str
    reason:str
    result:object|None
    lease_verified:bool
    charged:int
    execution_permitted:bool=False
    write_permitted:bool=False


def _text(x,m):
    if type(x)is not str:raise _Invalid('nonexact_canonical_text')
    if len(x)>m.limits.max_field_chars:raise _Limit('admission_field_char_budget')
    m.pay('field_chars',len(x)+1)
    if not x.strip():raise _Invalid('empty_canonical_text')

def _hash(x):
    return type(x)is str and len(x)==64 and all(ch in '0123456789abcdef' for ch in x)

def _json(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')

def _actual_classes(binding,w):
    if (type(binding)is not HKBReadBinding or binding.source_sha256!=PINNED_CORE_SHA256 or not _binding_current(binding) or type(w)is not binding.map_type):raise _Invalid('unissued_or_nonexact_HKB_Map')
    gl=binding.read_fn.__globals__;F=gl.get('Fact');R=gl.get('Role')
    if type(F)is not type or type(R)is not type:raise _Invalid('missing_exact_HKB_component_classes')
    return F,R

def _shape(w):
    if (type(w.entities)is not MappingProxyType or type(w.roles)is not tuple or type(w.facts)is not tuple or
        type(w.schema)is not MappingProxyType or type(w.records)is not MappingProxyType or type(w.index)is not MappingProxyType or
        type(w.scope_versions)is not MappingProxyType or not _hash(w.version)):
        raise _Invalid('nonexact_Map_container_or_version')
    if type(vars(w))is not dict or len(vars(w))!=len(_FIELDS)+1 or set(vars(w))!=set(_FIELDS)|{'version'}:raise _Invalid('noncanonical_Map_storage_fields')
    out=CanonicalShape(len(w.entities),len(w.roles),len(w.facts),len(w.index),len(w.scope_versions))
    if len(w.schema)!=out.roles or len(w.records)!=out.records:raise _Invalid('schema_or_record_cardinality')
    return out,tuple(id(getattr(w,k)) for k in _FIELDS)

def _preflight(shape,b):
    if (shape.entities>b.max_entities or shape.roles>b.max_roles or shape.records>b.max_records or
        shape.index_slots>b.max_index_slots or shape.scopes>b.max_scopes):raise _Limit('admission_shape_budget')

def _role_values(row,R,m):
    if type(row)is not R:raise _Invalid('nonexact_HKB_Role_type')
    v=vars(row)
    if type(v)is not dict or len(v)!=len(_ROLE_FIELDS) or any(type(k)is not str for k in v) or set(v)!=set(_ROLE_FIELDS):raise _Invalid('noncanonical_role_fields')
    for k in ('name','domain','target'):_text(v[k],m)
    if type(v['functional'])is not bool:raise _Invalid('noncanonical_functional_role')
    return v

def _fact_values(row,F,m):
    if type(row)is not F:raise _Invalid('nonexact_HKB_Fact_type')
    v=vars(row)
    if type(v)is not dict or len(v)!=len(_FACT_FIELDS) or any(type(k)is not str for k in v) or set(v)!=set(_FACT_FIELDS):raise _Invalid('noncanonical_observation_fields')
    for k in _FACT_FIELDS:_text(v[k],m)
    if v['origin']!='observation':raise _Invalid('nonobservation_origin')
    return v

def _stream_verify(w,F,R,shape,m):
    # Exact canonical entity-key sort, only a bounded transient key-reference
    # list; no full entity dictionary, fact or row tuples copied.
    m.pay('sorting',shape.entities*(1+shape.entities.bit_length()))
    keys=[]
    for key,value in w.entities.items():
        m.pay('record_checks');_text(key,m);_text(value,m);keys.append(key)
    keys.sort()
    canonical=sha256();m.feed(canonical,b'{"entities":{')
    for j,key in enumerate(keys):
        m.pay('record_checks');value=w.entities[key]
        if j:m.feed(canonical,b',')
        m.feed(canonical,_json(key));m.feed(canonical,b':');m.feed(canonical,_json(value))
    m.feed(canonical,b'},"facts":[')
    del keys
    # Per-scope canonical digest is JSON [roles,ordered-scope-facts].
    # A reusable SHA prefix hashes exact shared role bytes once without
    # storing serialized roles or duplicating a fact-list for every scope.
    prefix=sha256();m.feed(prefix,b'[[');prev=None
    for j,role in enumerate(w.roles):
        m.pay('record_checks',2);v=_role_values(role,R,m);name=v['name']
        if prev is not None and name<=prev or w.schema.get(name)is not role:raise _Invalid('noncanonical_schema_role_identity')
        prev=name
        if j:m.feed(prefix,b',')
        m.feed(prefix,_json(v))
    m.feed(prefix,b'],[')
    states={};prev=None
    for j,row in enumerate(w.facts):
        m.pay('record_checks',5);v=_fact_values(row,F,m);key=v['key'];scope=v['scope']
        if prev is not None and key<=prev or w.records.get(key)is not row:raise _Invalid('noncanonical_record_identity_or_order')
        prev=key;role=w.schema.get(v['role'])
        if type(role)is not R or w.entities.get(v['subject'])!=role.domain or w.entities.get(v['obj'])!=role.target:raise _Invalid('ill_typed_canonical_row')
        m.pay('scope_states',2) # query-local hash-state read/update
        if scope not in states:
            m.pay('scope_states')
            if len(states)>=shape.scopes or not _hash(w.scope_versions.get(scope)):raise _Invalid('foreign_or_missing_scope_hash')
            states[scope]=(prefix.copy(),0)
        h,n=states[scope];encoded=_json(v)
        if j:m.feed(canonical,b',')
        if n:m.feed(h,b',')
        m.feed(canonical,encoded);m.feed(h,encoded)
        states[scope]=(h,n+1)
    # Exact canonical outer field order.
    m.feed(canonical,b'],"format":"hkb.map.1","roles":[')
    for j,role in enumerate(w.roles):
        m.pay('record_checks');v=_role_values(role,R,m)
        if j:m.feed(canonical,b',')
        m.feed(canonical,_json(v))
    m.feed(canonical,b']}')
    m.pay('identity',2)
    if canonical.hexdigest()!=w.version:raise _Invalid('canonical_Map_version_mismatch')
    # Exact canonical mapping key types, not merely equality-compatible keys.
    for key,role in w.schema.items():
        m.pay('record_checks')
        if type(key)is not str or type(role)is not R or vars(role).get('name')!=key:raise _Invalid('noncanonical_schema_mapping')
    for key,row in w.records.items():
        m.pay('record_checks')
        if type(key)is not str or type(row)is not F or vars(row).get('key')!=key:raise _Invalid('noncanonical_record_mapping')
    if len(states)!=shape.scopes:raise _Invalid('canonical_scope_inventory_mismatch')
    for key,scope_hash in w.scope_versions.items():
        m.pay('scope_states')
        if type(key)is not str or not _hash(scope_hash):raise _Invalid('noncanonical_scope_mapping')
    for scope,(h,n) in states.items():
        m.pay('scope_states');m.feed(h,b']]')
        if h.hexdigest()!=w.scope_versions.get(scope):raise _Invalid('canonical_scope_hash_mismatch')
    # Separate complete index pass. Exact unique canonical field location,
    # identity in records, and strict within-slot order ensure no re-used
    # row can impersonate another slot. Total rows==facts proves coverage.
    count=0
    for key,rows in w.index.items():
        m.pay('index_checks')
        if type(key)is not tuple or len(key)!=3 or type(rows)is not tuple or not rows or len(rows)>shape.records-count:
            raise _Invalid('noncanonical_index_slot_shape')
        for x in key:_text(x,m)
        prev=None
        for row in rows:
            m.pay('index_checks',2)
            if type(row)is not F:raise _Invalid('nonexact_HKB_Fact_type_in_index')
            v=vars(row);fid=v.get('key')
            if type(fid)is not str or prev is not None and fid<=prev or w.records.get(fid)is not row or (
                    v.get('scope'),v.get('subject'),v.get('role'))!=key:
                raise _Invalid('canonical_index_row_identity_or_location')
            prev=fid;count+=1
    if count!=shape.records:raise _Invalid('canonical_index_coverage_mismatch')

def issue_canonical_map_lease(binding,w,*,owner,generation,limits:CanonicalAdmissionBudget):
    """Explicit one-time O(owner world) verification, never implicit in query."""
    if type(limits)is not CanonicalAdmissionBudget:raise ValueError('explicit canonical admission limits required')
    m=_Meter(limits);start_shape=None
    def finish(status,reason,lease=None):
        verified=status=='issued'
        return CanonicalAdmissionResult(status,reason,lease,start_shape if verified else None,verified,verified,verified,CanonicalAdmissionCost(**m.c))
    try:
        m.pay('identity',8);F,R=_actual_classes(binding,w);_text(owner,m)
        if not _hash(generation) or generation!=w.version:raise _Invalid('stale_admission_generation')
        m.pay('shape',len(_FIELDS)+4);start_shape,ids=_shape(w);_preflight(start_shape,limits)
        _stream_verify(w,F,R,start_shape,m)
        m.pay('identity',8);current=_actual_classes(binding,w);m.pay('shape',len(_FIELDS)+4)
        after_shape,after_ids=_shape(w)
        if current!=(F,R) or generation!=w.version or after_shape!=start_shape or after_ids!=ids:
            raise _Invalid('current_Map_identity_changed_during_admission')
        lease=CanonicalMapLease(owner,generation,start_shape)
        _ISSUED[lease]=_LeasePin(owner,generation,start_shape,ref(w),ref(binding),ids,(F,R))
        return finish('issued','exact_canonical_Map_integrity_current_instance_only',lease)
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError,UnicodeError) as e:return finish('refused',str(e))

def lease_check_work(owner,generation,context,scope_version):
    values=(owner,generation,context,scope_version)
    # Fixed number of identity/shape operations plus bounded text comparisons;
    # independent of owner world row count. No query-local row verification
    # replaced by this check.
    return 32+sum(len(x) for x in values if type(x)is str and len(x)<=_HARD_FIELD)

def check_canonical_map_lease(binding,w,lease,*,owner,generation,context,scope_version,budget):
    if type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded lease check budget required')
    work=lease_check_work(owner,generation,context,scope_version)
    if budget<work:return CanonicalLeaseCheck(False,'deferred','lease_check_budget',0)
    def finish(ok,reason):return CanonicalLeaseCheck(ok,'verified' if ok else 'refused',reason,work)
    try:
        if type(lease)is not CanonicalMapLease:return finish(False,'nonexact_lease')
        pin=_ISSUED.get(lease)
        if pin is None:return finish(False,'unissued_lease')
        if (type(owner)is not str or not 0<len(owner)<=_HARD_FIELD or type(context)is not str or not 0<len(context)<=_HARD_FIELD or
                not _hash(generation) or not _hash(scope_version) or
                pin.world_ref() is not w or pin.binding_ref() is not binding or
                owner!=pin.owner or generation!=pin.generation):
            return finish(False,'foreign_or_stale_lease_identity')
        if lease.owner!=pin.owner or lease.generation!=pin.generation or lease.shape!=pin.shape:
            _ISSUED.pop(lease,None);return finish(False,'altered_lease_fields')
        try:F,R=_actual_classes(binding,w);shape,ids=_shape(w)
        except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:
            _ISSUED.pop(lease,None);return finish(False,str(e))
        if (F,R)!=pin.classes or shape!=pin.shape or ids!=pin.ids or w.version!=pin.generation:
            _ISSUED.pop(lease,None);return finish(False,'stale_or_changed_lease_container')
        if w.scope_versions.get(context)!=scope_version:
            return finish(False,'stale_or_foreign_lease_scope')
        return finish(True,'current_admitted_instance_identity_only')
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError) as e:return finish(False,str(e))

def dispatch_admitted_observed(binding,w,lease,intent,*,budget):
    """Detached opt-in observed query, checks exact lease before and after.

    Existing independently qualified local read still runs; no global rescan,
    no other menu purpose, resource/geometry/native execution or proof claim.
    """
    from .cognitive_menu import (dispatch,ObservedConjunctiveIntent,ObservedFactorizedIntent,
        ObservedTreewidthCountIntent,ObservedCutsetCountIntent,ObservedSourceAllocationIntent)
    if type(budget)is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded admitted observed read required')
    if type(intent)is ObservedConjunctiveIntent:p=intent.task
    elif type(intent) in (ObservedFactorizedIntent,ObservedTreewidthCountIntent,ObservedCutsetCountIntent,ObservedSourceAllocationIntent):p=intent.task.pattern
    else:raise ValueError('only explicit observed graph/count/source intent')
    args=dict(owner=p.owner,generation=p.generation,context=p.context,scope_version=p.scope_version)
    work=lease_check_work(**args)
    if budget<2*work:return AdmittedObservedRead('deferred','lease_pre_and_final_reserve',None,False,0)
    first=check_canonical_map_lease(binding,w,lease,budget=work,**args)
    if not first.ok:return AdmittedObservedRead(first.status,first.reason,None,False,first.work_units)
    result=dispatch(w,intent,budget=budget-2*work,hkb_binding=binding)
    final=check_canonical_map_lease(binding,w,lease,budget=work,**args)
    charged=first.work_units+result.charged+final.work_units
    if not final.ok:return AdmittedObservedRead('refused','final_'+final.reason,None,False,charged)
    return AdmittedObservedRead(result.status,result.reason,result,True,charged)
