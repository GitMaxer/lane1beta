"""N28: bounded, caller-local *component* acquisition history, not physical provenance.

This wrapper can only own a synthetic fixture owner and calls stock acquire
CAS unmodified. It never reconstructs prior role origin from Page.event.
A cold journal is replayed as structural diagnostics, not a live capability.
"""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json,math
from types import SimpleNamespace
import numpy as np
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Activation,Event,ROLES,digest
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ..goa_orange_reading.reading import _activation_pin
from ..goa_orange_native_temporal_provenance.envelope import split_event

MAX_ENTRIES=4096;MAX_BYTES=16<<20;MAX_PAGES=256;MAX_INT=(1<<63)-1
FLAGS=dict(source_authenticated=False,physical_origin_qualified=False,execution_permitted=False,physical_clock_incarnation=None)


def _wire(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def _sha(x):return sha256(_wire(x)).hexdigest()
def _name(x):
    if type(x)is not str or not 1<=len(x)<=256 or len(x.encode())>256 or x.strip()!=x or '\x00'in x:raise ValueError('bounded component name required')
    return x

def _int(x,lo=0):
    if type(x)is not int or not lo<=x<=MAX_INT:raise ValueError('bounded component integer required')
    return x

def _digest(x):
    if type(x)is not str or len(x)!=64 or set(x)-set('0123456789abcdef'):raise ValueError('exact SHA256 required')
    return x

def _fields(code):
    out=[]
    for i,role in enumerate(ROLES):
        lane=np.zeros(64,np.float32);lane[code.layout.slices[i]]=code.fields[i]
        out.append(dict(role=role,field_sha=digest(code.fields[i]),lane_sha=digest(lane)))
    return out

def _pin(p):
    return dict(key=_name(p.key),revision=_int(p.revision),zone=_int(p.zone),page_sha=p.fingerprint,
                code_sha=p.code.fingerprint,event=p.event,protected=p.protected,fields=_fields(p.code))

def _event(e):
    return dict(key=e.key,source=e.source,tick=_int(e.tick),zone=_int(e.zone),spikes=_int(e.spikes),mesh_tags=_int(e.mesh_tags),
                energy=float(e.energy),local_delivery=e.local_delivery,read_record=_name(e.read_record))

def _require(x,keys):
    if type(x)is not dict or set(x)!=set(keys.split()):raise ValueError('unexpected component journal schema')

def _validate_pin(p,zones):
    _require(p,'key revision zone page_sha code_sha event protected fields');_name(p['key']);_int(p['revision']);_int(p['zone']);_digest(p['page_sha']);_digest(p['code_sha'])
    t,z,s=split_event(p['event']);_int(t);_int(z)
    if z!=p['zone']or z>=zones or s!=p['code_sha']or type(p['protected'])is not bool or type(p['fields'])is not list or len(p['fields'])!=3:raise ValueError('invalid component Page reference')
    for role,f in zip(ROLES,p['fields'],strict=True):
        _require(f,'role field_sha lane_sha')
        if f['role']!=role:raise ValueError('typed ordered role fields required')
        _digest(f['field_sha']);_digest(f['lane_sha'])
    return t,z


def _validate_event(e,zones):
    _require(e,'key source tick zone spikes mesh_tags energy local_delivery read_record');_int(e['tick']);_int(e['zone']);_int(e['spikes'],1);_int(e['mesh_tags'],1);_digest(e['source']);_name(e['read_record'])
    if type(e['energy'])not in (int,float)or not math.isfinite(e['energy'])or not 0<=e['energy']<=1 or e['local_delivery']is not True or e['zone']>=zones or split_event(e['key'])!=(e['tick'],e['zone'],e['source']):raise ValueError('invalid supplied component Event record')


def _origin(entry,field):
    p=entry['after_page'];e=entry['event']
    return dict(record_kind='observed_component_acquire_only',page_key=p['key'],role=field['role'],page_revision_at_acquire=p['revision'],
                component_event_key=e['key'],component_tick_label=e['tick'],component_zone=e['zone'],component_source_sha=e['source'],
                field_sha=field['field_sha'],lane_sha=field['lane_sha'],entry_sha=entry['entry_sha'],**FLAGS)


def _archive(header,entries,final_revision,final_pin):
    return dict(version='goa.orange.component-role-ledger.v1',header=header,entries=entries,final_revision=final_revision,
                final_bank_fingerprint=final_pin,**FLAGS)


def _replay(doc):
    _require(doc,'version header entries final_revision final_bank_fingerprint source_authenticated physical_origin_qualified execution_permitted physical_clock_incarnation')
    if doc['version']!='goa.orange.component-role-ledger.v1'or any(doc[k] is not v for k,v in FLAGS.items()):raise ValueError('non-authoritative component journal required')
    h=doc['header'];_require(h,'bank_version zones capacity context_epoch initial_revision initial_bank_fingerprint initial_event_ticks initial_pages max_entries max_bytes')
    _int(h['bank_version'],1);zones=_int(h['zones'],1);capacity=_int(h['capacity'],1);_int(h['context_epoch']);rev=_int(h['initial_revision']);bank= _digest(h['initial_bank_fingerprint']);limit=_int(h['max_entries'],1);size=_int(h['max_bytes'],1)
    if zones>MAX_PAGES or capacity>MAX_PAGES or limit>MAX_ENTRIES or size>MAX_BYTES or h['bank_version']!=NativeKnowledgeCore.VERSION:raise ValueError('bounded component schema')
    if type(h['initial_event_ticks'])is not list or len(h['initial_event_ticks'])!=zones:raise ValueError('component tick watermarks')
    ticks=[_int(x,-1)for x in h['initial_event_ticks']]
    if type(h['initial_pages'])is not list or len(h['initial_pages'])>capacity:raise ValueError('bounded initial page census')
    pages={};origins={};seen=set()
    for p in h['initial_pages']:
        t,z=_validate_pin(p,zones)
        if p['key']in pages or (z,t)in seen or t>ticks[z]:raise ValueError('inconsistent initial Page record')
        seen.add((z,t));pages[p['key']]=p;origins[p['key']]=[None]*3
    rows=doc['entries']
    if type(rows)is not list or len(rows)>limit or len(_wire(doc))>size:raise ValueError('component ledger storage cap')
    chain=_sha(h)
    for e in rows:
        _require(e,'previous_entry_sha entry_sha before_bank_revision after_bank_revision before_bank_fingerprint after_bank_fingerprint activation_revision activation_source activation_pin role expected_revision protected reward event before_page after_page')
        for k in ('before_bank_revision','after_bank_revision','activation_revision'):_int(e[k])
        for k in ('previous_entry_sha','entry_sha','before_bank_fingerprint','after_bank_fingerprint','activation_pin','activation_source'):_digest(e[k])
        if e['expected_revision']is not None:_int(e['expected_revision'])
        if (e['previous_entry_sha']!=chain or _sha({k:v for k,v in e.items()if k!='entry_sha'})!=e['entry_sha']
                or e['before_bank_revision']!=rev or e['after_bank_revision']!=rev+1 or e['activation_revision']!=rev or e['before_bank_fingerprint']!=bank):raise ValueError('broken component revision/hash chain')
        _digest(e['after_bank_fingerprint']);_digest(e['activation_pin']);_validate_event(e['event'],zones);t,z=e['event']['tick'],e['event']['zone']
        if e['activation_source']!=e['event']['source']or t<=ticks[z]or type(e['protected'])is not bool or type(e['reward'])not in(int,float)or not -1<=e['reward']<=1:raise ValueError('invalid admitted component acquisition')
        after=e['after_page'];_validate_pin(after,zones);key=after['key'];prev=pages.get(key)
        if e['before_page']!=prev or after['event']!=e['event']['key']or after['code_sha']!=e['event']['source']or after['zone']!=z or after['protected']!=e['protected']:raise ValueError('component Page/Event or predecessor mismatch')
        if prev is None:
            if e['role']is not None or e['expected_revision']is not None or after['revision']!=0 or len(pages)>=capacity:raise ValueError('invalid full-page acquisition')
            origins[key]=[_origin(e,f)for f in after['fields']]
        else:
            if prev['protected']or prev['zone']!=z or e['role']not in ROLES or e['expected_revision']!=prev['revision']or after['revision']!=prev['revision']+1:raise ValueError('invalid component role CAS')
            i=ROLES.index(e['role'])
            if any(old!=new for j,(old,new)in enumerate(zip(prev['fields'],after['fields'],strict=True))if j!=i):raise ValueError('unrelated role changed')
            origins[key][i]=_origin(e,after['fields'][i])
        pages[key]=after;ticks[z]=t;rev=e['after_bank_revision'];bank=e['after_bank_fingerprint'];chain=e['entry_sha']
    _int(doc['final_revision']);_digest(doc['final_bank_fingerprint'])
    if doc['final_revision']!=rev or doc['final_bank_fingerprint']!=bank:raise ValueError('component final revision mismatch')
    return pages,origins,ticks


class ComponentFixtureOwner:
    """No chemistry, physiology or tick method; not a native organism."""
    def __init__(self,zones):self.moe_cortex=SimpleNamespace(n_columns=zones,columns=[])


class ComponentAcquisitionLedger:
    """One exclusive caller-serialized stock fixture bank/view cut only."""
    def __init__(self,adapter,*,max_entries=64,max_bytes=1<<20):
        if (type(adapter)is not NKB2GeometryPort or type(adapter.owner)is not ComponentFixtureOwner
                or type(adapter.bank)is not NativeKnowledgeCore or type(adapter.view)is not CoordinateView
                or adapter.bank.zones>MAX_PAGES or adapter.bank.capacity>MAX_PAGES):raise ValueError('bounded exact synthetic stock fixture required')
        _int(max_entries,1);_int(max_bytes,1)
        if max_entries>MAX_ENTRIES or max_bytes>MAX_BYTES:raise ValueError('component ledger storage cap')
        self._adapter=adapter;self._owner=adapter.owner;self._bank=adapter.bank;self._view=adapter.view;self._issuer=self._bank._issuer;self._view._guard(self._owner,self._bank)
        self._rev=self._bank.revision;self._pin=self._bank.fingerprint();self._epoch=self._view._epoch;self._poisoned=False;self._rows=[]
        self._header=dict(bank_version=self._bank.VERSION,zones=self._bank.zones,capacity=self._bank.capacity,context_epoch=self._epoch,
                          initial_revision=self._rev,initial_bank_fingerprint=self._pin,initial_event_ticks=list(self._bank._last_event_tick),
                          initial_pages=[_pin(p)for p in self._bank.pages],max_entries=max_entries,max_bytes=max_bytes)
        _replay(_archive(self._header,self._rows,self._rev,self._pin))

    def _guard(self,adapter):
        if adapter is not self._adapter:raise ValueError('foreign component owner/view/bank')
        if self._poisoned:raise ValueError('component ledger permanently stale')
        try:
            if adapter.owner is not self._owner or adapter.bank is not self._bank or adapter.view is not self._view or self._bank._issuer is not self._issuer:
                raise ValueError('changed component cut')
            self._view._guard(self._owner,self._bank)
            if self._view._epoch!=self._epoch or self._bank.revision!=self._rev or self._bank.fingerprint()!=self._pin:
                raise ValueError('unwrapped component source/activation/context mutation')
        except (ValueError,RuntimeError):self._poisoned=True;raise

    def snapshot(self,adapter):
        self._guard(adapter);return _wire(_archive(self._header,self._rows,self._rev,self._pin))

    def current(self,adapter,key):
        self._guard(adapter);pages,origins,_=_replay(_archive(self._header,self._rows,self._rev,self._pin));p=next((x for x in self._bank.pages if x.key==key),None)
        if p is None or pages.get(key)!=_pin(p):raise ValueError('unknown or changed current component page')
        return deepcopy(dict(page=pages[key],origins=origins[key],**FLAGS))

    def acquire(self,adapter,key,code,activation,event,*,expected_revision=None,role=None,protected=False,reward=1.):
        self._guard(adapter);_name(key)
        if (type(code)is not HarmonicCode or type(activation)is not Activation or type(event)is not Event or code.layout!=self._bank.layout
                or type(protected)is not bool or role is not None and role not in ROLES or type(reward)not in(int,float)or not math.isfinite(reward)or not -1<=reward<=1):raise ValueError('exact bounded component acquire arguments required')
        if expected_revision is not None:_int(expected_revision)
        ev=_event(event);before_pages=self._bank.pages;old=next((p for p in before_pages if p.key==key),None);before=None if old is None else _pin(old)
        # Reserve exact serialized size with fixed-width digest placeholders,
        # BEFORE stock mutation. Actual Page and bank hashes are observed
        # later, never predicted as source evidence.
        expected=dict(key=key,revision=0 if old is None else old.revision+1,zone=event.zone,page_sha='0'*64,code_sha=code.fingerprint,event=event.key,protected=protected,fields=_fields(code))
        record=dict(previous_entry_sha=self._rows[-1]['entry_sha']if self._rows else _sha(self._header),before_bank_revision=self._rev,after_bank_revision=self._rev+1,
                    before_bank_fingerprint=self._pin,after_bank_fingerprint='0'*64,activation_revision=activation.revision,activation_source=activation.source,
                    activation_pin=_activation_pin(activation),role=role,expected_revision=expected_revision,protected=protected,reward=float(reward),event=ev,before_page=before,after_page=expected)
        reserve=dict(record,entry_sha='0'*64)
        if len(self._rows)>=self._header['max_entries'] or len(_wire(_archive(self._header,[*self._rows,reserve],self._rev+1,'0'*64)))>self._header['max_bytes']:
            raise MemoryError('component ledger storage cap before stock acquire')
        try:ok=self._bank.acquire(key,code,activation,event,expected_revision=expected_revision,role=role,protected=protected,reward=reward)
        except BaseException:
            self._guard(adapter);raise
        if not ok:
            self._guard(adapter);return False
        try:
            page=next(p for p in self._bank.pages if p.key==key);actual=_pin(page);pin=self._bank.fingerprint()
            if self._bank.revision!=self._rev+1 or self._view._epoch!=self._epoch or self._bank._issuer is not self._issuer or {k:v for k,v in actual.items()if k!='page_sha'}!={k:v for k,v in expected.items()if k!='page_sha'}:
                raise ValueError('unexpected actual component acquisition transition')
            unaffected=tuple(p for p in before_pages if p.key!=key);now=tuple(p for p in self._bank.pages if p.key!=key)
            if len(now)!=len(unaffected)or any(x is not y for x,y in zip(now,unaffected,strict=True)):raise ValueError('unexpected unrelated Page mutation')
            record.update(after_page=actual,after_bank_fingerprint=pin);record['entry_sha']=_sha(record)
            next_rows=[*self._rows,record];_replay(_archive(self._header,next_rows,self._rev+1,pin))
        except BaseException:
            # Never attempt to rewind stock bank after a surprising mutation.
            # Poison this diagnostic cut and leave no partial appended record.
            self._poisoned=True;raise
        self._rows=next_rows;self._rev+=1;self._pin=pin;return True


def review_archive(raw,*,cold_bank=None):
    """Exact structural replay of a data-only component journal; no live bind."""
    if type(raw)is not bytes or not 1<=len(raw)<=MAX_BYTES:raise ValueError('bounded component journal bytes required')
    doc=json.loads(raw)
    if _wire(doc)!=raw:raise ValueError('noncanonical component journal')
    pages,origins,ticks=_replay(doc);match=None
    if cold_bank is not None:
        if type(cold_bank)is not NativeKnowledgeCore or cold_bank.revision!=doc['final_revision']or cold_bank.fingerprint()!=doc['final_bank_fingerprint']or list(cold_bank._last_event_tick)!=ticks or {p.key:_pin(p)for p in cold_bank.pages}!=pages:
            raise ValueError('cold component data mismatch')
        match=True
    return deepcopy(dict(status='detached_component_history_only',entries=len(doc['entries']),final_revision=doc['final_revision'],final_bank_fingerprint=doc['final_bank_fingerprint'],
                         pages=pages,origins=origins,cold_data_match=match,live_continuity=False,**FLAGS))
