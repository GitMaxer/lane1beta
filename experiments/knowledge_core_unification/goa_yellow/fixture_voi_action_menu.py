"""Detached external fixture producer's bounded availability advertisement.

Only this explicit producer sees the actual withheld observation. Output is
a sanitized slot offer, NOT proof, source authority, or future execution.
Process-local immutable capability for controlled tests, not cryptographic
or production authentication. No provider Map retained in receipt.
"""
from dataclasses import dataclass
from weakref import WeakKeyDictionary
try:
    from .hkb_direct import HKBReadBinding,_binding_current
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current

MAX_OFFERS=3
MAX_WITHHELD=16
MAX_NAME=1024
QUOTE=17
_TOKEN=object()
_ISSUED=WeakKeyDictionary() # live fixture capability identity only, no fact copies/provider Map

def _name(x):return type(x) is str and 0<len(x)<=MAX_NAME
def _label(x):return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
@dataclass(frozen=True)
class RequestedSlot:
    subject:str
    predicate:str
    target_type:str
@dataclass(frozen=True)
class FixtureSlotOffer:
    subject:str
    predicate:str
    target_type:str
    quote:int=QUOTE
@dataclass(frozen=True)
class FixtureActionMenu:
    owner:str
    generation:str
    context:str
    scope_version:str
    guard_domain:tuple
    offers:tuple
    origin:str='detached_actual_fixture_availability'
    execution_permitted:bool=False
    write_permitted:bool=False
    source_authority:bool=False
@dataclass(frozen=True)
class FixtureMenuIssue:
    status:str
    reason:str
    authority:object|None
    work:int
    budget:int
    execution_permitted:bool=False
    write_permitted:bool=False

class FixtureMenuAuthority:
    """Single-current local fixture capability; does not retain provider data."""
    __slots__=('_binding','_world','_menu','_snapshot','_work','_token','__weakref__')
    def __init__(self,token,binding,world,menu,work):
        if token is not _TOKEN:raise TypeError('external fixture producer only')
        object.__setattr__(self,'_token',token)
        object.__setattr__(self,'_binding',binding)
        object.__setattr__(self,'_world',world)
        object.__setattr__(self,'_menu',menu)
        object.__setattr__(self,'_snapshot',_snapshot(menu))
        object.__setattr__(self,'_work',work)
    def __setattr__(self,*_):raise AttributeError('immutable fixture menu authority')
    @property
    def menu(self):return self._menu
    @property
    def issue_work(self):return self._work

def _snapshot(m):
    return (m.owner,m.generation,m.context,m.scope_version,m.guard_domain,tuple((x.subject,x.predicate,x.target_type,x.quote) for x in m.offers),m.origin,m.execution_permitted,m.write_permitted,m.source_authority)

class _Stop(Exception):pass
class _Bad(Exception):pass
class _Unavailable(Exception):pass

def issue_fixture_action_menu(binding,current,provider,*,owner,generation,context,scope_version,requested,withheld_keys,budget):
    """External controlled fixture producer verifies exact availability only.

    The caller explicitly supplies a bounded proposed slot menu and the
    fixture's authorized withheld row keys. Availability of every requested
    slot is all-or-nothing. Current demand membership is checked separately
    by the actual GOA advisory adapter, not asserted by the producer.
    """
    if type(budget) is not int or not 0<=budget<=4096:raise ValueError('bounded fixture menu budget')
    work=0
    def pay(n=1):
        nonlocal work
        if n>budget-work:raise _Stop('fixture_menu_budget')
        work+=n
    def finish(status,reason,a=None):return FixtureMenuIssue(status,reason,a,work,budget)
    try:
        pay()
        if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(current) is not binding.map_type or type(provider) is not binding.map_type:raise _Bad('actual_current_fixture_binding_required')
        pay(4)
        if not (_name(owner) and _name(context) and _label(generation) and _label(scope_version)) or current.version!=generation or current.scope_versions.get(context)!=scope_version:raise _Bad('stale_fixture_menu_snapshot')
        if type(requested) is not tuple or len(requested)>MAX_OFFERS or type(withheld_keys) is not frozenset or len(withheld_keys)>MAX_WITHHELD:raise _Bad('bounded_explicit_fixture_menu_required')
        pay(len(withheld_keys))
        if not all(_name(k) for k in withheld_keys):raise _Bad('invalid_withheld_inventory')
        facttype=binding.read_fn.__globals__.get('Fact');offers=[];seen=set()
        for r in requested:
            pay(4)
            if type(r) is not RequestedSlot or not all(_name(x) for x in (r.subject,r.predicate,r.target_type)) or r.predicate not in ('a','b','mode'):raise _Bad('invalid_typed_fixture_slot')
            k=(r.subject,r.predicate,r.target_type)
            if k in seen:raise _Bad('duplicate_fixture_slot')
            seen.add(k)
            pay(4)
            role=current.schema.get(r.predicate)
            if role is None or not role.functional or current.entities.get(r.subject)!=role.domain or role.target!=r.target_type or provider.schema.get(r.predicate)!=role or provider.entities.get(r.subject)!=role.domain:raise _Bad('fixture_slot_type_mismatch')
            pay(2)
            if current.lookup(context,r.subject,r.predicate)!=():raise _Bad('fixture_slot_not_current_missing')
            rows=provider.lookup(context,r.subject,r.predicate)
            if type(rows) is not tuple or len(rows)!=1:raise _Unavailable('exact_original_fixture_observation_unavailable')
            row=rows[0];pay(8)
            if type(row) is not facttype or type(row.origin) is not str or row.origin!='observation' or not all(_name(v) for v in (row.key,row.scope,row.subject,row.role,row.obj,row.source)) or row.key not in withheld_keys or row.key in current.records or provider.records.get(row.key) is not row or (row.scope,row.subject,row.role)!=(context,r.subject,r.predicate) or not _name(row.obj) or current.entities.get(row.obj)!=role.target or not _name(row.source):raise _Unavailable('authorized_original_fixture_row_unavailable')
            if r.predicate=='mode' and row.obj not in ('day','night'):raise _Unavailable('fixture_guard_outcome_outside_declared_range')
            offers.append(FixtureSlotOffer(*k))
        pay(len(offers)*(1+len(offers).bit_length())+6)
        offers=tuple(sorted(offers,key=lambda x:(x.subject,x.predicate,x.target_type)))
        if current.version!=generation or current.scope_versions.get(context)!=scope_version or not _binding_current(binding):raise _Bad('fixture_menu_snapshot_changed')
        m=FixtureActionMenu(owner,generation,context,scope_version,('day','night'),offers)
        authority=FixtureMenuAuthority(_TOKEN,binding,current,m,work)
        _ISSUED[authority]=(id(binding),id(current),id(m),authority._snapshot,work)
        return finish('advertised','actual_fixture_rows_available_not_evidence',authority)
    except _Stop as e:return finish('deferred',str(e))
    except _Unavailable as e:return finish('unavailable',str(e))
    except (_Bad,ValueError,TypeError,KeyError,AttributeError) as e:return finish('refused',str(e))

def check_fixture_menu_authority(authority,binding,world,*,owner,generation,context,scope_version):
    """Bounded structural/process-local receipt check, no provider read."""
    if type(authority) is not FixtureMenuAuthority:return None
    issued=_ISSUED.get(authority)
    if issued is None or authority._token is not _TOKEN or authority._binding is not binding or authority._world is not world:return None
    m=authority.menu
    if type(m) is not FixtureActionMenu or not all(_name(x) for x in (m.owner,m.context)) or not all(_label(x) for x in (m.generation,m.scope_version)):return None
    if (m.owner,m.generation,m.context,m.scope_version)!=(owner,generation,context,scope_version) or type(m.guard_domain) is not tuple or len(m.guard_domain)!=2 or not all(type(v) is str for v in m.guard_domain) or m.guard_domain!=('day','night') or type(m.offers) is not tuple or len(m.offers)>MAX_OFFERS or type(m.origin) is not str or m.origin!='detached_actual_fixture_availability' or m.execution_permitted is not False or m.write_permitted is not False or m.source_authority is not False:return None
    for x in m.offers:
        if type(x) is not FixtureSlotOffer or not all(_name(v) for v in (x.subject,x.predicate,x.target_type)) or x.predicate not in ('a','b','mode') or type(x.quote) is not int or x.quote!=QUOTE:return None
    if type(authority.issue_work) is not int or not 0<=authority.issue_work<=4096 or authority._snapshot is not issued[3] or issued!=(id(binding),id(world),id(m),_snapshot(m),authority.issue_work):return None
    return m
