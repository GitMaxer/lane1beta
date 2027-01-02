"""Explicit admitted old/new finite-domain impact diagnostic, not current proof.

An exact raw dependency comparison across independently canonical admitted Maps.
The optional full owner merge is measured independently of query work. No
caller-provided diff, atlas/geometry, persistent rows, inference or write.
"""
from dataclasses import dataclass
from .canonical_map_admission import check_canonical_map_lease,lease_check_work
from .observed_conjunctive import PatternIntent,PatternVariable,PatternAtom
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class ImpactDemand:
    old:PatternIntent
    new:PatternIntent
    selected:tuple[str,...]|None=None
    def __post_init__(self):
        if type(self.old)is not PatternIntent or type(self.new)is not PatternIntent:
            raise ValueError('exact observed pattern declarations')
        a,b=self.old,self.new
        if (a.owner,a.context,a.variables,a.atoms,a.strict_singleton)!=(b.owner,b.context,b.variables,b.atoms,b.strict_singleton):
            raise ValueError('same exact demand, changed snapshot pins only')
        if self.selected is not None and (type(self.selected)is not tuple or len(self.selected)!=len(a.variables) or any(type(x)is not str or x not in v.subjects for x,v in zip(self.selected,a.variables))):
            raise ValueError('explicit selected tuple within declared domains')

@dataclass(frozen=True)
class ImpactBudget:
    max_demands:int=32
    max_slots:int=2048
    max_rows_per_slot:int=1024
    max_changes:int=2048
    max_owner_records:int=100000
    def __post_init__(self):
        limits=(32,4096,1024,32768,1000000)
        if any(type(x)is not int or not 0<=x<=n for x,n in zip(vars(self).values(),limits)):
            raise ValueError('explicit impact bounds')

@dataclass(frozen=True)
class SlotDelta:
    context:str
    subject:str
    role:str
    old_status:str
    new_status:str
    removed:tuple[str,...]
    added:tuple[str,...]
    modified:tuple[str,...]
    source_changed:tuple[str,...]

@dataclass(frozen=True)
class DemandImpact:
    demand_index:int
    status:str
    changed_slots:tuple[tuple[str,str,str],...]
    changed_roles:tuple[str,...]
    changed_domain_members:tuple[str,...]

@dataclass(frozen=True)
class RevisionImpact:
    status:str
    reason:str
    method:str
    demands:tuple[DemandImpact,...]
    deltas:tuple[SlotDelta,...]
    work_units:int
    owner_merge_work:int
    lookup_count:int
    inspected_rows:int
    compared_owner_records:int
    old_generation:str
    new_generation:str
    # No proof/result survives a changed generation even if raw inputs equal.
    current_proof_verified:bool=False
    current_answer_reused:bool=False
    global_fact_completeness:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

class _Limit(Exception):pass
class _Invalid(Exception):pass
class _Meter:
    def __init__(self,cap):self.cap=cap;self.work=0;self.owner=0;self.lookups=0;self.rows=0;self.records=0
    def pay(self,n=1,owner=False):
        if self.work+n>self.cap:raise _Limit('impact_work_budget')
        self.work+=n
        if owner:self.owner+=n
    def tcmp(self,a,b,owner=False):
        # Canonical lease bounds field sizes; charge exact text comparison
        # upper bound, not a hash-only assertion.
        self.pay(1+(min(len(a),len(b)) if a is not b else 0),owner)
        return (a>b)-(a<b)
    def same(self,a,b,fields,owner=False):
        self.pay(1,owner)
        if a is b:return True
        if a is None or b is None:return False
        for f in fields:
            x,y=getattr(a,f),getattr(b,f)
            if type(x)is str:
                if self.tcmp(x,y,owner):return False
            else:
                self.pay(1,owner)
                if x!=y:return False
        return True

_FIELDS=('key','scope','subject','role','obj','source','origin')
_ROLES=('name','domain','target','functional')

def _args(p):return dict(owner=p.owner,generation=p.generation,context=p.context,scope_version=p.scope_version)

def _key(row):return row.scope,row.subject,row.role

def _state(rows,role,m):
    if role is None:return 'undeclared_role'
    if not rows:return 'open_world_missing'
    m.pay(len(rows));values={f.obj for f in rows}
    if role.functional and len(values)>1:return 'functional_conflict'
    if len(values)>1:return 'observed_multi_branch'
    return 'observed'

def _slot_diff(old,new,key,m,limits):
    m.pay(2);m.lookups+=2
    a,b=old.lookup(*key),new.lookup(*key)
    if len(a)>limits.max_rows_per_slot or len(b)>limits.max_rows_per_slot:raise _Limit('impact_row_per_slot_bound')
    m.pay(len(a)+len(b));m.rows+=len(a)+len(b)
    ar,br=old.schema.get(key[2]),new.schema.get(key[2]);m.pay(2)
    role_same=m.same(ar,br,_ROLES)
    i=j=0;removed=[];added=[];modified=[];sources=[]
    while i<len(a) or j<len(b):
        m.pay()
        x=a[i] if i<len(a) else None;y=b[j] if j<len(b) else None
        if x is y:i+=1;j+=1;continue
        c=1 if x is None else -1 if y is None else m.tcmp(x.key,y.key)
        if c<0:removed.append(x.key);i+=1
        elif c>0:added.append(y.key);j+=1
        else:
            if not m.same(x,y,_FIELDS):
                modified.append(x.key)
                if m.tcmp(x.source,y.source):sources.append(x.key)
            i+=1;j+=1
    if role_same and not(removed or added or modified):return None
    old_status=_state(a,ar,m);new_status=_state(b,br,m)
    m.pay(len(removed)+len(added)+len(modified)+len(sources)+1)
    return SlotDelta(*key,old_status,new_status,tuple(removed),tuple(added),tuple(modified),tuple(sources))

def _merge_changed(old,new,keys,m,limits):
    """Independent exact sorted owner record merge; no copied row inventory."""
    if len(old.facts)+len(new.facts)>limits.max_owner_records:raise _Limit('owner_merge_record_bound')
    i=j=0;changed=set()
    while i<len(old.facts) or j<len(new.facts):
        m.pay(1,True);m.records+=1
        a=old.facts[i] if i<len(old.facts) else None;b=new.facts[j] if j<len(new.facts) else None
        # Canonical owner admission has proven exact ordered record identities,
        # types and index closure independently for both immutable instances.
        if a is b:i+=1;j+=1;continue
        c=1 if a is None else -1 if b is None else m.tcmp(a.key,b.key,True)
        if c<=0:i+=1
        if c>=0:j+=1
        if c or not m.same(a,b,_FIELDS,True):
            for x in (a if c<=0 else None,b if c>=0 else None):
                if x is not None:
                    m.pay(1,True);key=_key(x)
                    if key in keys:changed.add(key)
    return changed

def compare_admitted_revision(binding,old,new,old_lease,new_lease,demands,*,budget,limits=ImpactBudget(),method='indexed_union'):
    """Complete exact raw demand impact or no partial diagnostic. Caller
    admits both actual immutable owners separately; that work is not hidden in
    `work_units`. No stale answer carries current proof authority.

    `owner_merge` scans authoritative record tuples once, then independently
    replays only requested changed slot keys; `indexed_union` uses full union
    of requested typed slots and no global iteration. Both return same delta.
    """
    if type(budget)is not int or not 0<=budget<=MAX_WORK or type(limits)is not ImpactBudget or type(method)is not str or method not in ('indexed_union','owner_merge'):
        raise ValueError('exact bounded revision impact method')
    m=_Meter(budget);oldgen='';newgen=''
    def finish(status,reason,impacts=(),deltas=()):
        return RevisionImpact(status,reason,method,impacts,deltas,m.work,m.owner,m.lookups,m.rows,m.records,oldgen,newgen)
    try:
        if type(demands)is not tuple or not 1<=len(demands)<=limits.max_demands:raise _Invalid('bounded_explicit_demands')
        m.pay(len(demands))
        if any(type(d)is not ImpactDemand for d in demands):raise _Invalid('nonexact_demand_type')
        # Exact dataclass reconstruction rejects tampered declaration shape.
        pins={};all_keys={};descriptions=[];schema_changed=set()
        for d in demands:
            # Revalidate all bounded components before declaration equality.
            for p in (d.old,d.new):
                if type(p)is not PatternIntent or type(p.variables)is not tuple or not 1<=len(p.variables)<=6 or type(p.atoms)is not tuple or not 1<=len(p.atoms)<=8:raise _Invalid('declaration_bounds')
                m.pay(len(p.variables)+len(p.atoms))
                for v in p.variables:
                    if type(v)is not PatternVariable or type(v.subjects)is not tuple or not 1<=len(v.subjects)<=128:raise _Invalid('variable_bounds')
                    m.pay(len(v.subjects));PatternVariable(v.name,v.kind,v.subjects)
                for atom in p.atoms:
                    if type(atom)is not PatternAtom:raise _Invalid('nonexact_atom')
                    PatternAtom(atom.left,atom.role,atom.right,atom.source_group)
                PatternIntent(p.owner,p.generation,p.context,p.scope_version,p.variables,p.atoms,p.strict_singleton)
            ImpactDemand(d.old,d.new,d.selected);a,b=d.old,d.new
            oldgen=a.generation;newgen=b.generation
            pin=(_args(a),_args(b));k=tuple(tuple(x.values()) for x in pin);pins[k]=pin
        # Reserve final checks before any data access; no partial receipt.
        reserve=sum(lease_check_work(**a)+lease_check_work(**b) for a,b in pins.values())
        if m.work+2*reserve>budget:raise _Limit('lease_pre_and_final_reserve')
        m.cap=budget-reserve
        def check_pins():
            for a,b in pins.values():
                for w,l,p in ((old,old_lease,a),(new,new_lease,b)):
                    r=check_canonical_map_lease(binding,w,l,budget=m.cap-m.work,**p);m.pay(r.work_units)
                    if not r.ok:
                        if r.status=='deferred':raise _Limit(r.reason)
                        raise _Invalid(r.reason)
        check_pins()
        for d in demands:
            a=d.old;vs={v.name:v for v in a.variables};chosen=dict(zip(vs,d.selected)) if d.selected is not None else None
            m.pay(len(vs)+len(a.atoms));member_changes=[];roles=[];keys={};valid_old=True;valid_new=True
            for v in vs.values():
                # Existing selected source operator validates *all* declared
                # entity types even though it only reads selected atom slots.
                for subject in v.subjects:
                    m.pay(2);x,y=old.entities.get(subject),new.entities.get(subject)
                    if x!=y:member_changes.append(subject)
                    valid_old&=x==v.kind;valid_new&=y==v.kind
            for atom in a.atoms:
                m.pay(2);r,s=old.schema.get(atom.role),new.schema.get(atom.role)
                expected=(vs[atom.left].kind,vs[atom.right].kind)
                valid_old&=r is not None and (r.domain,r.target)==expected
                valid_new&=s is not None and (s.domain,s.target)==expected
                different=not m.same(r,s,_ROLES)
                if different:roles.append(atom.role)
                for subject in (chosen[atom.left],) if chosen is not None else vs[atom.left].subjects:
                    m.pay();key=(a.context,subject,atom.role);keys[key]=None
                    if key not in all_keys:
                        if len(all_keys)>=limits.max_slots:raise _Limit('demand_slot_bound')
                        all_keys[key]=None
                    if different:schema_changed.add(key)
            if not valid_old:raise _Invalid('old_demand_not_well_typed')
            descriptions.append((tuple(keys),tuple(dict.fromkeys(roles)),tuple(dict.fromkeys(member_changes)),valid_new))
        if method=='owner_merge':
            keys=_merge_changed(old,new,all_keys,m,limits)|schema_changed
            # Charge deterministic filtering over finite requested keys;
            # cannot silently drop an unexamined changed key.
            m.pay(len(all_keys));scan=(k for k in all_keys if k in keys)
        else:scan=iter(all_keys)
        delta={};changes=0
        for key in scan:
            dt=_slot_diff(old,new,key,m,limits)
            if dt is not None:
                changes+=1+len(dt.removed)+len(dt.added)+len(dt.modified)
                if changes>limits.max_changes:raise _Limit('impact_change_bound')
                delta[key]=dt
        impacts=[]
        for n,(keys,roles,members,valid) in enumerate(descriptions):
            m.pay(len(keys)+1);changed=tuple(k for k in keys if k in delta)
            status='new_demand_not_well_typed' if not valid else 'raw_dependency_changed' if changed or roles or members else 'raw_dependencies_unchanged'
            impacts.append(DemandImpact(n,status,changed,roles,members))
        m.cap=budget;check_pins()
        return finish('qualified_impact','raw_demand_comparison_only_no_current_proof',tuple(impacts),tuple(delta.values()))
    except _Limit as e:return finish('deferred',str(e))
    except (_Invalid,ValueError,TypeError,AttributeError,KeyError) as e:return finish('refused',str(e))
