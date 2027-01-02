"""Detached, fail-closed GOA operator API. No native/HKB writes."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace
from enum import Enum
from collections import defaultdict
from types import MappingProxyType
from typing import Callable
import hashlib, json, math, itertools
import numpy as np
from group_solver import solver,P,N,U

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),default=lambda z:asdict(z)).encode()).hexdigest()

class Task(str,Enum):
    LOOKUP="lookup"; PATH="path"; CLIQUE="clique"; PLEX="plex2"; QUASI="quasi80"; RANK="rank"; OBSERVE="observe"

@dataclass(frozen=True)
class Role:
    name:str
    subject_type:str
    object_type:str
    symmetric:bool=False
    functional:bool=False

@dataclass(frozen=True)
class Fact:
    row_id:str; context:str; subject:str; role:str; object:str; positive:bool; source:str

@dataclass(frozen=True)
class Snapshot:
    owner:str
    entities:tuple[tuple[str,str],...]
    roles:tuple[Role,...]
    facts:tuple[Fact,...]
    revision:str="v1"
    version:str=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    _rows:object=field(init=False,repr=False,compare=False)
    _types:object=field(init=False,repr=False,compare=False)
    _roles:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if not isinstance(self.entities,tuple) or not isinstance(self.roles,tuple) or not isinstance(self.facts,tuple) or any(not isinstance(e,tuple) or len(e)!=2 for e in self.entities):raise ValueError("immutable tuple inputs required")
        types=dict(self.entities);roles={r.name:r for r in self.roles};rows={f.row_id:f for f in self.facts}
        if len(types)!=len(self.entities) or len(roles)!=len(self.roles) or len(rows)!=len(self.facts):raise ValueError("duplicate IDs")
        if not self.owner or not self.revision:raise ValueError("missing owner/revision")
        index=defaultdict(list)
        for r in self.roles:
            if r.symmetric and (r.subject_type!=r.object_type or r.functional):raise ValueError("symmetric compatibility must be same type and nonfunctional")
        for f in self.facts:
            if f.role not in roles or f.subject not in types or f.object not in types or not f.row_id or not f.context or not f.source or type(f.positive) is not bool:raise ValueError("invalid fact")
            r=roles[f.role]
            if types[f.subject]!=r.subject_type or types[f.object]!=r.object_type:raise ValueError("typed fact mismatch")
            index[(f.context,f.subject,f.role)].append((f.object,f))
            if r.symmetric and f.subject!=f.object:index[(f.context,f.object,f.role)].append((f.subject,f))
        object.__setattr__(self,"_index",MappingProxyType({k:tuple(sorted(v,key=lambda z:(z[0],z[1].row_id))) for k,v in index.items()}))
        object.__setattr__(self,"_rows",MappingProxyType(rows)); object.__setattr__(self,"_types",MappingProxyType(types));object.__setattr__(self,"_roles",MappingProxyType(roles))
        object.__setattr__(self,"version",digest([self.owner,self.revision,sorted(self.entities),[asdict(r) for r in sorted(self.roles,key=lambda v:v.name)],[asdict(f) for f in sorted(self.facts,key=lambda v:v.row_id)]]))

@dataclass(frozen=True)
class Request:
    owner:str; version:str; context:str; case_id:str; task:Task
    subject:str=""
    target:str=""
    roles:tuple[str,...]=()
    candidates:tuple[str,...]=()
    # Optional candidate domain is explicit. Never infer completeness beyond it.
    def binding(self):
        return digest(asdict(self))
    def scope(self):
        return digest([self.owner,self.version,self.context,self.case_id,self.roles,self.candidates])

@dataclass(frozen=True)
class Budget:
    lookups:int=1024
    rows:int=8192
    pairs:int=65536
    states:int=8192
    rank_ops:int=65536
    measurements:int=16
    def __post_init__(self):
        if any(type(v) is not int or v<0 for v in asdict(self).values()):raise ValueError("budget nonnegative integer")
class Exhausted(Exception):pass
class Meter:
    def __init__(self,b:Budget):self.b=asdict(b); self.used={k:0 for k in self.b}
    def charge(self,key,n=1):
        if n<0 or self.used[key]+n>self.b[key]:raise Exhausted(key)
        self.used[key]+=n
    def left(self,key):return self.b[key]-self.used[key]

@dataclass(frozen=True)
class Chart:
    request_binding:str
    scores:tuple[tuple[str,float],...]
    chart_id:str
    # externally qualified, candidate-only chart; scope checked by caller + our binding
    qualification:str="candidate_only"

@dataclass(frozen=True)
class Observation:
    source:str; owner:str; version:str; context:str; case_id:str; role:str
    subject:str; object:str; epoch:str; value:int

@dataclass(frozen=True)
class SourcePolicy:
    epoch:str
    source_roots:tuple[tuple[str,str],...]
    def __post_init__(self):
        if not isinstance(self.source_roots,tuple) or any(not isinstance(x,tuple) or len(x)!=2 for x in self.source_roots) or len(dict(self.source_roots))!=len(self.source_roots) or not self.epoch or any(not a or not b for a,b in self.source_roots):raise ValueError("invalid source roots")

@dataclass(frozen=True)
class ProposedPair:
    i:str;j:str;value:int;observations:tuple[Observation,Observation]
@dataclass(frozen=True)
class Proposal:
    scope:str
    # source policy pin prevents reuse under revised source policy.
    source_pin:str
    pairs:tuple[ProposedPair,...]=()

@dataclass(frozen=True)
class Witness:
    subject:str;role:str;object:str;row_ids:tuple[str,...];status:str

@dataclass(frozen=True)
class Attempt:
    subject:str;object:str;status:str;observations:tuple[Observation,...]=()

@dataclass(frozen=True)
class Outcome:
    request_binding:str
    status:str
    complete:bool
    values:tuple[str,...]=()
    witnesses:tuple[Witness,...]=()
    unknown:tuple[tuple[str,str],...]=()
    proposed:tuple[ProposedPair,...]=()
    proposal:Proposal|None=None
    attempts:tuple[Attempt,...]=()
    work:tuple[tuple[str,int],...]=()
    reason:str=""
    # Explicitly no executable or authoritative mutation permission.
    authority_write_permitted:bool=False
    execution_permitted:bool=False

def validate(s,r):
    if not isinstance(r.task,Task):return "invalid_task"
    if (r.owner,r.version)!=(s.owner,s.version):return "stale_or_wrong_owner"
    if not r.context or not r.case_id:return "missing_scope"
    if not isinstance(r.roles,tuple) or not isinstance(r.candidates,tuple):return "mutable_request"
    if len(set(r.candidates))!=len(r.candidates) or any(v not in s._types for v in r.candidates):return "invalid_candidates"
    if any(v not in s._roles for v in r.roles):return "unknown_role"
    if r.task in (Task.LOOKUP,Task.PATH):
        if not r.roles or (r.task==Task.LOOKUP and len(r.roles)!=1) or r.subject not in s._types or r.candidates:return "invalid_query"
        rs=[s._roles[k] for k in r.roles]
        if s._types[r.subject]!=rs[0].subject_type or any(a.object_type!=b.subject_type for a,b in zip(rs,rs[1:])):return "type_mismatch"
        if r.target and (r.target not in s._types or s._types[r.target]!=rs[-1].object_type):return "type_mismatch"
    elif r.task in (Task.CLIQUE,Task.PLEX,Task.QUASI,Task.OBSERVE):
        if len(r.roles)!=1 or not r.candidates or r.subject or r.target:return "invalid_group"
        rr=s._roles[r.roles[0]]
        if not rr.symmetric or any(s._types[v]!=rr.subject_type for v in r.candidates):return "type_mismatch"
    elif r.task==Task.RANK:
        if not r.candidates or r.subject or r.target:return "invalid_rank"
    return ""

def result(r,m,status,complete=False,**kw):
    return Outcome(r.binding(),status,complete,work=tuple(sorted(m.used.items())),**kw)

def slot(s,r,subject,role,m):
    m.charge("lookups")
    raw=s._index.get((r.context,subject,role),())
    # atomic row charge; partial indexed slots never represented as complete.
    m.charge("rows",len(raw))
    out=defaultdict(list)
    for endpoint,f in raw:out[endpoint].append(f)
    return {k:tuple(v) for k,v in out.items()}

def classify(rows):
    pos=any(x.positive for x in rows);neg=any(not x.positive for x in rows)
    return "conflict" if pos and neg else "positive" if pos else "negative" if neg else "unknown"

def functional_conflict(s,role,rows):
    return s._roles[role].functional and sum(any(f.positive for f in fs) for fs in rows.values())>1

def witness(subject,role,target,rows):
    return Witness(subject,role,target,tuple(sorted(f.row_id for f in rows)),classify(rows))

def chart_order(r,chart,m):
    if chart is None:return None
    if chart.request_binding!=r.binding() or chart.qualification!="candidate_only" or not chart.chart_id:raise ValueError("wrong_chart_scope")
    a=dict(chart.scores)
    if len(a)!=len(chart.scores) or set(a)!=set(r.candidates) or any(not math.isfinite(x) for x in a.values()):raise ValueError("invalid_chart")
    m.charge("rank_ops",len(a))
    return tuple(sorted(a,key=lambda k:(a[k],k)))

def pair_key(i,j):
    return tuple(sorted((i,j)))

def check_pair(r,p,policy):
    if (not isinstance(p,ProposedPair) or not isinstance(policy,SourcePolicy)
        or type(p.observations) is not tuple or len(p.observations)!=2
        or any(not isinstance(z,Observation) or type(z.value) is not int for z in p.observations)
        or not isinstance(p.i,str) or not isinstance(p.j,str)):
        return False
    if p.i>=p.j or p.i not in r.candidates or p.j not in r.candidates or (type(p.value) is not int or p.value not in (P,N)):return False
    x,y=p.observations;roots=dict(policy.source_roots)
    for z in (x,y):
        if (z.owner,z.version,z.context,z.case_id,z.role,z.subject,z.object,z.epoch,z.value)!=(r.owner,r.version,r.context,r.case_id,r.roles[0],p.i,p.j,policy.epoch,p.value):return False
        if z.source not in roots:return False
    return roots[x.source]!=roots[y.source]

def group_matrix(s,r,m,proposal=None,policy=None):
    n=len(r.candidates);a=np.zeros((n,n),np.int8);np.fill_diagonal(a,P);evidence={}
    # read each indexed slot fully once; role symmetry contract.
    for i,x in enumerate(r.candidates):
        if i==n-1:break
        rows=slot(s,r,x,r.roles[0],m)
        for j in range(i+1,n):
            m.charge("pairs")
            y=r.candidates[j];w=witness(x,r.roles[0],y,rows.get(y,()))
            evidence[pair_key(x,y)]=w
            # conflict excludes group but remains distinct in witness.
            a[i,j]=a[j,i]=P if w.status=="positive" else N if w.status in ("negative","conflict") else U
    proposed={}
    if proposal is not None:
        if not isinstance(proposal,Proposal) or not isinstance(policy,SourcePolicy) or type(proposal.pairs) is not tuple or proposal.scope!=r.scope() or proposal.source_pin!=digest(asdict(policy)):raise ValueError("stale_or_wrong_proposal")
        for p in proposal.pairs:
            if not check_pair(r,p,policy):raise ValueError("invalid_proposal")
            k=(p.i,p.j)
            if k in proposed or evidence[k].status!="unknown":raise ValueError("invalid_proposal")
            i,j=(r.candidates.index(v) for v in k);a[i,j]=a[j,i]=p.value;proposed[k]=p
    return a,evidence,proposed

def group_search(a,mode,m):
    # C05 actual code; preprocessing compares two full sign matrices.
    m.charge("pairs",2*len(a)*len(a))
    z=solver(a,mode,m.left("states"),"exact",m.left("pairs"))
    m.charge("states",z["states"]);m.charge("pairs",z["pairs"])
    return z

def group_outcome(r,m,a,evidence,proposed,z):
    g=tuple(r.candidates[i] for i in z["group"]); ws=[];un=[];pr=[]
    if not g:return result(r,m,"unresolved",reason="no_group_before_cap")
    for i,j in itertools.combinations(g,2):
        k=pair_key(i,j);w=evidence[k]
        if k in proposed:pr.append(proposed[k])
        elif w.status=="positive":ws.append(w)
        elif w.status=="unknown":un.append(k)
        else:raise AssertionError("contradiction admitted")
    if un:status="hypothesis"
    elif pr:status="proposal_supported"
    else:status="observed_pairwise"
    if not z["complete"]:status="bounded_"+status
    return result(r,m,status,z["complete"],values=g,witnesses=tuple(ws),unknown=tuple(un),proposed=tuple(pr),reason="maximum only within explicit candidate domain" if z["complete"] else "cap; no maximality claim")

def observe_plan(a,r,m,used):
    n=len(a)
    m.charge("rank_ops",n*n+n**3)
    pos=(a==P);np.fill_diagonal(pos,False);deg=pos.sum(1);common=pos.astype(np.int64)@pos.astype(np.int64).T
    pool=[]
    for i,j in itertools.combinations(range(n),2):
        if a[i,j]==U and pair_key(r.candidates[i],r.candidates[j]) not in used:pool.append((i,j))
    # rank only known-positive topology; no guessed truth.
    m.charge("rank_ops",len(pool))
    if not pool:return None
    i,j=min(pool,key=lambda p:(-int(common[p]),-int(deg[p[0]]+deg[p[1]]),pair_key(r.candidates[p[0]],r.candidates[p[1]])))
    return i,j

def dispatch(s:Snapshot,r:Request,b:Budget=Budget(),*,chart:Chart|None=None,proposal:Proposal|None=None,policy:SourcePolicy|None=None,measure:Callable|None=None,sources:tuple[str,str]|None=None)->Outcome:
    m=Meter(b);err=validate(s,r)
    if err:return result(r,m,"refused",reason=err)
    try:
        # Chart is a scoped ranking operator, not a mandatory filter for logical queries.
        if chart is not None and r.task!=Task.RANK:return result(r,m,"refused",reason="chart_only_for_rank")
        if proposal is not None and r.task in (Task.LOOKUP,Task.PATH,Task.RANK):return result(r,m,"refused",reason="proposal_not_authority")
        if r.task==Task.RANK:
            order=chart_order(r,chart,m)
            if order is None:return result(r,m,"unresolved",reason="missing_chart")
            return result(r,m,"candidate_only",True,values=order,reason="complete ranking only over supplied candidates")
        if r.task==Task.LOOKUP:
            rows=slot(s,r,r.subject,r.roles[0],m)
            if functional_conflict(s,r.roles[0],rows):
                ws=tuple(witness(r.subject,r.roles[0],k,v) for k,v in sorted(rows.items()))
                return result(r,m,"map_conflict",True,witnesses=ws,reason="functional role has multiple positive endpoints")
            if r.target:
                w=witness(r.subject,r.roles[0],r.target,rows.get(r.target,()))
                return result(r,m,w.status,True,values=(r.target,) if w.status=="positive" else (),witnesses=(w,) if w.row_ids else ())
            ws=tuple(witness(r.subject,r.roles[0],k,v) for k,v in sorted(rows.items()))
            return result(r,m,"observed_slot",True,values=tuple(w.object for w in ws if w.status=="positive"),witnesses=ws,reason="complete indexed slot; not closed-world negation")
        if r.task==Task.PATH:
            # fixed typed role sequence, exhaustive reachable endpoint frontier.
            frontier={r.subject:()}
            for role in r.roles:
                nxt={}
                for x,path in sorted(frontier.items()):
                    m.charge("states")
                    sl=slot(s,r,x,role,m)
                    if functional_conflict(s,role,sl):return result(r,m,"map_conflict",reason="functional path slot has multiple positive endpoints")
                    for y,rows in sorted(sl.items()):
                        w=witness(x,role,y,rows)
                        if w.status=="positive" and y not in nxt:nxt[y]=path+(w,)
                frontier=nxt
            if r.target:
                return result(r,m,"positive_witness" if r.target in frontier else "unknown",True,values=(r.target,) if r.target in frontier else (),witnesses=frontier.get(r.target,()),reason="fixed role path, no negative inference")
            # one path per endpoint, flatten in sorted endpoint order.
            return result(r,m,"observed_paths",True,values=tuple(sorted(frontier)),witnesses=tuple(w for k in sorted(frontier) for w in frontier[k]),reason="all observable conflict-free endpoints, no recursive rule closure")
        a,evidence,proposed=group_matrix(s,r,m,proposal,policy)
        if r.task in (Task.CLIQUE,Task.PLEX,Task.QUASI):
            z=group_search(a,{Task.CLIQUE:"clique",Task.PLEX:"plex2",Task.QUASI:"quasi80"}[r.task],m)
            return group_outcome(r,m,a,evidence,proposed,z)
        if r.task==Task.OBSERVE:
            if measure is None or sources is None or policy is None or len(sources)!=2:return result(r,m,"refused",reason="missing_sensor_or_policy")
            roots=dict(policy.source_roots)
            if any(k not in roots for k in sources) or roots[sources[0]]==roots[sources[1]]:return result(r,m,"refused",reason="aliased_or_untrusted_sources")
            used=set(proposed); attempts=[]; reason="budget_or_no_unknown"
            while m.left("measurements")>=2:
                try:p=observe_plan(a,r,m,used)
                except Exhausted as ex:reason=f"budget:{ex}";break
                if p is None:reason="no_unknown";break
                i,j=p;x,y=pair_key(r.candidates[i],r.candidates[j]);used.add((x,y))
                obs=[]
                for source in sources:
                    m.charge("measurements")
                    try:obs.append(measure(source,r,x,y))
                    except Exception:
                        # External port failure is not evidence or a retry instruction.
                        attempts.append(Attempt(x,y,"sensor_error",tuple(z for z in obs if isinstance(z,Observation))))
                        reason="sensor_error";break
                if reason=="sensor_error":break
                # invalid observations are only refusals; never change authority.
                if any(not isinstance(z,Observation) for z in obs):
                    attempts.append(Attempt(x,y,"invalid_observation"));continue
                q=ProposedPair(x,y,obs[0].value,tuple(obs))
                if not check_pair(r,q,policy) or tuple(z.source for z in obs)!=sources:
                    attempts.append(Attempt(x,y,"refused",tuple(obs)));continue
                attempts.append(Attempt(x,y,"proposal_attested",tuple(obs)))
                proposed[(x,y)]=q;a[i,j]=a[j,i]=q.value
            prop=Proposal(r.scope(),digest(asdict(policy)),tuple(proposed[k] for k in sorted(proposed)))
            return result(r,m,"proposal_only",False,proposal=prop,proposed=prop.pairs,attempts=tuple(attempts),reason=reason)
    except Exhausted as ex:return result(r,m,"unresolved",reason=f"budget:{ex}")
    except (ValueError,TypeError,KeyError) as ex:return result(r,m,"refused",reason=str(ex))
    return result(r,m,"refused",reason="unknown_task")

def verify_positive_witness(s,r,o):
    """Independent source-row check for lookup & one fixed target path only.
    Does not verify completeness or maximality. Never accepts proposal/chart."""
    if validate(s,r) or o.request_binding!=r.binding() or o.proposed or o.unknown or o.authority_write_permitted or o.execution_permitted:return False
    if r.task not in (Task.LOOKUP,Task.PATH) or not r.target:return False
    if o.status not in ("positive","positive_witness") or o.values!=(r.target,):return False
    current=r.subject
    if len(o.witnesses)!=len(r.roles):return False
    for role,w in zip(r.roles,o.witnesses):
        if (w.subject,w.role,w.status)!=(current,role,"positive"):return False
        sl=defaultdict(list)
        for y,f in s._index.get((r.context,current,role),()):sl[y].append(f)
        if functional_conflict(s,role,sl):return False
        rows=tuple(sl.get(w.object,()))
        if not rows or any(not f.positive for f in rows) or tuple(sorted(f.row_id for f in rows))!=w.row_ids:return False
        current=w.object
    return current==r.target

def verify_group_receipt(s,r,o,proposal=None,policy=None):
    """Independent membership + exact local pair witness verification.
    Never verifies optimality, never makes proposal authoritative.
    """
    if validate(s,r) or o.request_binding!=r.binding() or r.task not in (Task.CLIQUE,Task.PLEX,Task.QUASI):return False
    if not o.values or len(set(o.values))!=len(o.values) or any(v not in r.candidates for v in o.values):return False
    if o.authority_write_permitted or o.execution_permitted:return False
    if proposal is not None:
        if not isinstance(proposal,Proposal) or not isinstance(policy,SourcePolicy) or type(proposal.pairs) is not tuple or proposal.scope!=r.scope() or proposal.source_pin!=digest(asdict(policy)):return False
        pmap={}
        for p in proposal.pairs:
            if not check_pair(r,p,policy):return False
            k=(p.i,p.j)
            if k in pmap:return False
            if any(y==p.j for y,_ in s._index.get((r.context,p.i,r.roles[0]),())):return False
            pmap[k]=p
    else:pmap={}
    expected_w=[];expected_u=[];expected_p=[];miss={v:0 for v in o.values}
    for x,y in itertools.combinations(o.values,2):
        k=pair_key(x,y)
        rows=tuple(f for v,f in s._index.get((r.context,x,r.roles[0]),()) if v==y)
        if rows:
            if any(not f.positive for f in rows):return False
            expected_w.append(witness(x,r.roles[0],y,rows))
        elif k in pmap:
            if pmap[k].value!=P:return False
            expected_p.append(pmap[k])
        else:
            expected_u.append(k);miss[x]+=1;miss[y]+=1
    n=len(o.values)
    if r.task==Task.CLIQUE and expected_u:return False
    if r.task==Task.PLEX and max(miss.values(),default=0)>1:return False
    if r.task==Task.QUASI and 5*len(expected_u)>n*(n-1)//2:return False
    status="hypothesis" if expected_u else "proposal_supported" if expected_p else "observed_pairwise"
    if not o.complete:status="bounded_"+status
    # Verifier does NOT authenticate o.complete: caller must independently verify search completeness.
    return (o.status==status and tuple(expected_w)==o.witnesses and tuple(expected_u)==o.unknown and tuple(expected_p)==o.proposed)
