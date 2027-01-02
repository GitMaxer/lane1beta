"""Explicit whole-record source constraint over separately read native roles.

This is NOT a fallback for arbitrary mixed-source GOA requests. A caller may
explicitly ask for one common acquired page supplying all three typed roles.
Complete source-qualified threshold sets per role are intersected inside the
authorized stock ZAP activation; rank only the exact common pages. Shared
context geometry alone never chooses an identity. Separate G05 mixed-role
selection remains strict and unchanged. Still a candidate, no execution,
physical/semantic claim or graph search.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json,math
from ..goa_orange_reading.reading import LocalReadingSession
from ..goa_orange_reading.role_screen import PreparedRoleSession
from ..goa_orange_reading.conjunction import ConjunctiveSession
from ..goa_orange_native.role_bridge import prepare_native_read,PreparedRoleRead
from ziwago.memory.native_knowledge_core import ROLES
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

@dataclass(frozen=True)
class JointRoleSelection:
    status:str
    prepared:PreparedRoleRead|None=None
    common_sources:tuple[tuple,...]=()
    winner_rank:float|None=None
    margin:float|None=None
    qualification_calls:int=0
    execution_permitted:bool=field(default=False,init=False)


def select_same_page(adapter,reading,results,*,activation,min_gap=.05):
    """Explicit complete threshold conjunction with positive joint rank margin.

    Average role-only scores (each stock ZAP-weighted), not stock full-page C
    score which includes interaction blocks. Completeness is relative to the
    exact activated ZAP domain, not all memory. No implicit reuse of a
    partial/truncated result, even if it happens to contain the winner.
    """
    if not isinstance(adapter,NKB2GeometryPort) or type(reading)not in (LocalReadingSession,PreparedRoleSession)or reading.bank is not adapter.bank:raise ValueError('same live bank required')
    rr=tuple(results)
    if len(rr)!=3 or activation is None or not math.isfinite(min_gap)or min_gap<=0:raise ValueError('explicit full activation and three typed role reads required')
    rr=tuple(reading.qualify_results(*rr,activation=activation));r0=rr[0]
    sig=lambda r:(r.origin_sha,r.bank_revision,r.activation_zones,r.activation_weights,r.activation_pin)
    if r0.activation_pin is None or any(sig(r)!=sig(r0) for r in rr)or any(r.active_roles!=(i,)for i,r in enumerate(rr)):raise ValueError('nonconforming role queries or ZAP activation')
    if any(not r.complete_threshold_set for r in rr):return JointRoleSelection('incomplete_role_conjunction',qualification_calls=1)
    maps=[{h.source:h for h in r.hits}for r in rr]
    sources=tuple(sorted(set(maps[0]).intersection(maps[1],maps[2])))
    return _finish(adapter,sources,maps,rr,r0.bank_revision,min_gap)


def _finish(adapter,sources,maps,stamps,revision,min_gap):
    if not sources:return JointRoleSelection('no_common_source',qualification_calls=1)
    ranked=sorted(((sum(m[s].rank for m in maps)/3.,s)for s in sources),key=lambda v:(-v[0],v[1]))
    best,key=ranked[0];gap=best-ranked[1][0]if len(ranked)>1 else None
    if not math.isfinite(best)or best<=0:return JointRoleSelection('nonpositive_joint_candidate',common_sources=sources,winner_rank=best,margin=gap,qualification_calls=1)
    if gap is not None and gap<min_gap:return JointRoleSelection('ambiguous_joint_candidate',common_sources=sources,winner_rank=best,margin=gap,qualification_calls=1)
    refs=tuple(adapter.view.address(key[0],role)for role in ROLES)
    for a in refs:
        if (a.key,a.revision,a.event,a.page_sha)!=(key[0],key[2],key[3],key[4]):raise ValueError('source changed during joint selection')
    r0=stamps[0]
    evidence=dict(policy='explicit_same_page_conjunction.v1',origin=r0.origin_sha,activation_pin=r0.activation_pin,bank_revision=revision,common_sources=sources,selected=key,joint_rank=best,joint_gap=gap,roles=[dict(role=role,orientation=r.orientation_sha,oriented=r.oriented_sha,threshold=r.threshold,rank=m[key].rank)for role,r,m in zip(ROLES,stamps,maps)])
    advisory=sha256(json.dumps(evidence,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    prepared=prepare_native_read(adapter,refs,atlas_digest=advisory)
    return JointRoleSelection('candidate_only',prepared,sources,best,gap,1)


def select_same_page_conjunction(adapter,reading,result,*,clauses,min_gap=.05):
    """Equivalent exact same-page selection using restricted R05 intersection.

    Subsequent clauses do not pretend to be global top-k; completeness is the
    exact intersection certificate. Verify caller's actual clauses and current
    page identities. Canonicalize role order so scheduling cannot change the
    advisory source lease or floating summation order.
    """
    if not isinstance(adapter,NKB2GeometryPort)or type(reading)is not ConjunctiveSession or reading.bank is not adapter.bank:raise ValueError('same live conjunctive source required')
    if not math.isfinite(min_gap)or min_gap<=0:raise ValueError('positive finite margin required')
    q=reading.qualify_conjunction(result,clauses=tuple(clauses))
    if len(q.stamps)!=3 or {s.active_roles for s in q.stamps}!={(0,),(1,),(2,)}:raise ValueError('three explicit typed role clauses required')
    order=sorted(range(3),key=lambda i:q.stamps[i].active_roles[0]);stamps=tuple(q.stamps[i]for i in order);r0=stamps[0]
    sig=lambda r:(r.origin_sha,r.activation_zones,r.activation_weights,r.activation_pin)
    if r0.activation_pin is None or any(sig(r)!=sig(r0)for r in stamps):raise ValueError('nonconforming role conjunction or ZAP activation')
    if not q.complete or not q.all_clauses_resolved or any(s.limit is not None or s.selected_zones!=s.activation_zones for s in stamps):return JointRoleSelection('incomplete_role_conjunction',qualification_calls=1)
    sources=tuple(sorted(q.confirmed_sources));maps=[{h.source:h.evidence[i]for h in q.candidates}for i in order]
    return _finish(adapter,sources,maps,stamps,q.bank_revision,min_gap)
