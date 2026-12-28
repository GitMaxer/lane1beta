"""Directed actual temporal transition channel for native DHT PageRank.

Unlike native max-fused association weights, the normalized temporal channel
retains a separate prospective successor probability. No unobserved, evicted
or conflicting step is filled; a missing successor is absorbing in that
channel. Optional convex mixture preserves associative flow.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from .cam_context import capture_dht_address
from .cam_dht_version import _bank_digest

_SCOPE=ContextVar("cam_dht_successor",default=None)

@dataclass(frozen=True,eq=False)
class TemporalDHTIndex:
    owner:object
    namespace:str
    address_pairs:tuple
    edges:tuple


def bind_temporal_index(h,dht_receipts,*,namespace,disposable=False):
    from ziwago.memory.hippocampus import _episode_chronology,_chronology_key,_chronology_conflicts,_provenance_adjacent
    if disposable is not True or not isinstance(namespace,str) or not namespace or not 1<=len(dht_receipts)<=128:
        raise ValueError("Exact bounded attested temporal index")
    dht=h.vsa_dht
    records={};addresses=[]
    for r in dht_receipts:
        eid=r["ep_id"];chron=r["chronology"]
        if r["mode"]!="provenance_only" or eid in records:raise ValueError("Only strict observed graph stores admitted")
        if eid not in dht.episodes_vsa:continue
        matches=[(j,e) for j,e in enumerate(h.episodes) if len(e)>5 and isinstance(e[5],dict) and e[5].get("dht_episode_id")==eid]
        if len(matches)!=1:raise ValueError("Missing or contested actual temporal episode")
        j,e=matches[0]
        if _episode_chronology(e)!=chron or not h.check_language_owner_addresses([(j,e,eid)]).get(j):
            raise ValueError("Native chronology/address receipt mismatch")
        captured=capture_dht_address(dht,eid,owner_namespace=namespace)
        if captured.status!="attested":raise ValueError("Actual native address not attested")
        addresses.append((eid,captured.address_id,tuple(sorted(chron.items()))));records[eid]=chron
    count=Counter(_chronology_key(c) for c in records.values());conflicts=_chronology_conflicts(list(records.values()))
    edges=[]
    for r in dht_receipts:
        j=r["ep_id"];i=r["selected_temporal_predecessor"]
        if i is None or i not in records or j not in records:continue
        if not r["selected_proven"] or not _provenance_adjacent(records[i],records[j],1,count,conflicts) or dht.ppr_adj.get(i,{}).get(j,0)<.45:
            raise ValueError("Unwitnessed native temporal edge")
        edges.append((i,j))
    return TemporalDHTIndex(h,namespace,tuple(sorted(addresses)),tuple(sorted(edges)))


@contextmanager
def temporal_dht_trial(index,*,mix,disposable=False):
    if (type(index) is not TemporalDHTIndex or type(mix) not in (int,float) or not math.isfinite(mix)
        or not 0<=mix<=1 or disposable is not True or _SCOPE.get() is not None):
        raise ValueError("Exact bounded native temporal PPR scope")
    from ziwago.memory.hippocampus import _episode_chronology
    h=index.owner;dht=h.vsa_dht;live=set()
    for eid,aid,chron in index.address_pairs:
        address=capture_dht_address(dht,eid,owner_namespace=index.namespace)
        matches=[(j,e) for j,e in enumerate(h.episodes) if len(e)>5 and isinstance(e[5],dict) and e[5].get("dht_episode_id")==eid]
        if address.status=="attested" and address.address_id==aid and len(matches)==1:
            j,e=matches[0]
            if _episode_chronology(e)==dict(chron) and h.check_language_owner_addresses([(j,e,eid)]).get(j):
                live.add(eid)
    valid=[(i,j) for i,j in index.edges if i in live and j in live and dht.ppr_adj.get(i,{}).get(j,0)>=.45]
    nxt=dict(valid)
    if len(nxt)!=len(valid):
        raise RuntimeError("Contested temporal successor graph")
    s=dict(dht=dht,digest=_bank_digest(dht),mix=float(mix),next=nxt,live=frozenset(live),rows=[])
    t=_SCOPE.set(s)
    try:yield s["rows"]
    finally:
        _SCOPE.reset(t)
        if _bank_digest(dht)!=s["digest"]:raise RuntimeError("Temporal graph recall changed resident inventory")


def temporal_dht_query_if_scoped(dht):
    s=_SCOPE.get()
    if s is None or s["dht"] is not dht:return None
    if _bank_digest(dht)!=s["digest"]:raise RuntimeError("Temporal graph changed before recall")
    return s


def temporal_neighbors_if_scoped(dht,scope,u,assoc,eligible=None):
    if scope is None or scope["mix"]==0:return assoc
    if scope["dht"] is not dht:raise RuntimeError("Lost native temporal graph owner")
    mix=scope["mix"]
    nxt=scope["next"].get(u)
    # A missing/filtered successor absorbs in temporal channel. Never take
    # a fabricated alternative just to keep the graph connected.
    if nxt is None or (eligible is not None and nxt not in eligible):nxt=u
    combined={}
    for v,w in assoc or [(u,1.)]:
        if mix<1.:combined[v]=combined.get(v,0.)+(1.-mix)*w
    combined[nxt]=combined.get(nxt,0.)+mix
    return sorted((v,w) for v,w in combined.items() if w>0.)


def finish_temporal_query_if_scoped(dht,scope,seeds,ranked,chain):
    if scope is None:return
    if scope["dht"] is not dht:raise RuntimeError("Lost native temporal graph query")
    witness=[scope["next"].get(i)==j for i,j in zip(chain,chain[1:])]
    if scope["mix"]==1. and not all(witness):raise RuntimeError("Pure temporal path contains an unwitnessed edge")
    scope["rows"].append(dict(mix=scope["mix"],seeds=list(seeds),ranked_ids=[i for i,_ in ranked],
                               path=list(chain),path_edge_temporal=witness))
