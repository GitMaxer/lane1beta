"""Experimental native DHT temporal edge admission, separate from association.

An observed earlier→later temporal contribution is not a semantic/causal
assertion about the world; reverse edges remain association only. No temporal
edge is inferred from native insertion order in the strict treatment.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

_SCOPE=ContextVar("cam_dht_chronology",default=None)


@contextmanager
def dht_chronology_trial(core,*,mode,anchor_sha256,source_sha256,disposable=False):
    from .cam_episode_chronology import _SCOPE as chrono_scope
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    cs=chrono_scope.get()
    h=core.life.hippo.episodic
    if (mode not in ("legacy_observe","provenance_only","no_temporal")
        or cs is None or cs["core"] is not core or disposable is not True
        or _SCOPE.get() is not None or core._evaluation_depth or core.life.training_active
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or len(h.vsa_dht.episodes_vsa)>128):
        raise ValueError("Exact explicit native chronology owner required")
    s=dict(core=core,h=h,dht=h.vsa_dht,cs=cs,mode=mode,records={},pending=None,rows=[])
    t=_SCOPE.set(s)
    try:
        yield s["rows"]
        if s["pending"] is not None or len(s["rows"])!=len(cs["rows"]) or runtime_source_sha256()!=source_sha256:
            raise RuntimeError("Incomplete native DHT temporal ledger")
    finally:_SCOPE.reset(t)


@contextmanager
def dht_store_provenance_if_scoped(hippo,chronology):
    s=_SCOPE.get()
    if s is None or s["h"] is not hippo:
        yield
        return
    pending=s["cs"]["pending"]
    if (pending is None or chronology!=pending["chronology"] or "terminal_tick" not in pending
        or s["pending"] is not None or not s["core"].life.training_active
        or hippo.vsa_dht is not s["dht"]):
        raise RuntimeError("DHT store lacks actual native terminal chronology")
    s["pending"]=dict(chronology=dict(chronology),terminal_tick=pending["terminal_tick"])
    try:
        yield
        if s["pending"] is not None:raise RuntimeError("Native DHT store was not witnessed")
    finally:s["pending"]=None


def dht_temporal_predecessor_if_scoped(dht,ep_id,legacy_predecessor):
    s=_SCOPE.get()
    if s is None or s["dht"] is not dht:return legacy_predecessor
    from ziwago.memory.hippocampus import _chronology_key,_chronology_conflicts,_provenance_adjacent
    p=s["pending"]
    if p is None or ep_id not in dht.episodes_vsa or ep_id in s["records"]:
        raise RuntimeError("DHT temporal edge lacks actual stored owner")
    current=p["chronology"]
    live={i:r for i,r in s["records"].items() if i in dht.episodes_vsa}
    rec=[*live.values(),current];counts=Counter(_chronology_key(r) for r in rec);conflicts=_chronology_conflicts(rec)
    proven=[i for i,r in live.items() if _provenance_adjacent(r,current,1,counts,conflicts)]
    if len(proven)>1:raise RuntimeError("Contested DHT temporal predecessor")
    selected=(legacy_predecessor if s["mode"]=="legacy_observe" else
              proven[0] if s["mode"]=="provenance_only" and proven else None)
    if selected not in dht.episodes_vsa:selected=None
    p.update(ep_id=ep_id,legacy_predecessor=legacy_predecessor,selected_temporal_predecessor=selected,
             proved_predecessor=proven[0] if proven else None,selected_proven=selected in proven,
             distinct_resident_before=len(live),mode=s["mode"])
    return selected


def finish_dht_store_if_scoped(dht,ep_id,neighbor_weights,concepts):
    s=_SCOPE.get()
    if s is None or s["dht"] is not dht:return
    p=s["pending"]
    if p is None or p.get("ep_id")!=ep_id or ep_id not in dht.episodes_vsa:
        raise RuntimeError("Native DHT graph completion receipt missing")
    prev=p["selected_temporal_predecessor"]
    if prev is not None and (dht.ppr_adj[prev].get(ep_id,0)<.45 or dht.ppr_adj[ep_id].get(prev,0)<.45*.85):
        raise RuntimeError("Native temporal contribution not reflected in actual graph")
    p.update(similarity_associations=sorted((int(i),float(w)) for i,w in neighbor_weights.items()),
             native_concepts=list(concepts or ()),actual_inbound_temporal_weight=None if prev is None else dht.ppr_adj[prev][ep_id],
             actual_reverse_association_weight=None if prev is None else dht.ppr_adj[ep_id][prev])
    s["records"][ep_id]=dict(p["chronology"]);s["rows"].append(p);s["pending"]=None
