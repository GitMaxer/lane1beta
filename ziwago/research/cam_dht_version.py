"""Research bitemporal metadata on actual native DHT episode addresses.

The caller supplies the factual declarations; the system neither infers truth
from prompt text nor adds an answer to native retrieval. An eligible address
must remain resident, uniquely owned and physically consistent. Scope filters
only native candidate admission before top-k, not LSH routing or similarity.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .cam_context import FactKey,FactVersion,VersionLedger,capture_dht_address
from .cam_scope_lease import scoped_state,require_live_scope

_SCOPE=ContextVar("cam_dht_version",default=None)


@dataclass(frozen=True)
class VersionDeclaration:
    record_id:str
    key:FactKey
    value:str|None
    valid_from:int|float
    valid_until:int|float|None
    source_id:str
    supersedes:tuple[str,...]=()


@dataclass(frozen=True)
class VersionBinding:
    record:FactVersion
    stable_fact_id:str
    episode_id:int
    address_id:str
    payload_sha256:str
    chronology_items:tuple

    @property
    def chronology(self):
        return dict(self.chronology_items)


@dataclass(frozen=True,eq=False)
class NativeVersionIndex:
    owner:object
    namespace:str
    ledger:VersionLedger
    bindings:tuple[VersionBinding,...]
    compiled:object|None=None


def bind_native_versions(core,pairs,declarations,chronology_receipts,*,anchor_sha256,source_sha256,namespace,disposable=False):
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.memory.hippocampus import _episode_chronology,valid_language_replay_payload
    if (disposable is not True or core._evaluation_depth or core.life.training_active
        or _identity(core)!=anchor_sha256 or runtime_source_sha256()!=source_sha256
        or not isinstance(namespace,str) or not namespace or not 1<=len(pairs)<=128
        or len(pairs)!=len(declarations) or len(pairs)!=len(chronology_receipts)):
        raise ValueError("Exact disposable version attestation required")
    h=core.life.hippo.episodic
    ledger=VersionLedger();bindings=[];seen_ids=set()
    for i,(pair,dec,receipt) in enumerate(zip(pairs,declarations,chronology_receipts,strict=True)):
        if (type(dec) is not VersionDeclaration or receipt["pair_index"]!=i or not receipt["stored"]
            or pair.split!="train" or pair.is_continuation or not pair.is_final):
            raise ValueError("Version metadata must bind actual terminal TRAIN store")
        matches=[(j,e) for j,e in enumerate(h.episodes) if _episode_chronology(e)==receipt["chronology"]]
        if len(matches)!=1:raise ValueError("Missing or contested actual chronology owner")
        j,ep=matches[0];payload=ep[5]
        expected=tuple(int(x) for x in pair.response_ids)+(int(core.eos_token_id),)
        if (not valid_language_replay_payload(payload) or tuple(payload["target_ids"])!=expected
            or payload["key"]!=receipt["episode_key"] or data_sha256(payload["query"])!=receipt["query_sha256"]
            or data_sha256(list(ep[:3]))!=receipt["address_sha256"]
            or (dec.value is not None and tuple(core.encode_text(dec.value))!=tuple(pair.response_ids))):
            raise ValueError("Version declaration does not match actual stored content receipt")
        eid=payload.get("dht_episode_id")
        if type(eid) is not int or eid in seen_ids or not h.check_language_owner_addresses([(j,ep,eid)]).get(j):
            raise ValueError("Missing native DHT owner address")
        adr=capture_dht_address(h.vsa_dht,eid,owner_namespace=namespace)
        if adr.status!="attested":raise ValueError("Native DHT stable address not attested")
        version=FactVersion(dec.record_id,dec.key,dec.value,receipt["terminal_tick"],dec.valid_from,
                            dec.valid_until,dec.source_id,dec.supersedes)
        ledger=ledger.append(version);seen_ids.add(eid)
        fact_id=data_sha256([namespace,dec.key.entity,dec.key.relation,dec.key.context])
        bindings.append(VersionBinding(version,fact_id,eid,adr.address_id,data_sha256(payload),tuple(sorted(receipt["chronology"].items()))))
    if _identity(core)!=anchor_sha256:raise RuntimeError("Read-only version binding mutated receiver")
    return NativeVersionIndex(h,namespace,ledger,tuple(bindings))


def compile_native_version_index(index,*,disposable=False):
    """Compile only the exact existing immutable ledger; native owner remains unchanged."""
    from .cam_compiled_version import CompiledVersionLedger
    if type(index) is not NativeVersionIndex or index.compiled is not None or disposable is not True:
        raise ValueError("Exact explicit native ledger compile required")
    if len(index.bindings)!=len(index.ledger.records) or any(b.record is not r for b,r in zip(index.bindings,index.ledger.records)):
        raise ValueError("Native version record/binding identity mismatch")
    return NativeVersionIndex(index.owner,index.namespace,index.ledger,index.bindings,CompiledVersionLedger(index.ledger))


def resolve_native_eligibility(index,key,*,valid_at,known_at):
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.memory.hippocampus import _episode_chronology
    h=index.owner
    if index.compiled is None:resolution=index.ledger.query(key,valid_at=valid_at,known_at=known_at)
    else:
        from .cam_compiled_version import CompiledVersionLedger
        if type(index.compiled) is not CompiledVersionLedger or index.compiled.ledger is not index.ledger:
            raise ValueError("Compiled ledger does not own actual version index")
        resolution=index.compiled.query(key,valid_at=valid_at,known_at=known_at)
    allowed=[];unavailable=[]
    # Do not silently decide between independent conflicting claims.
    if resolution.status=="known":
        for b in index.bindings:
            if b.record.record_id not in resolution.supporting_records:continue
            adr=capture_dht_address(h.vsa_dht,b.episode_id,owner_namespace=index.namespace)
            matches=[(j,e) for j,e in enumerate(h.episodes) if len(e)>5 and isinstance(e[5],dict)
                     and e[5].get("dht_episode_id")==b.episode_id]
            if (adr.status!="attested" or adr.address_id!=b.address_id or len(matches)!=1):
                unavailable.append(b.record.record_id);continue
            j,ep=matches[0]
            if (_episode_chronology(ep)!=b.chronology or data_sha256(ep[5])!=b.payload_sha256
                or not h.check_language_owner_addresses([(j,ep,b.episode_id)]).get(j)):
                unavailable.append(b.record.record_id);continue
            allowed.append(b.episode_id)
    status=resolution.status if resolution.status!="known" or allowed else "known_not_resident"
    # Eligibility only: no value returned to native retrieval or injected.
    return dict(status=status,allowed_ids=tuple(sorted(allowed)),
                supporting_records=resolution.supporting_records,unavailable=tuple(sorted(unavailable)))


def _bank_digest(dht):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256([dht.episodes_vsa,dht.episode_slot_codes,dht.shard_buckets,
                        dht.ppr_adj,dht.concept_adj,dht.concept_to_episodes,dht.episode_to_concepts])


@contextmanager
def _native_version_scope(index,decision,*,disposable=False):
    from ziwago.organism.trainer_handoff import data_sha256
    if type(index) is not NativeVersionIndex or disposable is not True or _SCOPE.get() is not None:
        raise ValueError("Exact disposable native version retrieval scope required")
    dht=index.owner.vsa_dht
    if not 1<=len(dht.episodes_vsa)<=256:raise ValueError("Bounded native DHT scope")
    digest=_bank_digest(dht)
    s=dict(dht=dht,allowed=frozenset(decision["allowed_ids"]),digest=digest,rows=[],
           scope_status=decision["status"])
    try:
        with scoped_state(_SCOPE,s):
            yield decision,s["rows"]
    finally:
        if _bank_digest(dht)!=digest:
            raise RuntimeError("Scoped native DHT retrieval changed index storage")


@contextmanager
def dht_version_trial(index,key,*,valid_at,known_at,disposable=False):
    if type(index) is not NativeVersionIndex:raise ValueError("Exact native version index")
    decision=resolve_native_eligibility(index,key,valid_at=valid_at,known_at=known_at)
    with _native_version_scope(index,decision,disposable=disposable) as result:
        yield result


@contextmanager
def dht_version_graph_trial(index,keys,*,valid_at,known_at,disposable=False):
    """Union of active metadata versions for explicit context keys, not a
    target-answer list. Native search still supplies actual seed candidates."""
    if (type(index) is not NativeVersionIndex or type(keys) is not tuple
        or not 1<=len(keys)<=128 or any(type(k) is not FactKey for k in keys)
        or len(set(keys))!=len(keys)):
        raise ValueError("Explicit unique graph context keys required")
    decisions=[resolve_native_eligibility(index,k,valid_at=valid_at,known_at=known_at) for k in keys]
    eligible=tuple(sorted({i for d in decisions for i in d["allowed_ids"]}))
    decision=dict(status="versioned_graph_context",allowed_ids=eligible,key_decisions=decisions)
    with _native_version_scope(index,decision,disposable=disposable) as result:
        yield result


def dht_eligible_if_scoped(dht):
    s=require_live_scope(_SCOPE.get())
    if s is None or s["dht"] is not dht:return None
    from .cam_version_batch import deferred_digest_if_batch
    if deferred_digest_if_batch(s):return s["allowed"]
    from ziwago.organism.trainer_handoff import data_sha256
    if _bank_digest(dht)!=s["digest"]:
        raise RuntimeError("Native DHT changed before scoped retrieval")
    return s["allowed"]


def record_dht_version_if_scoped(dht,ranked,inspected):
    s=require_live_scope(_SCOPE.get())
    if s is None or s["dht"] is not dht:return
    if s.get("consumer_only"):raise ValueError("Observed replan is a language-consumer-only scope")
    ids=[i for i,_ in ranked]
    if any(i not in s["allowed"] for i in ids):raise RuntimeError("Temporal candidate leaked")
    s["rows"].append(dict(actual_ids=ids,actual_inspected_records=inspected))


def record_dht_graph_if_scoped(dht,seeds,ranked,chain,concept_chain):
    s=require_live_scope(_SCOPE.get())
    if s is None or s["dht"] is not dht:return
    if s.get("consumer_only"):raise ValueError("Observed replan is a language-consumer-only scope")
    if (any(i not in s["allowed"] for i in (*seeds,*[i for i,_ in ranked],*chain))
        or concept_chain):
        raise RuntimeError("Unversioned graph path reached temporal scope")
    s["rows"].append(dict(kind="ppr",seeds=list(seeds),ranked_ids=[i for i,_ in ranked],
                          chain=list(chain),concept_chain_suppressed=True))


def version_language_filter_if_scoped(dht,ids,scores,*,retained,tick):
    allowed=dht_eligible_if_scoped(dht)
    if allowed is None:return None
    s=require_live_scope(_SCOPE.get());accepted=[(i,v) for i,v in zip(ids,scores,strict=True) if i in allowed]
    extra={}
    if "relation_observed" in s:
        from .cam_relation_prior import observed_relation_choose
        weights,budget,anchor=s["relation_observed"]
        extra.update(eligible_after=[i for i,_ in accepted],eligible_scores=list(accepted),
                     relation_weights=[[i,weights[i]] for i,_ in accepted])
        accepted=observed_relation_choose(accepted,weights,budget,anchor)
    if "observed_replan" in s:
        from .cam_native_context_closure import choose_closed_prefixes
        paths,budget=s["observed_replan"]
        observed=dict(accepted)
        scores_by_id={i:max(0.,float(v)) for i,v in accepted}
        selected,blocked,objective=choose_closed_prefixes(paths,scores_by_id,set(observed),budget)
        extra.update(eligible_after=list(observed),eligible_scores=list(accepted),observed_objective=objective,observed_blocked=list(blocked))
        accepted=[(i,v) for i,v in accepted if i in selected]
    if "observed_requirements" in s:
        from .cam_observed_prefix import observed_prefix_filter
        extra["planned_after"]=[i for i,_ in accepted]
        accepted,missing=observed_prefix_filter(accepted,s["observed_requirements"])
        extra["missing_predecessors"]=missing
    s["rows"].append(dict(kind="language",tick=int(tick),retained=bool(retained),
                          before=list(ids),after=[i for i,_ in accepted],**extra))
    return [i for i,_ in accepted],[v for _,v in accepted]
