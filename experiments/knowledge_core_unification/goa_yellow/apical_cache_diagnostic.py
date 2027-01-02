"""Read-only diagnostic equivalence of *requalified* stock apical cache state.

Stock apical memory_stamp includes process-local id(tensor), data_ptr().
Those IDs are essential to live cache invalidation; they are NOT quotiented
in the runtime, leases, proof, parent pins or physical causal qualification.
Only after a real stock fallback + then real stock hit under current local
owner do we produce a separate diagnostic digest masking just the two
allocator fields of each verified live serialized stamp row. Shape, dtype,
version, tensor content, query, threshold, receipt, all other state remain.
"""
from dataclasses import dataclass
from unittest.mock import patch
import os


@dataclass(frozen=True,slots=True)
class CacheCapture:
    raw_before_sha:str
    raw_after_sha:str
    diagnostic_after_sha:str
    dependency_content:tuple[tuple[str,str|None],...]
    query_sha:str
    receipt_sha:str
    threshold:float
    clock:tuple[int,int]
    fallback_calls:int
    subsequent_hit_calls:int
    allocator_fields:int
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False


@dataclass(frozen=True,slots=True)
class CacheDiagnosticComparison:
    full_raw_post_equal:bool
    diagnostic_post_equal:bool
    independently_requalified:bool
    same_dependency_content:bool
    same_query_receipt_threshold_clock:bool
    # Not parent equality, physical proof, source identity or cache admission.
    physical_equivalence_qualified:bool=False
    @property
    def execution_permitted(self):return False


def _without_cache(snapshot):
    root=dict(snapshot);c=dict(root['core']);c.pop('_apical_episode_cache',None);root['core']=c
    return root


def _diagnostic_digest(snapshot,stamp,dependencies):
    """Strictly compare live/serialized exact stamp before masking copies.

    This helper is private and is never applied to a historical/unqualified
    cache or supplied archive. No raw allocator values escape the digest.
    """
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.moe_cortex import export_runtime_tree
    root=dict(snapshot);state=dict(root['core']);cache=dict(state['_apical_episode_cache'])
    if set(cache)!={'key','memory_stamp','pole_idx','resonance','trace','trace_status'}:
        raise ValueError('unknown stock apical cache schema')
    raw=cache['memory_stamp']
    if raw!=export_runtime_tree(stamp) or type(raw) is not dict or set(raw)!={'__sequence__','items'} or raw['__sequence__']!='tuple' or len(stamp)!=len(dependencies):
        raise ValueError('serialized apical stamp is not the exact current live stamp')
    masked=[];fields=0
    for name,row,encoded in zip(dependencies,stamp,raw['items']):
        if (type(row) is not tuple or row[0]!=name or type(encoded) is not dict or
                set(encoded)!={'__sequence__','items'} or encoded['__sequence__']!='tuple'):
            raise ValueError('unknown apical dependency stamp schema')
        items=list(encoded['items'])
        if len(row)==2 and row[1] is None:pass
        elif (len(row)==6 and type(row[1]) is int and type(row[2]) is int and
              type(row[3]) is tuple and type(row[4]) is str and type(row[5]) is int):
            # Exact field positions from pinned stock _language_apical_memory_stamp.
            # Never mask source name, shape, dtype, tensor version or result.
            items[1]='<diagnostic-allocator-object>';items[2]='<diagnostic-allocator-storage>';fields+=2
        else:raise ValueError('unexpected stock apical allocator stamp shape')
        masked.append({'__sequence__':'tuple','items':items})
    cache['memory_stamp']={'__sequence__':'tuple','items':masked};state['_apical_episode_cache']=cache;root['core']=state
    return data_sha256(root),fields


def capture_requalified_cache(core,query):
    """Observe an existing stock cold/stale fallback followed by a cache hit.

    Caller must hold a paused exclusive stock owner, and use a disposable
    diagnostic/read context: stock lookup may refresh its own cache, which is
    the one allowed state difference here. We do not force invalidation,
    manufacture a receipt, alter a source tensor, or add physical ticks.
    Already-hot cache refuses this certificate (no observed fallback).
    """
    import torch
    from ziwago.organism import flat
    from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(core) is not flat.ZiwagoPureSynapticDialogueOrganismV14 or type(core.dendritic_plateau_readout) is not DendriticPlateauMatrixReadout or
            not isinstance(query,torch.Tensor) or tuple(query.shape)!=(64,) or not bool(torch.isfinite(query).all())):
        raise ValueError('actual stock owner and finite native query required')
    ro=core.dendritic_plateau_readout;dependencies=flat._APICAL_CACHE_DEPENDENCIES
    def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    c=clock();before=core.export_runtime_state();before_sha=data_sha256(before)
    if c[0]!=c[1]:raise ValueError('stock chemistry/cortex clock mismatch')
    threshold=float(ro.apical_min_resonance);calls=[];original=type(ro).resolve_episode_pole
    def observe(obj,q):
        value=original(obj,q)
        if obj is ro:calls.append(value)
        return value
    with patch.object(type(ro),'resolve_episode_pole',observe):
        first=core._language_apical_context(query)
        first_count=len(calls);first_state=core.export_runtime_state();raw=data_sha256(first_state)
        second=core._language_apical_context(query)
        hit_count=len(calls)-first_count
    after=core.export_runtime_state()
    if (first_count!=1 or hit_count!=0 or first is None or second!=first or
        data_sha256(after)!=raw or c!=clock() or data_sha256(_without_cache(before))!=data_sha256(_without_cache(after))):
        raise ValueError('no exact stock fallback→hit or noncache state moved')
    cache=core._apical_episode_cache;admission=flat._APICAL_CACHE_ADMISSIONS.get(core)
    stamp=core._language_apical_memory_stamp(ro);key=core._language_apical_cache_key(query)
    if (type(cache) is not dict or type(admission) is not dict or admission['cache'] is not cache or
            admission['readout']() is not ro or admission['pid']!=os.getpid() or admission['threshold']!=threshold or
            admission['device']!=query.device or cache['key']!=key or cache['memory_stamp']!=stamp or
            flat._apical_receipt_signature(cache)!=admission['receipt'] or first!=cache or
            first is cache or first['trace'] is cache['trace'] or
            not all((ref() is getattr(ro,name,None) and ref() is not None) if ref is not None else not isinstance(getattr(ro,name,None),torch.Tensor)
                    for name,ref in zip(dependencies,admission['sources']))):
        raise ValueError('current stock cache owner/source admission missing')
    if tuple(calls[0])!=(cache['pole_idx'],cache['resonance']):raise ValueError('actual retrieval outcome differs from receipt')
    values=tuple((name,data_sha256(getattr(ro,name)) if isinstance(getattr(ro,name,None),torch.Tensor) else None) for name in dependencies)
    diagnostic,fields=_diagnostic_digest(after,stamp,dependencies)
    receipt_sha=data_sha256((cache['key'],cache['pole_idx'],cache['resonance'],tuple(cache['trace']),cache['trace_status']))
    if data_sha256(core.export_runtime_state())!=raw or c!=clock():raise ValueError('current stock owner moved during diagnostic')
    return CacheCapture(before_sha,raw,diagnostic,values,data_sha256(key),receipt_sha,threshold,c,first_count,hit_count,fields)


def compare_requalified_cache(a,b):
    """Compare only two independently observed captures. Never use as parent pin.

    This is metadata agreement after actual stock lookup; it does not prove a
    physical event, future hit, source identity or semantic usefulness.
    """
    if (type(a) is not CacheCapture or type(b) is not CacheCapture or
        (a.fallback_calls,a.subsequent_hit_calls,b.fallback_calls,b.subsequent_hit_calls)!=(1,0,1,0)):
        raise ValueError('independently observed fallback/hit captures required')
    same_dep=a.dependency_content==b.dependency_content
    same_receipt=(a.query_sha,a.receipt_sha,a.threshold,a.clock)==(b.query_sha,b.receipt_sha,b.threshold,b.clock)
    return CacheDiagnosticComparison(a.raw_after_sha==b.raw_after_sha,
        same_dep and same_receipt and a.allocator_fields==b.allocator_fields and a.diagnostic_after_sha==b.diagnostic_after_sha,
        True,same_dep,same_receipt)
