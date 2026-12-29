"""Detached hardened Orange09A source-retention reference.

Not an active hook. A trusted future caller must provide actual native self,
cleaned text, ordered full BPE and original filtered BPE. No target IDs.
Unlike the historical callback, an explicit owner argument is required.
"""
from dataclasses import dataclass
from proposal import SourceScope

MAX_IDS=1024
VOCAB=50256

def ids(value):
    if (type(value) not in (tuple,list) or len(value)>MAX_IDS or
           any(type(t) is not int or not 0<=t<VOCAB for t in value)):
        raise ValueError("invalid bounded BPE IDs")
    return tuple(value)

def retain_ordered_cue(full,filtered,cue):
    full,filtered,cue=map(ids,(full,filtered,cue))
    if not cue:return None
    starts=[i for i in range(len(full)-len(cue)+1) if full[i:i+len(cue)]==cue]
    if len(starts)!=1:return None
    selected=set(filtered)
    keep={i for i,t in enumerate(full) if t in selected}
    if tuple(full[i] for i in sorted(keep))!=filtered:return None
    i=starts[0];augmented=keep|set(range(i,i+len(cue)))
    return tuple(full[i] for i in sorted(augmented)),tuple(sorted(augmented-keep))

@dataclass(frozen=True,slots=True)
class Retention:
    effective:tuple[int,...]
    added_positions:tuple[int,...]
    reason:str

class HardenedFallbackRetention:
    def __init__(self,source,core,qualification="fact"):
        if type(source) is not SourceScope:raise TypeError("expected exact source scope")
        if type(qualification) is not str or qualification not in ("source_only","fact"):
            raise ValueError("explicit source qualification")
        source._check(core)
        self._source=source;self._core=core;self._qualification=qualification

    def __call__(self,core,cleaned,full,filtered):
        if core is not self._core:raise ValueError("foreign fallback core")
        s=self._source
        s._check(core)
        if type(cleaned) is not str:raise TypeError("exact cleaned source string")
        full,filtered=ids(full),ids(filtered)
        noop=lambda reason:Retention(filtered,(),reason)
        if (not s._source_valid or not s._current_source() or
                cleaned.encode("utf8")!=s.declaration.raw or full!=s.ids):
            return noop("no_current_exact_source")
        permit=None
        if self._qualification=="fact":
            status,permit=s.fact_registry.qualify(s.query_registry,s.cue,s.context,s.declaration.operation)
            if permit is None:return noop("fact_slot_"+status)
        try:
            # Recheck source context at the use, independent of fact authority.
            s._check(core)
            if not s._current_source():return noop("stale_source")
            if permit is not None and not s.fact_registry.current(permit,s.query_registry,s.cue,s.context,s.declaration.operation):
                return noop("stale_fact")
            result=retain_ordered_cue(full,filtered,s._spans[s.cue.role])
            if result is None:return noop("ambiguous_or_misaligned_cue")
            effective,added=result
            return Retention(effective,added,"retained_observed_cue" if added else "exact_noop")
        finally:
            if permit is not None:s.fact_registry.release(permit)
