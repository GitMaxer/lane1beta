"""Actual live private bank historical source dependency closure, optional research gate."""
from dataclasses import dataclass
import hashlib,json
from native_flat_scope import require
@dataclass(frozen=True)
class Receipt:
    source:str;revision:int;raw_sha:str;fact_digest:str
def from_proof(proof):
    require(type(proof)is dict and type(proof.get('source_id'))is str and type(proof.get('revision'))is int and all(type(proof.get(k))is str and len(proof[k])==64 for k in ('raw_sha','fact_evidence')),'actual source dependency proof')
    return Receipt(proof['source_id'],proof['revision'],proof['raw_sha'],proof['fact_evidence'])
def requalify(bridge,dep):
    f=None
    try:
        q=bridge.declared[dep.source];cue,ctx=bridge.query[dep.source]
        if cue.revision!=dep.revision or hashlib.sha256(q.raw).hexdigest()!=dep.raw_sha:return False
        status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
        return bool(status=='QUALIFIED' and f is not None and f.evidence_digest==dep.fact_digest and bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation))
    except (ValueError,RuntimeError,LookupError,AttributeError):return False
    finally:
        if f is not None:bridge.fact_registry.release(f)

def pin(deps):
    require(type(deps)is dict and all(type(d)is Receipt and sid==d.source for sid,d in deps.items()),'canonical complete actual source dependency map')
    return hashlib.sha256(json.dumps([[sid,d.revision,d.raw_sha,d.fact_digest]for sid,d in sorted(deps.items())],separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
