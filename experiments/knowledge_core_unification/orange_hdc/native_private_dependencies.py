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

from contextlib import contextmanager,ExitStack
class DependencyLeaseWindow:
    def __init__(self,bridge,dependencies):
        require(type(dependencies)is dict and len(dependencies)<=4095,'bounded actual historical dependency lease window');self.bridge=bridge;self.dependencies=tuple(d for _,d in sorted(dependencies.items()));self._held=[];self._active=False
    def current(self):
        if not self._active:return False
        b=self.bridge
        try:
            for dep,q,cue,ctx,permit in self._held:
                cur=b.query.get(dep.source)
                if b.declared.get(dep.source)is not q or cur is None or cur[0]is not cue or cur[1]is not ctx or cue.revision!=dep.revision or hashlib.sha256(q.raw).hexdigest()!=dep.raw_sha or permit.evidence_digest!=dep.fact_digest or not b.fact_registry.current(permit,b.query_registry,cue,ctx,q.operation):return False
            return len(self._held)==len(self.dependencies)
        except (ValueError,RuntimeError,LookupError,AttributeError):return False
    @contextmanager
    def scope(self):
        require(not self._active and not self._held,'one fresh dependency lease window');b=self.bridge
        try:
            with ExitStack()as releases:
                for dep in self.dependencies:
                    q=b.declared[dep.source];cue,ctx=b.query[dep.source]
                    require(cue.revision==dep.revision and hashlib.sha256(q.raw).hexdigest()==dep.raw_sha,'exact historical actual source before lease')
                    status,p=b.fact_registry.qualify(b.query_registry,cue,ctx,q.operation)
                    if p is not None:
                        self._held.append((dep,q,cue,ctx,p));releases.callback(b.fact_registry.release,p)
                    require(status=='QUALIFIED' and p is not None and p.evidence_digest==dep.fact_digest,'current exact historical fact lease')
                self._active=True
                try:
                    require(self.current(),'exact complete current historical dependency lease window');yield self
                finally:self._active=False
        finally:self._held.clear()
