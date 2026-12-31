"""Owner-local, read-only native query receipt session (research reference).

Trusted reader and runner are supplied by the actual owner integration. HMAC
authenticates this process's issued evidence; it does not certify external facts
or sandbox hostile callbacks. No target is sent into the native runner.
"""
from dataclasses import dataclass
import hashlib, hmac, json, secrets
from ..purple_vsa2_retention_admission_p347.gate import digest, pin, tokens, normalize

def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

@dataclass(frozen=True)
class Snapshot:
    owner: str
    state: str
    rng: str
    global_w: str
    local_a: str
    runtime: str
    def __post_init__(self):
        for v in vars(self).values():pin(v)
    def stamp(self):return digest(vars(self))

@dataclass(frozen=True)
class QuerySpec:
    group: str
    prompt: str
    target: tuple | None
    def __post_init__(self):
        if type(self.group) is not str or not self.group or type(self.prompt) is not str or not self.prompt:
            raise ValueError("invalid query specification")
        if self.target is not None:
            if type(self.target) is not tuple or not tokens(list(self.target)):raise ValueError("invalid target")
    @property
    def source(self):return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()
    def manifest(self):return (self.group,self.source,self.target)

@dataclass(frozen=True)
class QueryPlan:
    specs: tuple
    sha: str
    @classmethod
    def create(cls,specs):
        specs=tuple(specs)
        if not specs or any(type(q)is not QuerySpec for q in specs) or len({q.source for q in specs})!=len(specs):
            raise ValueError("nonempty unique query manifest required")
        return cls(specs,digest([q.manifest() for q in specs]))

class Session:
    def __init__(self, plan, snapshot, phase, reader, runner, *, expected_plan):
        if type(plan)is not QueryPlan or plan.sha!=pin(expected_plan) or digest([q.manifest()for q in plan.specs])!=plan.sha:
            raise ValueError("changed or stale planned cohort")
        if type(snapshot)is not Snapshot or phase not in ("baseline","monitor","confirmation"):
            raise ValueError("invalid snapshot or phase")
        if not callable(reader) or not callable(runner):raise TypeError("owner reader and native runner required")
        if reader()!=snapshot:raise ValueError("initial native checkpoint mismatch")
        self._plan=plan;self._snapshot=snapshot;self._phase=phase;self._reader=reader;self._runner=runner
        self._nonce=secrets.token_hex(32);self.__key=secrets.token_bytes(32);self._rows=[];self._closed=False;self._failed=False
    def _mac(self,body):return hmac.new(self.__key,canonical(body),hashlib.sha256).hexdigest()
    def step(self):
        if self._closed or self._failed or len(self._rows)>=len(self._plan.specs):raise RuntimeError("session unavailable")
        ordinal=len(self._rows);q=self._plan.specs[ordinal]
        try:
            if self._reader()!=self._snapshot:raise ValueError("native before-state mismatch")
            observed=self._runner(q.prompt) # target exclusively evaluator-side.
            if type(observed)is not dict or set(observed)&{"target","correct","source","group"}:
                raise ValueError("runner must not issue target or source authority")
            if self._reader()!=self._snapshot:raise ValueError("native query changed protected state/RNG/W/A")
            row=dict(observed,source=q.source,target=None if q.target is None else list(q.target))
            normalize({q.group:[row]})
            body=dict(session=self._nonce,plan=self._plan.sha,snapshot=self._snapshot.stamp(),
                      owner=self._snapshot.owner,phase=self._phase,ordinal=ordinal,group=q.group,row=row)
            # Copy through canonical serialization, not references to caller-owned mutable data.
            seal=json.loads(canonical(body));self._rows.append((seal,self._mac(seal)))
        except BaseException:
            self._failed=True
            raise
        return ordinal
    def finish(self):
        if self._closed or self._failed or len(self._rows)!=len(self._plan.specs):
            raise RuntimeError("incomplete or failed session")
        if self._reader()!=self._snapshot:
            self._failed=True;raise ValueError("native finish-state mismatch")
        self._closed=True
        body=dict(session=self._nonce,plan=self._plan.sha,snapshot=self._snapshot.stamp(),phase=self._phase,
                  rows=[dict(body=b,mac=m)for b,m in self._rows])
        sealed=json.loads(canonical(body))
        return dict(body=sealed,mac=self._mac(sealed))
    def verify(self,bundle,*,expected_snapshot,expected_phase,expected_plan):
        if not self._closed or self._failed:raise ValueError("no finished authority")
        if type(bundle)is not dict or set(bundle)!={"body","mac"} or not hmac.compare_digest(self._mac(bundle["body"]),pin(bundle["mac"])):
            raise ValueError("invalid bundle seal")
        b=bundle["body"]
        if (expected_snapshot!=self._snapshot or expected_phase!=self._phase or pin(expected_plan)!=self._plan.sha
                or b["session"]!=self._nonce or b["snapshot"]!=self._snapshot.stamp() or b["phase"]!=self._phase or b["plan"]!=self._plan.sha):
            raise ValueError("foreign receipt context")
        if len(b["rows"])!=len(self._plan.specs):raise ValueError("missing receipt")
        groups={}
        for i,(entry,q)in enumerate(zip(b["rows"],self._plan.specs)):
            if not hmac.compare_digest(self._mac(entry["body"]),pin(entry["mac"])):raise ValueError("invalid receipt seal")
            r=entry["body"]
            if (r["ordinal"]!=i or r["session"]!=self._nonce or r["plan"]!=self._plan.sha or r["snapshot"]!=self._snapshot.stamp()
                    or r["owner"]!=self._snapshot.owner or r["phase"]!=self._phase or r["group"]!=q.group
                    or r["row"]["source"]!=q.source or r["row"]["target"]!=(None if q.target is None else list(q.target))):
                raise ValueError("receipt chronology or source mismatch")
            groups.setdefault(q.group,[]).append(r["row"])
        normalize(groups)
        return groups
