"""Wave 39: bounded, versioned cost memory for the isolated Wave38 arbiter.

A checksum detects corruption, not authenticity. Import only trusted
experiment bytes. No weights/state/eligibility or external owner writes.
Prior measurements may influence an economic mode only after target
anchor validation; exact native reuse admission remains entirely separate.
"""
from dataclasses import asdict,dataclass,field
from collections import deque
import hashlib
import json
import math
import statistics
import time
from neuroenergetic_arbitration import Arbiter,Config,Context,Decision,MODES,_Cell,_stats

SCHEMA=3
MAX_BYTES=1_048_576


def _canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")


def _digest(x):
    return hashlib.sha256(_canonical(x)).hexdigest()


def _keys(x,keys):
    if type(x) is not dict or set(x)!=set(keys):raise ValueError("schema fields")


def _int(x,lo,hi):
    if type(x) is not int or not lo<=x<=hi:raise ValueError("integer range")
    return x


def _str(x):
    if type(x) is not str or not x or len(x)>256:raise ValueError("provenance field")
    return x


def _unique_pairs(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate key")
        out[k]=v
    return out


@dataclass(frozen=True)
class Domain:
    implementation: str
    runtime: str
    hardware: str
    threads: str
    protocol: str

    def __post_init__(self):
        for v in asdict(self).values():_str(v)


@dataclass(frozen=True)
class MemoryPolicy:
    ttl_seconds: int=3600
    lease_visits: int=32
    anchor_ratio: float=1.5
    anchor_samples: int=2
    max_validations: int=24
    per_context_validations: int=4

    def __post_init__(self):
        _int(self.ttl_seconds,1,86400)
        _int(self.lease_visits,1,128)
        _int(self.anchor_samples,1,4)
        _int(self.max_validations,0,4096)
        _int(self.per_context_validations,0,128)
        if (type(self.anchor_ratio) not in (int,float) or not math.isfinite(self.anchor_ratio)
                or not 1<self.anchor_ratio<=3):raise ValueError("anchor ratio")


@dataclass
class _Warm:
    candidate: str
    full_rate: float
    candidate_rate: float
    phase: str="anchor"
    anchor_rate: float|None=None
    anchor_rates: list=field(default_factory=list)
    validated_at: int=-1
    visits: int=0


class MetaArbiter(Arbiter):
    """Prior costs have finite target leases. No counterfactual sampling.

    Anchor current full rate against stored full rate; then check the
    stored incumbent (if alternate) once on the target. Reject transfer
    on a material cost shift or loss of benefit. Active lease may end on
    drift/age/visit count. Drop inherited samples on expiry or rejection;
    keep only target observations and never replenish exploration budget.
    """
    def __init__(self,config=Config(),memory_policy=MemoryPolicy()):
        super().__init__(config)
        if type(memory_policy) is not MemoryPolicy:raise ValueError("memory policy")
        self.memory_policy=memory_policy
        self.warm={}
        self.events=[]
        self.loaded_digest=None
        self.origin_ns=None
        self.validations=0
        self.validation_by_context={}

    def _retire(self,context,reason,clear=False):
        self.warm.pop(context,None)
        cell=self.cells[context]
        for m in MODES:
            # Drop transferred samples (negative serial), or all stale
            # target history on a failed anchor except newest actual full.
            cell.samples[m]=deque((t,v) for t,v in cell.samples[m] if t>=0)
        if clear:
            cell.incumbent="full";cell.dwell=0;cell.slow=0;cell.last_mode=None
        self.events.append(dict(serial=self.serial,reason=reason,context=asdict(context)))

    def choose(self,context,ticks):
        if (type(context) is not Context or type(ticks) is not int or not 1<=ticks<=512
                or (ticks-1).bit_length()!=context.horizon_bin or self.pending is not None
                or self.serial>=self.config.max_decisions):
            raise ValueError("unmatched or invalid arbitration decision")
        w=self.warm.get(context)
        if w is None:return super().choose(context,ticks)
        c=self.config;cell=self.cells[context]
        self._fresh(cell)
        if w.phase=="active" and (w.visits>=self.memory_policy.lease_visits
                                  or self.serial-w.validated_at>c.max_age):
            self._retire(context,"lease_expired")
            return super().choose(context,ticks)
        if w.phase=="anchor":
            # Never activate a stale source prior by taking an anchor.
            if _stats(cell.samples["full"],c.min_samples) is None:
                self._retire(context,"prior_expired",True)
                return super().choose(context,ticks)
            mode,reason,explore="full","memory_anchor",False
        elif w.phase=="candidate":
            if (self.validations>=self.memory_policy.max_validations or
                    self.validation_by_context.get(context,0)>=self.memory_policy.per_context_validations):
                self._retire(context,"memory_validation_budget_exhausted",True)
                return super().choose(context,ticks)
            if (self.serial-w.validated_at>c.max_age or
                    _stats(cell.samples[w.candidate],c.min_samples) is None):
                self._retire(context,"candidate_expired",True)
                return super().choose(context,ticks)
            # Validation of the measured prior is a separate finite
            # lifetime resource, not a discovery token or free reset.
            mode,reason,explore=w.candidate,"memory_candidate",False
            self.validations+=1
            self.validation_by_context[context]=self.validation_by_context.get(context,0)+1
        else:
            mode,reason,explore=w.candidate,"memory_lease",False
            cell.dwell+=1
        estim={m:_stats(cell.samples[m],c.min_samples) for m in MODES}
        estimates=tuple((m,*estim[m]) for m in MODES if estim[m] is not None)
        d=Decision(self.serial,context,ticks,mode,reason,explore,estimates)
        self.pending=d
        return d

    def observe(self,decision,elapsed_ns):
        if decision is not self.pending:raise ValueError("unmatched memory measurement")
        w=self.warm.get(decision.context)
        drift=super().observe(decision,elapsed_ns)
        if w is None:return drift
        rate=elapsed_ns/decision.ticks
        ratio=self.memory_policy.anchor_ratio
        if drift:
            self._retire(decision.context,"target_drift",True)
        elif w.phase=="anchor":
            if not 1/ratio<=rate/w.full_rate<=ratio:
                self._retire(decision.context,"anchor_mismatch",True)
            else:
                w.anchor_rates.append(rate)
                if len(w.anchor_rates)<self.memory_policy.anchor_samples:return drift
                w.anchor_rate=statistics.median(w.anchor_rates)
                w.validated_at=self.serial-1
                if w.candidate=="full":
                    w.phase="active";w.validated_at=self.serial-1
                    self.events.append(dict(serial=self.serial,reason="anchor_validated_full",
                                            context=asdict(decision.context)))
                else:w.phase="candidate"
        elif w.phase=="candidate":
            # Compare target candidate to target full AND scale-normalized
            # prior. A cheaper stale prior alone cannot activate a lease.
            expected=w.candidate_rate*w.anchor_rate/w.full_rate
            if (not 1/ratio<=rate/expected<=ratio
                    or not rate<w.anchor_rate*(1-self.config.margin)):
                self._retire(decision.context,"candidate_mismatch",True)
            else:
                w.phase="active";w.validated_at=self.serial-1
                self.cells[decision.context].incumbent=w.candidate
                self.events.append(dict(serial=self.serial,reason="candidate_validated",
                                        context=asdict(decision.context)))
        else:
            w.visits+=1
        return drift


@dataclass(frozen=True)
class LoadResult:
    controller: MetaArbiter
    reason: str
    contexts: int
    samples: int
    digest: str|None


def export_memory(arb,domain,producer,*,now_ns=None,memory_policy=None):
    if type(arb) not in (Arbiter,MetaArbiter) or arb.pending is not None or type(domain) is not Domain:
        raise ValueError("completed trusted arbiter required")
    _str(producer)
    p=getattr(arb,"memory_policy",None)
    if memory_policy is not None and (type(memory_policy) is not MemoryPolicy or
                                      (p is not None and p!=memory_policy)):
        raise ValueError("memory policy export")
    p=p or memory_policy or MemoryPolicy()
    now=_int(time.time_ns() if now_ns is None else now_ns,1,2**63-1)
    if arb.serial<=0:raise ValueError("no completed measurements")
    cells=[]
    inherited=False
    for context,cell in sorted(arb.cells.items(),key=lambda kv:tuple(asdict(kv[0]).values())):
        samples={m:[[arb.serial-t,v] for t,v in cell.samples[m]
                    if 1<=arb.serial-t<=arb.config.max_age] for m in MODES}
        inherited |= any(t<0 and 1<=arb.serial-t<=arb.config.max_age
                         for m in MODES for t,_ in cell.samples[m])
        # Preserve budget counters even when evidence has expired.
        warm=getattr(arb,"warm",{}).get(context)
        ready=(cell.incumbent=="full" and (all(len(samples[m])>=arb.config.min_samples for m in MODES)
               or (warm is not None and warm.phase=="active" and warm.candidate=="full")))
        cells.append(dict(context=asdict(context),samples=samples,incumbent=cell.incumbent,full_ready=ready,
                          exploration=cell.exploration,drift_resets=cell.drift_resets,
                          validations=getattr(arb,"validation_by_context",{}).get(context,0)))
    payload=dict(domain=asdict(domain),config=asdict(arb.config),producer=producer,
                 created_ns=now,origin_ns=getattr(arb,"origin_ns",None) if inherited else now,
                 parent_digest=getattr(arb,"loaded_digest",None),
                 exploration=arb.exploration,drift_resets=arb.drift_resets,
                 memory_policy=asdict(p),validations=getattr(arb,"validations",0),cells=cells)
    envelope=dict(schema=SCHEMA,payload=payload,sha256=_digest(payload))
    data=_canonical(envelope)
    if len(data)>MAX_BYTES:raise ValueError("memory size limit")
    return data


def load_memory(data,domain,config=Config(),policy=MemoryPolicy(),*,now_ns=None,gap=0):
    """Atomic fail-cold import; result reason is explicitly observable."""
    if type(domain) is not Domain or type(config) is not Config or type(policy) is not MemoryPolicy:
        raise ValueError("memory import contract")
    now=_int(time.time_ns() if now_ns is None else now_ns,1,2**63-1)
    _int(gap,0,4096)
    def cold(reason):
        return LoadResult(MetaArbiter(config,policy),reason,0,0,None)
    try:
        if type(data) is not bytes or not 0<len(data)<=MAX_BYTES:return cold("size_or_type")
        env=json.loads(data,object_pairs_hook=_unique_pairs)
        _keys(env,("schema","payload","sha256"))
        if type(env["schema"]) is not int or env["schema"]!=SCHEMA:return cold("schema_version")
        p=env["payload"]
        if env["sha256"]!=_digest(p):return cold("checksum_mismatch")
        _keys(p,("domain","config","producer","created_ns","origin_ns","parent_digest","exploration","drift_resets","memory_policy","validations","cells"))
        _keys(p["domain"],asdict(domain));saved_domain=Domain(**p["domain"])
        if saved_domain!=domain:return cold("domain_mismatch")
        _keys(p["config"],asdict(config));saved_config=Config(**p["config"])
        if saved_config!=config:return cold("config_mismatch")
        _str(p["producer"])
        created=_int(p["created_ns"],1,2**63-1)
        origin=_int(p["origin_ns"],1,created)
        if now<created:return cold("future_timestamp")
        expired=now-origin>policy.ttl_seconds*10**9
        parent=p["parent_digest"]
        if parent is not None and (type(parent) is not str or len(parent)!=64
                                   or any(c not in "0123456789abcdef" for c in parent)):
            raise ValueError("parent digest")
        ex=_int(p["exploration"],0,config.global_exploration)
        resets=_int(p["drift_resets"],0,10**9)
        # Schema 3 binds every policy field, not just validation counters.
        # Neither relaxed TTL/lease nor weaker anchor admission may revive
        # an inherited prior. A policy change starts a different lineage.
        _keys(p["memory_policy"],asdict(policy))
        saved_policy=MemoryPolicy(**p["memory_policy"])
        if saved_policy!=policy:
            return cold("memory_policy_mismatch")
        vlim=policy.max_validations
        clim=policy.per_context_validations
        validations=_int(p["validations"],0,vlim)
        rows=p["cells"]
        if type(rows) is not list or len(rows)>config.max_contexts:raise ValueError("context count")
        arb=MetaArbiter(config,policy);arb.exploration=ex;arb.drift_resets=resets;arb.validations=validations
        ages=set();num=0
        for row in rows:
            _keys(row,("context","samples","incumbent","full_ready","exploration","drift_resets","validations"))
            _keys(row["context"],Context.__dataclass_fields__)
            ctx=Context(**row["context"])
            if (ctx in arb.cells or row["incumbent"] not in MODES or type(row["full_ready"]) is not bool
                    or (row["full_ready"] and row["incumbent"]!="full")):
                raise ValueError("duplicate context or mode")
            cell=_Cell()
            cell.exploration=_int(row["exploration"],0,config.per_context_exploration)
            cell.drift_resets=_int(row["drift_resets"],0,resets)
            arb.cells[ctx]=cell
            arb.validation_by_context[ctx]=_int(row["validations"],0,clim)
            _keys(row["samples"],MODES)
            for m,values in row["samples"].items():
                if type(values) is not list or len(values)>config.window:raise ValueError("sample window")
                last=config.max_age+1
                for item in values:
                    if type(item) is not list or len(item)!=2:raise ValueError("sample pair")
                    age=_int(item[0],1,config.max_age);v=item[1]
                    if (age>=last or age in ages or type(v) not in (int,float)
                            or not math.isfinite(v) or not 0<v<=10**15):
                        raise ValueError("sample data")
                    last=age;ages.add(age)
                    if not expired and age+gap<=config.max_age:
                        cell.samples[m].append((-(age+gap),v));num+=1
            base=_stats(cell.samples["full"],config.min_samples)
            candidate=row["incumbent"]
            chosen=_stats(cell.samples[candidate],config.min_samples)
            if base is not None and chosen is not None and (candidate!="full" or row["full_ready"]):
                arb.warm[ctx]=_Warm(candidate,base[0],chosen[0])
            else:
                # A partial context is a cold context; don't let imported
                # alternative estimates bypass target revalidation.
                for s in cell.samples.values():s.clear()
        if sum(c.exploration for c in arb.cells.values())!=ex:
            raise ValueError("exploration ledger")
        if sum(c.drift_resets for c in arb.cells.values())!=resets:
            raise ValueError("drift ledger")
        if sum(arb.validation_by_context.values())!=validations:
            raise ValueError("validation ledger")
        arb.loaded_digest=env["sha256"]
        arb.origin_ns=origin
        usable=sum(len(s) for c in arb.cells.values() for s in c.samples.values())
        # Expiry drops cost data, but cannot mint either exploration
        # or validation tokens in the same trusted lineage.
        reason="ttl_expired" if expired else "loaded" if arb.warm else "no_fresh_context"
        return LoadResult(arb,reason,len(arb.warm),usable,arb.loaded_digest)
    except (ValueError,TypeError,KeyError,OverflowError,UnicodeError,RecursionError):
        return cold("invalid_memory")
