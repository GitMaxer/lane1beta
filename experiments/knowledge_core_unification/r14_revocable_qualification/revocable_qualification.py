"""Detached R14 revocable source qualification reference.

SourceVersion and QueryWitness must come from the *current trusted external*
source ledger/observer, and qualification_receipt from its independent
FIT/CAL audit. SHA pins bind bytes; they do not authenticate an untrusted
caller. No evidence ledger, persistence, native owner or learning here.
This synchronous wrapper does not promise atomicity with concurrent writers.
"""
from dataclasses import dataclass
import hashlib,math,re,json
import numpy as np
import conditional_transition_authority as R

MARGIN=1e-8  # original R14 FIT/CAL strict signed score floor, no held tuning
_HEX=re.compile(r"[0-9a-f]{64}\Z")
def _pin(x):return type(x)is str and _HEX.fullmatch(x)is not None
def _require(ok,msg):
    if not ok:raise ValueError(msg)
def raw_pin(raw):
    _require(type(raw)is str,"literal raw string")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class SourceVersion:
    lineage:str
    revision:int
    branch_sources:tuple  # current externally verified source-set digests; None means revoked
    qualification_receipt:str  # binds the currently requalified gate/branch permissions
    def __post_init__(self):
        _require(_pin(self.lineage) and type(self.revision)is int and self.revision>=0 and
                 type(self.branch_sources)is tuple and len(self.branch_sources)==2 and
                 all(x is None or _pin(x)for x in self.branch_sources) and
                 _pin(self.qualification_receipt),"current source version")

@dataclass(frozen=True)
class QueryWitness:
    lineage:str
    revision:int
    raw_sha:str
    def __post_init__(self):
        _require(_pin(self.lineage) and type(self.revision)is int and self.revision>=0 and _pin(self.raw_sha),"query witness")

def model_pin(model):
    # Bind represented coefficients AND exact compute support/order. Equal dense
    # matrix alone can hide a changed FP reduction order at inference.
    _require(type(model)is R.Model and model.mode=="learned" and model.banks==2 and model.width==5,"ordinary R14 learned model")
    v,s=model.v,model.support
    _require(type(v)is np.ndarray and type(s)is np.ndarray and v.shape==s.shape==(2,8,5) and
             v.dtype==np.dtype(np.float64) and s.dtype==np.dtype(np.int64) and
             np.isfinite(v).all() and np.all((s>=0)&(s<R.N)) and
             all(len(set(row))==5 for bank in s for row in bank),"finite represented bank")
    h=hashlib.sha256(b"lane1-r14-revocable-model-v1\0")
    for a in (s,v):
        h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes(order="C"))
    return h.hexdigest()

@dataclass(frozen=True)
class Binding:
    source:SourceVersion
    bank_sha:str
    factor:object
    polarity:object
    epsilon:float
    prior:tuple
    permitted:tuple  # only branches independently requalified at this exact source revision
    def __post_init__(self):
        _require(type(self.source)is SourceVersion and _pin(self.bank_sha),"model/source binding")
        _require((self.factor is None and self.polarity is None)or(type(self.factor)is str and self.factor in R.FACTOR_NAMES and
                 type(self.polarity)is int and self.polarity in (-1,1)),"qualified source factor")
        _require(type(self.epsilon)is float and self.epsilon in R.EPS and type(self.prior)is tuple and len(self.prior)==2 and
                 all(type(v)is float and math.isfinite(v) and 0<=v<=1 for v in self.prior)and sum(self.prior)==1.0,"probability law")
        _require(type(self.permitted)is tuple and len(self.permitted)==2 and all(type(v)is bool for v in self.permitted)and
                 all(not v or self.source.branch_sources[i]is not None for i,v in enumerate(self.permitted))and
                 (self.factor is not None or not any(self.permitted)),"requalified active branch")

def qualification_pin(lineage,revision,branch_sources,bank_sha,factor,polarity,epsilon,prior,permitted):
    """Canonical identity for an externally verified qualification envelope.
    Merely computing this hash does not establish trust or qualification."""
    x=dict(schema="lane1.r14.qualification.v1",lineage=lineage,revision=revision,
       branch_sources=branch_sources,bank_sha=bank_sha,factor=factor,polarity=polarity,
       epsilon=epsilon,prior=prior,permitted=permitted)
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def bind(model,source,gate,epsilon,prior,permitted):
    """Call only after independent current source/FIT/CAL qualification.
    No automatic requalification or derivation of external authority.
    """
    _require(type(source)is SourceVersion,"verified source version")
    _require(gate is None or(type(gate)is dict and gate.get("qualified")is True),"qualified gate")
    result=Binding(source,model_pin(model),None if gate is None else gate["factor"],
        None if gate is None else gate["polarity"],epsilon,tuple(prior),tuple(permitted))
    _require(_bound(result),"qualification receipt mismatch")
    return result

def _bound(b):
    s=b.source
    return s.qualification_receipt==qualification_pin(s.lineage,s.revision,s.branch_sources,b.bank_sha,b.factor,b.polarity,
        b.epsilon,b.prior,b.permitted)

def refused(reason):
    return dict(authority=False,distribution=None,branch=None,status=reason)

def query(model,binding,current,witness,raw):
    """Return original positive hypotheses/probability law only when qualified.
    Caller obtains current/witness from trusted live source authority, not a
    cached historical receipt. The result is a detached prediction, not fact.
    """
    if type(binding)is not Binding or type(current)is not SourceVersion or type(witness)is not QueryWitness:
        return refused("missing_current_authority")
    if current!=binding.source:return refused("stale_source_revision")
    if witness.lineage!=current.lineage or witness.revision!=current.revision or type(raw)is not str:
        return refused("unbound_query_source")
    try:
        if witness.raw_sha!=raw_pin(raw):return refused("unbound_query_source")
        if not _bound(binding):return refused("qualification_receipt_mismatch")
        if model_pin(model)!=binding.bank_sha:return refused("stale_model_bank")
        x,f=R.source_view(raw)
        if x.shape!=(R.N,) or not np.isfinite(x).all():return refused("nonfinite_query")
        scores=model.hypotheses(x)
        if scores.shape!=(2,8) or not np.isfinite(scores).all():return refused("nonfinite_scores")
        gate=None if binding.factor is None else dict(factor=binding.factor,polarity=binding.polarity)
        branch=R.from_factor(f,gate)
        active=tuple(k is not None for k in current.branch_sources)
        if branch is None:
            # Unknown factor or unresolved conflict: keep the original two-mode
            # mixture only while both source populations exist. Censored support
            # does not make the survivor certain. Never deterministic authority.
            if not all(active):return refused("censored_unknown_support")
            weights=binding.prior
            if any(w>0 and np.min(np.abs(scores[i]))<=MARGIN for i,w in enumerate(weights)):
                return refused("weak_mixture_hypothesis")
            auth=False
        else:
            if not active[branch]:return refused("withdrawn_branch")
            if not binding.permitted[branch]:return refused("unqualified_branch")
            if np.min(np.abs(scores[branch]))<=MARGIN:return refused("weak_selected_margin")
            weights=(1.,0.)if branch==0 else(0.,1.)
            auth=True
        # Same donor tuple-index and nonzero probability mass; omit zero keys
        # only (uniform epsilon background unchanged, not a different law).
        hypotheses={}
        for i,w in enumerate(weights):
            if w:
                k=R.tuple_index(scores[i]);hypotheses[k]=hypotheses.get(k,0.)+w
        if not hypotheses:return refused("empty_positive_mass")
        conf=binding.epsilon/256.+(1-binding.epsilon)*max(hypotheses.values())
        if model_pin(model)!=binding.bank_sha:return refused("model_changed_during_query")
        return dict(authority=bool(auth and conf>=.9),distribution=hypotheses,epsilon=binding.epsilon,
            branch=branch,confidence=conf,status="qualified"if auth and conf>=.9 else "uncertain")
    except (ValueError,TypeError,RuntimeError,IndexError,KeyError,OverflowError,FloatingPointError):
        return refused("invalid_current_model_or_source")
