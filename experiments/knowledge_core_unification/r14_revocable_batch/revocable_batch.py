"""Detached exact R14 revocable query batching (explicit read transaction).

The caller must hold a trusted, externally synchronized immutable source
revision and model generation for the ENTIRE call. The boolean does not
create a lease, authenticate the caller, or prevent concurrent writes.
Without this explicit contract, use the original per-query checks. No global
cache, native state, owner mutation, or persistent authority.
"""
import numpy as np
import conditional_transition_authority as R
from revocable_qualification import (Binding,SourceVersion,QueryWitness,raw_pin,
    model_pin,_bound,refused,query,MARGIN)

MAX_BATCH=1024
_ERRORS=(ValueError,TypeError,RuntimeError,IndexError,KeyError,OverflowError,FloatingPointError)
def _ordinary(model):
    return (type(model)is R.Model and type(getattr(model,"support",None))is np.ndarray and type(getattr(model,"v",None))is np.ndarray and
            model.support.flags.c_contiguous and model.v.flags.c_contiguous)

def _predict(snapshot,binding,current,raw):
    # Same original query law and ordering, with the already owned exact
    # coefficient snapshot. The donor hypotheses method is not replaced.
    try:
        x,f=R.source_view(raw)
        if x.shape!=(R.N,) or not np.isfinite(x).all():return refused("nonfinite_query")
        scores=snapshot.hypotheses(x)
        if scores.shape!=(2,8) or not np.isfinite(scores).all():return refused("nonfinite_scores")
        gate=None if binding.factor is None else dict(factor=binding.factor,polarity=binding.polarity)
        branch=R.from_factor(f,gate)
        active=tuple(k is not None for k in current.branch_sources)
        if branch is None:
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
        hypotheses={}
        for i,w in enumerate(weights):
            if w:
                k=R.tuple_index(scores[i]);hypotheses[k]=hypotheses.get(k,0.)+w
        if not hypotheses:return refused("empty_positive_mass")
        conf=binding.epsilon/256.+(1-binding.epsilon)*max(hypotheses.values())
        return dict(authority=bool(auth and conf>=.9),distribution=hypotheses,epsilon=binding.epsilon,
            branch=branch,confidence=conf,status="qualified"if auth and conf>=.9 else "uncertain")
    except _ERRORS:
        return refused("invalid_current_model_or_source")

def query_batch(model,binding,current,requests,*,verified_read_transaction=False):
    """Bounded ordered list of (QueryWitness, raw) queries. Each result owns its
    output dictionary. The live model is never changed. Batch-wide final hash
    is defense-in-depth, not concurrent write synchronization.
    """
    if type(requests)not in (tuple,list)or len(requests)>MAX_BATCH or any(
            type(r)not in (tuple,list)or len(r)!=2 for r in requests):
        raise ValueError("bounded ordered request pairs")
    if verified_read_transaction is not True or not _ordinary(model):
        return [query(model,binding,current,w,raw)for w,raw in requests]
    # Per-query admission order remains the same as the original.
    out=[];eligible=[]
    for i,(w,raw) in enumerate(requests):
        if type(binding)is not Binding or type(current)is not SourceVersion or type(w)is not QueryWitness:
            out.append(refused("missing_current_authority"));continue
        if current!=binding.source:
            out.append(refused("stale_source_revision"));continue
        if w.lineage!=current.lineage or w.revision!=current.revision or type(raw)is not str:
            out.append(refused("unbound_query_source"));continue
        try:
            if w.raw_sha!=raw_pin(raw):
                out.append(refused("unbound_query_source"));continue
        except _ERRORS:
            out.append(refused("invalid_current_model_or_source"));continue
        out.append(None);eligible.append((i,raw))
    if not eligible:return out
    def abort(reason):
        for i,_ in eligible:out[i]=refused(reason)
        return out
    try:
        if not _bound(binding):return abort("qualification_receipt_mismatch")
        if model_pin(model)!=binding.bank_sha:return abort("stale_model_bank")
        # A tiny private, ordinary detached R14 Model holding just the validated
        # fields used by model_pin and hypotheses. No constructor, optimizer,
        # owner/runtime, hidden mutable cache or exposed snapshot.
        snapshot=object.__new__(R.Model)
        snapshot.mode=model.mode;snapshot.banks=model.banks;snapshot.width=model.width
        snapshot.support=model.support.copy(order="C");snapshot.v=model.v.copy(order="C")
        if model_pin(snapshot)!=binding.bank_sha:return abort("model_changed_during_batch")
        snapshot.support.flags.writeable=False;snapshot.v.flags.writeable=False
        for i,raw in eligible:out[i]=_predict(snapshot,binding,current,raw)
        # Discard ALL eligible outputs if the source model changed unexpectedly.
        if model_pin(model)!=binding.bank_sha:return abort("model_changed_during_batch")
        return out
    except _ERRORS:
        return abort("invalid_current_model_or_source")
