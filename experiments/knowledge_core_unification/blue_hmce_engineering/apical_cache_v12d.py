"""Exact native apical cache birth/admission/restore witness.
No source/runtime modification; explicit disposable derived-cache invalidation.
Historical pointer metadata is retained and never normalized into owner equality.
"""
from __future__ import annotations
import base64,contextlib,functools,inspect,math,os,threading
from pathlib import Path
import numpy as np
import torch
from typed_geometry import require,sha,canon
from ziwago.organism import flat as fl
from ziwago.organism.trainer_handoff import data_sha256
from native_read_v11 import FLAT_SHA
DEPS=tuple(fl._APICAL_CACHE_DEPENDENCIES)
EXPECTED=('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','w_episode_trace','w_episode_trace_len','sdr_column_usage')
require(DEPS==EXPECTED,'exact pinned apical dependency schema')
def q_receipt(q):
    a=q.detach().cpu().contiguous().numpy();b=a.tobytes()
    require(a.shape==(64,)and a.dtype==np.dtype('float32')and np.isfinite(a).all(),'actual finite native q64')
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha=sha(b),b64=base64.b64encode(b).decode(),device=str(q.device))
def key_receipt(k):
    if k is None:return None
    require(type(k)is tuple and len(k)==3 and type(k[2])is bytes,'actual historical native cache key')
    return dict(dtype=k[0],shape=list(k[1]),sha=sha(k[2]),b64=base64.b64encode(k[2]).decode())
def cache_semantic(c):
    if c is None:return None
    if not isinstance(c,dict):return dict(malformed_type=type(c).__name__)
    return dict(query=key_receipt(c.get('key')),pole_idx=c.get('pole_idx'),resonance=c.get('resonance'),trace=list(c.get('trace')or[]),trace_status=c.get('trace_status'))
def dependencies(core):
    ro=core.dendritic_plateau_readout;live=core._language_apical_memory_stamp(ro);data={}
    require(tuple(x[0]for x in live)==EXPECTED,'exact native memory stamp names/order')
    for n in EXPECTED:
        x=getattr(ro,n,None)
        data[n]=dict(shape=list(x.shape),dtype=str(x.dtype),content_sha=data_sha256(x))if isinstance(x,torch.Tensor)else None
    threshold=fl._finite_real('apical_min_resonance',ro.apical_min_resonance)
    return dict(raw_memory_stamp=live,dependencies=data,content_sha=data_sha256(data),threshold=threshold)
def proof(core,q,dep=None):
    """Expose exact current-hit predicates, never authenticate a snapshot itself."""
    c=getattr(core,'_apical_episode_cache',None);ro=core.dendritic_plateau_readout;dep=dependencies(core)if dep is None else dep
    try:a=fl._APICAL_CACHE_ADMISSIONS.get(core)
    except TypeError:a=None
    valid_cache=isinstance(c,dict);valid_admission=isinstance(a,dict);k=core._language_apical_cache_key(q)
    flags=dict(cache_present=valid_cache,admission_present=valid_admission,
               cache_identity=bool(valid_admission and a['cache']is c),
               readout_identity=bool(valid_admission and a['readout']()is ro),
               same_pid=bool(valid_admission and a['pid']==os.getpid()),
               same_threshold=bool(valid_admission and a['threshold']==dep['threshold']),
               same_device=bool(valid_admission and a['device']==q.device),
               same_query=bool(valid_cache and c.get('key')==k),
               same_current_memory_stamp=bool(valid_cache and c.get('memory_stamp')==dep['raw_memory_stamp']),
               same_receipt=bool(valid_admission and valid_cache and fl._apical_receipt_signature(c)==a['receipt']),
               same_source_objects=bool(valid_admission and all((ref()is getattr(ro,n,None)and ref()is not None)if ref is not None else not isinstance(getattr(ro,n,None),torch.Tensor)
                    for n,ref in zip(EXPECTED,a['sources']))))
    return dict(flags=flags,hit_expected=all(flags.values()),cache_payload=cache_semantic(c),
        cache_raw_sha=data_sha256(c),historical_memory_stamp=c.get('memory_stamp')if valid_cache else None,
        dependency_content_sha=dep['content_sha'],live_memory_stamp=dep['raw_memory_stamp'],threshold=dep['threshold'],
        owner_pid=os.getpid(),native_feedback_enabled=bool(getattr(core,'apical_feedback_enabled',False)))
@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        require(vars(obj).get(name)is fn,'foreign actual cache hook')
        if had:setattr(obj,name,old)
        else:delattr(obj,name)
class ObserveCache:
    """Instance-only current native apical context and actual resolver wrapper.
    The nested resolver hook is installed only for one context invocation.
    """
    def __init__(self,core,emit,*,fixture=False):
        self.core=core;self.emit=emit;self.fixture=fixture;self.active=False;self.thread=None;self.calls=0
        actual=getattr(core._language_apical_context,'__func__',None)
        require(actual is fl.ZiwagoPureSynapticDialogueOrganismV14._language_apical_context and
                sha(Path(inspect.getsourcefile(actual)).read_bytes())==FLAT_SHA,'exact stock native cache context')
        if not fixture:require(type(core)is fl.ZiwagoPureSynapticDialogueOrganismV14,'actual Flat owner')
    @contextlib.contextmanager
    def scope(self):
        require(not self.active and self.thread is None,'single live cache observer')
        self.active=True;self.thread=(os.getpid(),threading.get_ident());core=self.core;old=core._language_apical_context
        @functools.wraps(old)
        def context(q):
            require(self.active and self.thread==(os.getpid(),threading.get_ident()),'live exact cache owner/thread')
            ro=core.dendritic_plateau_readout;actual_resolve=ro.resolve_episode_pole;dep=dependencies(core);before=proof(core,q,dep)
            hits=[]
            @functools.wraps(actual_resolve)
            def resolve(q0):
                require(q0 is q,'actual resolver same query object')
                res=actual_resolve(q0);hits.append((res[0],float(res[1])));return res
            with hook(ro,'resolve_episode_pole',resolve):out=old(q)
            dep2=dependencies(core);after=proof(core,q,dep2);self.calls+=1
            require(dep2==dep,'native cache context does not modify retrieval dependency content/stamp or threshold')
            if before['native_feedback_enabled']:
                expected=0 if before['hit_expected']else 1
                require(len(hits)==expected and isinstance(out,dict)and after['hit_expected'],'actual native cache hit/recompute predicate verified')
                sem=cache_semantic(out);require(sem==after['cache_payload']and out is not core._apical_episode_cache and out['trace']is not core._apical_episode_cache['trace'],'native copied receipt exact cache payload')
                if hits:
                    row,score=hits[0];require(out['pole_idx']==row and out['resonance']==score,'actual resolver result receipt')
                    expected_trace=ro.episode_trace(row)if row is not None else[]
                    expected_status=ro.episode_trace_status(row)if row is not None else 'no_poles'if int(ro.w_ca3_attractors.shape[0])==0 else'below_resonance_threshold'
                    require(out['trace']==expected_trace and out['trace_status']==expected_status,'actual native trace/status payload')
                else:require(before['cache_raw_sha']==after['cache_raw_sha']and before['cache_payload']==after['cache_payload'],'native actual hit exact cache payload unchanged')
            else:
                require(out is None and not hits and before==after,'disabled native apical path stock')
                sem=None
            self.emit(dict(stage='apical_cache_call',fixture=self.fixture,call=self.calls,query=q_receipt(q),dependencies=dep,before=before,after=after,
                           actual_resolve_calls=len(hits),actual_resolve_results=hits,returned_payload=sem,returned_semantic_sha=sha(canon(sem)),output_authority=False))
            return out
        try:
            with hook(core,'_language_apical_context',context):yield self
        finally:self.active=False;self.thread=None
def invalidate_derived_cache(core,*,fixture=False):
    """Explicit owner-local derived receipt revocation for disposable diagnostic.
    Caller MUST restore its exact raw historical runtime snapshot.
    No native weights, rows, traces, threshold, clock or RNG change is intended.
    This is deliberately not a replacement for raw state hashing.
    """
    if not fixture:
        require(type(core)is fl.ZiwagoPureSynapticDialogueOrganismV14 and int(getattr(core,'_evaluation_depth',0))==0 and not bool(core._require_life().training_active),'exact disposable quiescent native owner outside train/eval')
        from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
        require_quiescent_prediction_credit(core.spiking_language_loop,'explicit V12d derived cache invalidation')
    before=dependencies(core);cache=getattr(core,'_apical_episode_cache',None);oldraw=data_sha256(cache)
    had=False
    try:had=fl._APICAL_CACHE_ADMISSIONS.pop(core,None)is not None
    except TypeError:pass
    core._apical_episode_cache=None
    after=dependencies(core);require(before==after,'explicit derived cache invalidation preserves native dependencies exactly')
    return dict(raw_cache_before=oldraw,raw_cache_after=data_sha256(None),historical_payload=cache_semantic(cache),removed_live_owner_proof=had,
                exact_dependency_content_unchanged=True,raw_state_equality_claim=False)
def semantic_call_signature(rows):
    """Only for scoped portability diagnostics after exact raw differences retained.
    Excludes pointer stamp values and irrelevant presence flags; includes every
    actual hit/recompute decision, query, dependency content, threshold, payload.
    """
    return sha(canon([dict(query=r['query'],dependency_content=r['dependencies']['content_sha'],threshold=r['dependencies']['threshold'],
                  expected_hit=r['before']['hit_expected'],actual_resolve_calls=r['actual_resolve_calls'],actual_resolve_results=r['actual_resolve_results'],
                  returned_semantic_sha=r['returned_semantic_sha'],feedback_enabled=r['before']['native_feedback_enabled'])for r in rows]))
