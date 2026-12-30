"""G12 source-qualified admission of actual native pre-cleanup 64D cue.

Research-only exact source-scoped hook. No target, no synthetic geometry, no
fake retrieved pole/resonance. Existing native cleanup physically executes;
only after positive cleanup on a new distinct literal source/facet can its
actual input be retained as a new query for the original preparation/decoder.
Writer remains real native (or separately source-keyed native subset gate).
"""
from __future__ import annotations
import contextlib,functools,hashlib,inspect,textwrap,types
import numpy as np
import torch
from source_panel import Source
from g12_source_panel import parse,key,deranged_routes
from relation_gate import Gate,hook,digest,req,sha
from native_adapter import array_receipt

ARMS=('stock','keyed_only','precleanup_only','hybrid','hybrid_route_sham')
METHOD_SHA='45b6c241bd262a7b109fcf88d45840efdf9e6d5e37d79f54356fd95ddf6d1542'
MERGE=.985
# Exact single insertion after native primary CA3 cleanup, before its ranking.
MARK='''        if getattr(self.dendritic_plateau_readout, "last_consolidated_boost_applied", False):
            self.last_consolidated_schema_boost_used = True
        if poles_info:
'''
INSERT='''        _g12_new = _g12_admit(self, cl_vec, pole_vec, poles_info,
                              tuple(raw_clauses), tau_phase, cl, tuple(content_ids),
                              cleaned_utt, bool(enable_multi_hop), slot_bindings)
        if _g12_new is not None:
            # This is an admitted *new input*, never a retrieved row. Keep
            # actual ReadoutMath cleanup telemetry as observed, but Flat's
            # selected-cue telemetry reports no admitted memory resonance.
            self.last_ca3_top1_resonance = 0.0
            self.last_consolidated_schema_boost_used = False
            self._record_pole_telemetry_from_vectors([_g12_new], [0.0])
            if any(_g12_index >= 0 for _g12_index in self.last_selected_ca3_pole_indices):
                raise RuntimeError("G12 falsely reported a new cue as retrieved row")
            return [_g12_new]
'''

def bytes_sha(x):return sha(x.detach().contiguous().cpu().numpy().tobytes())
def tensor(x):return array_receipt(x.detach().cpu().numpy())

def compile_clause(Flat,admit):
    orig=Flat.compute_clause_attractor_poles;raw=inspect.getsource(orig)
    req(sha(raw.encode())==METHOD_SHA,'exact stock native clause method source')
    source=textwrap.dedent(raw);req(source.count(MARK)==1,'unique primary native cleanup seam')
    altered=source.replace(MARK,INSERT+MARK,1)
    env=dict(orig.__globals__);env['_g12_admit']=admit
    # Original function's first source line retained to help observer receipts;
    # subsequent offsets intentionally disclose the inserted code.
    start=inspect.getsourcelines(orig)[1];file=inspect.getsourcefile(orig)
    exec(compile('\n'*(start-1)+altered,file,'exec'),env)
    return env[orig.__name__],sha(altered.encode())

class Admission:
    def __init__(self,gate,emit,enabled):
        self.gate=gate;self.emit=emit;self.enabled=bool(enabled);self.accepted=None;self.calls=0
    def begin(self):
        req(self.accepted is None,'unconsumed G12 admission');self.calls=0
    def _no(self,s,reason,**extra):
        self.emit(dict(stage='g12_admission_refusal',source=s.source_id,raw_sha=s.digest,reason=reason,**extra));return None
    def decide(self,core,q,pole,info,clauses,phase,cl,content_ids,cleaned,multihop,bindings):
        g=self.gate;g.check();req(core is g.core,'exact owner admission scope')
        if g.active is None or not self.enabled:return None
        self.calls+=1;s,k,inputs=g.active
        req(type(s)is Source and s.source_id in g.sources and g.sources[s.source_id] is s,'exact registered source authority')
        # Evaluation/novel route gets native read only; this procedure does
        # not allocate state or impose a correct label during free generation.
        if g.batch is None or s.split!='train':return self._no(s,'read_only_or_unknown_route')
        if parse(s.raw)is None or k is None:return self._no(s,'unknown_literal_source')
        if clauses!=(s.prompt,)or phase!=0 or cl!=s.prompt or cleaned!=s.prompt or multihop or bindings:return self._no(s,'not_single_exact_source_clause')
        req(bool(content_ids)and all(t in inputs for t in content_ids),'actual native retained BPE source join')
        # Only intervene when real native primary retrieval would collapse a
        # distinct source cue. Empty/no-match follows stock fallback unchanged.
        ro=g.ro;n=len(ro.w_ca3_attractors)
        if not n or not info or float(info[0][0])<.25:return self._no(s,'no_positive_native_cleanup')
        row=int(ro.last_top_pole_idx)
        req(0<=row<n and torch.equal(pole,ro.w_ca3_attractors[row])and torch.equal(info[0][1],pole),'actual positive live cleanup row')
        req(type(q)is torch.Tensor and q.dtype==torch.float32 and q.device.type=='cpu'and q.shape==(64,)and bool(torch.isfinite(q).all())and float(q.norm())>1e-8,'finite actual native precleanup input')
        newq=torch.nn.functional.normalize(q,p=2,dim=0)
        sims=ro.w_ca3_attractors@newq;mx=float(sims.max());i=int(sims.argmax())
        matches=[j for j,ks in enumerate(g.rows)if k in ks]
        matched_max=max((float(sims[j])for j in matches),default=None)
        kw=dict(route_key=repr(k),eligible_rows=matches,eligible_max=matched_max,all_bank_max=mx,all_bank_nearest=i,actual_cleanup_row=row,actual_cleanup_resonance=float(info[0][0]))
        if matched_max is not None and matched_max>=MERGE:return self._no(s,'qualified_matching_route',**kw)
        if mx>=MERGE:return self._no(s,'not_distinct_from_actual_native_bank',**kw)
        if n>=g.capacity:return self._no(s,'bounded_capacity',**kw)
        req(self.accepted is None and self.calls==1,'one actual qualified admission per source')
        record=dict(stage='g12_admission',source=s.source_id,raw_sha=s.digest,prompt_ids=list(inputs),retained_ids=list(content_ids),normalized_candidate=tensor(newq),actual_precleanup=tensor(q),actual_cleanup_pole=tensor(pole),actual_bank_digest=digest(ro),bank_rows=n,source_key=repr(key(s)),**kw)
        self.accepted=(newq.detach().clone(),record);self.emit(record);return newq
    def finish(self,s,result,core):
        if self.accepted is None:return
        v,r=self.accepted;self.accepted=None
        req(r['source']==s.source_id and torch.equal(result[0],v)and len(result[1])==1 and torch.equal(result[1][0],v),'actual new cue delivered to original native preparation')
        req(not any(i>=0 for i in core.last_selected_ca3_pole_indices)and list(core.last_selected_ca3_pole_resonances)==[0.0],'no fake existing row or resonance')
        self.emit(dict(stage='g12_admission_selected',source=s.source_id,raw_sha=s.digest,vector=tensor(result[0]),flat_indices=list(core.last_selected_ca3_pole_indices),flat_resonances=list(core.last_selected_ca3_pole_resonances),raw_cleanup_row=r['actual_cleanup_row'],physical_preparation_unchanged=True))

class ScopedGate(Gate):
    def __init__(self,core,sources,arm,emit,capacity=128,seed=3571):
        req(arm in ARMS,'declared G12 arm');mode='stock'if arm in ('stock','precleanup_only')else'route_sham'if arm=='hybrid_route_sham'else'keyed'
        super().__init__(core,sources,mode,emit,capacity=capacity,key_fn=key,parse_fn=parse)
        if mode=='route_sham':self.sham=deranged_routes(sources,seed)
        self.arm=arm;self.admission=Admission(self,emit,arm in ('precleanup_only','hybrid','hybrid_route_sham'))

@contextlib.contextmanager
def source_scope(core,Flat,sources,gate,emit,training):
    registry={s.prompt:s for s in sources};old=core._prepare_language_query;ad=gate.admission
    req(len(registry)==len(sources),'exact source registry')
    @functools.wraps(old)
    def prepare(prompt,q_raw,*args,**kw):
        s=registry.get(prompt);req(s is not None and prompt.encode()==s.raw and (not training or s.split=='train'),'exact G12 source')
        req(kw.get('query_preparation_mode','native')=='native'and not kw.get('enable_multi_hop',False)and not kw.get('use_ngrams',False),'same native one-source workflow')
        from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
        ids=list(core.encode_text(prompt));bits=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids];req(b''.join(bits)==b' '+s.raw,'exact source GPT2 BPE byte witness')
        req(parse(s.raw)is not None,'source grammar')
        e=dict(stage='hmce_begin',source=s.source_id,split=s.split,train=training,raw_sha=s.digest,prompt_ids=ids,grammar_parsed=True,relation_key=repr(key(s)));gate.source_event(e);emit(e);ad.begin()
        try:
            r=old(prompt,q_raw,*args,**kw);ad.finish(s,r,core)
            z=dict(stage='hmce_selected',source=s.source_id,selected_query=tensor(r[0]),poles=[tensor(x)for x in r[1]],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances));gate.source_event(z);emit(z);return r
        finally:
            if gate.active is not None:gate.active=None
            req(ad.accepted is None,'admission leaked past preparation')
    with contextlib.ExitStack()as stack:
        stack.enter_context(hook(core,'_prepare_language_query',prepare))
        if ad.enabled:
            method,clone_sha=compile_clause(Flat,ad.decide);emit(dict(stage='g12_clone',method_sha=METHOD_SHA,clone_sha=clone_sha,training=training))
            stack.enter_context(hook(core,'compute_clause_attractor_poles',types.MethodType(method,core)))
        yield
