"""Owner-scoped HMCE sensory transport before *stock* native CA3 cleanup.

Both participant records are obtained from exact observed raw source grammar.
No teacher inventory, response id, selected role, native logits, or decoder
weight enters this module. Stock memory routing/admission and SLL are unchanged.
The source grammar and fixed role marker binder are engineering inputs, not an
autonomous parser or acquired role knowledge.
"""
from __future__ import annotations
import base64
import contextlib
import functools
import hashlib
import math
import threading
import numpy as np
from source_panel import Source, parse, fit_partition

MODES=("stock","fixed","adaptive","dense","dense_matched","a_only","b_only","sham","static")
ANGLE=.35
BINDER_SEED=337109
SHAM_SEED=337111

def require(v,m):
    if not v: raise RuntimeError(m)

def sha(b): return hashlib.sha256(b).hexdigest()

def array_receipt(x):
    a=np.asarray(x,dtype="<f4")
    require(a.shape==(64,) and np.isfinite(a).all(),"actual finite 64D boundary")
    b=a.tobytes()
    return dict(shape=[64],dtype="<f4",sha256=sha(b),b64=base64.b64encode(b).decode())

def observations(source):
    """Emit exact source spans only; source grammar supplies both roles."""
    from typed_geometry import Observation,Span,AField,BField
    f=parse(source.raw)
    require(f is not None, "unsupported source grammar")
    sp=lambda x:Span(x.start,x.end)
    out=[]
    for p in f.participants:
        o=Observation(
            source.source_id,source.revision,source.raw,
            sp(p.identity),
            a=(AField("mass",sp(p.measurement),0.,20.),),
            b=(BField("kind",p.kind.resolve(source.raw).decode(),True,sp(p.kind)),
               BField("texture",p.texture.resolve(source.raw).decode(),True,sp(p.texture))),
            role=sp(p.role_marker),
            context=(sp(f.situation),sp(f.query_marker),sp(f.question)),
            path=tuple(sp(x) for x in f.path))
        o.validate()
        out.append(o)
    require(len(out)==2 and out[0].identity!=out[1].identity,"both distinct source identities")
    return f,tuple(out)

def make_atlas(first_phase,seed=3371):
    """First-phase source-only fit/cal; no second phase or heldout exposure."""
    from typed_geometry import TypedAtlas64
    atlas=TypedAtlas64(seed=seed,angle=ANGLE)
    receipts=[]
    for s,split in fit_partition(first_phase):
        _, os=observations(s)
        for o in os:
            atlas.observe(o,split=split)
            receipts.append(dict(source=s.source_id,split=split,raw_sha=s.digest,observation=o.receipt_sha()))
    report=atlas.fit()
    require(report["fit_sources"]==12 and report["cal_sources"]==4 and report["fit_rows"]==24 and report["cal_rows"]==8 and report["fit_cal_source_disjoint"],"actual fit/cal source inventory")
    return atlas,dict(summary=report,source_receipts=receipts,snapshot=atlas.bridge_snapshot())

def _binder():
    g=np.random.default_rng(BINDER_SEED)
    perm=g.permutation(64); signs=g.choice(np.array([-1.,1.]),64)
    return perm,signs

def direction(atlas,source,mode):
    """Detached source-only direction from BOTH role-bound typed vectors.

    Canonical grammatical sender/recipient mapping is supplied by exact literal
    grammar. No selected requested role or output target is computed. A fixed
    signed permutation binds the second participant, same for every arm.
    """
    require(mode in MODES and mode!="stock","geometry mode")
    f,os=observations(source)
    model_variant="adaptive" if mode in ("sham","static") else mode
    receipts=[atlas.encode(o,base_query=None,variant=model_variant) for o in os]
    require(len({x.model_sha for x in receipts})==1,"mixed model revision")
    x,y=[np.asarray(z.typed,dtype=np.float64) for z in receipts]
    if mode=="static":
        # Explicit static anchor ablation: unordered identities only. No path,
        # context, role, or property mixing. Same 64D outgoing angle/norm.
        x=x.copy(); y=y.copy()
        identity_width=atlas.layout.identity
        x[identity_width:]=0.;y[identity_width:]=0.
        d=x+y
    else:
        p,s=_binder()
        # Canonical participants were parsed from source syntax, not answer.
        d=x+y[p]*s
    n=float(np.linalg.norm(d))
    require(d.shape==(64,) and np.isfinite(d).all() and n>1e-10,"degenerate joint source direction")
    d=d/n
    return d,dict(
       source=source.source_id,raw_sha=source.digest,template=f.template,
       role_parser="literal_grammar_both_participants_no_selected_answer",
       identities=[dict(span=[o.identity.start,o.identity.end],literal=o.identity.text(o.raw),
                        role_span=[o.role.start,o.role.end],role_literal=o.role.text(o.raw),
                        observation=o.receipt_sha()) for o in os],
       receipts=[dict(digest=r.digest,typed_sha=sha(r.typed_bytes),model_sha=r.model_sha,
                       known=bool(r.identity_known),variant=r.variant) for r in receipts],
       joint_direction=array_receipt(d),mode=mode,model_sha=receipts[0].model_sha)

def transport(raw_q,d,mode):
    """Same norm and fixed angle for every geometric variant; sham rotates tangent."""
    a=np.asarray(raw_q,dtype=np.float64)
    require(a.shape==(64,) and np.isfinite(a).all(),"actual native query")
    nrm=float(np.linalg.norm(a));require(nrm>1e-9,"degenerate native query")
    n=a/nrm;t=d-float(n@d)*n;tn=float(np.linalg.norm(t))
    require(tn>1e-8,"candidate tangent degenerate, no mismatched sham")
    t=t/tn
    if mode=="sham":
        # Fixed seeded signed permutation unrelated to source/response labels.
        g=np.random.default_rng(SHAM_SEED);z=t[g.permutation(64)]*g.choice(np.array([-1.,1.]),64)
        z=z-float(z@n)*n-float(z@t)*t
        zn=float(np.linalg.norm(z));require(zn>1e-8,"sham tangent degenerate")
        t=z/zn
    out=(nrm*(math.cos(ANGLE)*n+math.sin(ANGLE)*t)).astype(np.float32)
    norm=float(np.linalg.norm(out.astype(np.float64)))
    cos=float((out.astype(np.float64)/norm)@n)
    require(abs(norm/nrm-1)<2e-6 and abs(cos-math.cos(ANGLE))<2e-6,"unmatched native angle/norm")
    return out,dict(angle=ANGLE,actual_angle=float(math.acos(np.clip(cos,-1,1))),norm_before=nrm,norm_after=norm,cosine=cos)

def bpe_witness(core,source):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(source.prompt))
    require(ids and all(type(t) is int and t>=0 for t in ids),"actual public BPE source")
    pieces=[bytes(_GPT2_BYTE_DECODER[c] for c in core._id_to_token_raw[t]) for t in ids]
    require(b"".join(pieces)==b" "+source.raw,"input BPE/source bytes mismatch")
    f=parse(source.raw)
    if f is None: return list(ids),[]
    spans=[p.identity for p in f.participants]+[p.measurement for p in f.participants]+[p.kind for p in f.participants]+[p.texture for p in f.participants]+[p.role_marker for p in f.participants]+[f.query_marker,f.situation]
    interval=[];n=0
    for i,b in enumerate(pieces): interval.append((n,n+len(b),i,ids[i]));n+=len(b)
    receipts=[]
    for sp in spans:
        hit=[(a,b,i,t) for a,b,i,t in interval if a<sp.end+1 and b>sp.start+1]
        require(hit,"literal source span not BPE-covered")
        # A token may include grammar punctuation/whitespace; retain full
        # exact BPE overlapping intervals as witness, no teacher token encode.
        receipts.append(dict(span=[sp.start,sp.end],literal=sp.resolve(source.raw).decode(),actual_bpe_sites=[i for a,b,i,t in hit],actual_ids=[t for a,b,i,t in hit]))
    return list(ids),receipts

@contextlib.contextmanager
def _hook(obj,name,func):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,func)
    try:yield
    finally:
       require(vars(obj).get(name) is func,"foreign hook replaced HMCE scope")
       if had:setattr(obj,name,old)
       else:delattr(obj,name)

class NativeScope:
    def __init__(self,core,atlas,mode,sources,emit,training=False):
        require(mode in MODES and (mode=="stock" or atlas is not None),"native geometry mode")
        self.core=core;self.ro=core.dendritic_plateau_readout;self.atlas=atlas;self.mode=mode
        self.sources={s.prompt:s for s in sources}
        require(len(self.sources)==len(sources) and all(type(x) is Source for x in sources),"exact source registry, no teacher rows")
        self.emit=emit;self.training=training;self.active=None;self.calls=0;self.thread=None
        self.model_sha=atlas.summary()["model_sha"] if atlas is not None else None
    def _thread(self):require(self.thread==threading.get_ident(),"foreign scope thread")
    @contextlib.contextmanager
    def scope(self):
        require(self.thread is None and self.active is None,"nested HMCE scope")
        core=self.core;ro=self.ro;self.thread=threading.get_ident()
        old_prepare=core._prepare_language_query;old_cleanup=ro.clean_up_stimulus_in_ca3_attractor
        @functools.wraps(old_prepare)
        def prepare(prompt,q_raw,*a,**kw):
            self._thread();require(self.active is None,"nested native preparation")
            require(kw.get("query_preparation_mode","native")=="native" and not kw.get("enable_multi_hop",False) and not kw.get("use_ngrams",False),"stock native query route required")
            source=self.sources.get(prompt)
            # Every admitted call belongs to this disposable native source registry.
            require(source is not None and prompt.encode()==source.raw,"unknown actual source")
            require(not self.training or source.split=="train","held/negative source during training")
            ids,witness=bpe_witness(core,source)
            f=parse(source.raw)
            d,g=(None,None) if self.mode=="stock" or f is None else direction(self.atlas,source,self.mode)
            self.active=dict(source=source,direction=d,geometry=g,cleanup=0)
            self.emit(dict(stage="hmce_begin",source=source.source_id,split=source.split,train=self.training,raw_sha=source.digest,prompt_ids=ids,bpe_spans=witness,grammar_parsed=f is not None,mode=self.mode,geometry=g))
            try:
                result=old_prepare(prompt,q_raw,*a,**kw)
                require(len(result)==3,"actual native preparation contract")
                self.emit(dict(stage="hmce_selected",source=source.source_id,mode=self.mode,cleanup_calls=self.active["cleanup"],selected_query=array_receipt(result[0].detach().cpu().numpy()),poles=[array_receipt(x.detach().cpu().numpy()) for x in result[1]],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances)))
                self.calls+=1
                return result
            finally:self.active=None
        @functools.wraps(old_cleanup)
        def cleanup(q,*a,**kw):
            self._thread()
            # Out-of-scope stock operations stay unchanged; no source reuse.
            if self.active is None:return old_cleanup(q,*a,**kw)
            import torch
            require(isinstance(q,torch.Tensor) and q.dtype==torch.float32 and q.device.type=="cpu" and q.shape==(64,),"actual CPU64 cleanup query")
            z=self.active;source=z["source"];z["cleanup"]+=1
            q0=q.detach().cpu().numpy().copy()
            if z["direction"] is None:
                q1=q;record=dict(status="stock_or_unparsed_passthrough",angle=0.,norm_before=float(q.norm()),norm_after=float(q.norm()))
            else:
                y,r=transport(q0,z["direction"],self.mode);q1=torch.from_numpy(y).to(q)
                record=dict(status="exact_geodesic",**r)
            p,info=old_cleanup(q1,*a,**kw)
            self.emit(dict(stage="hmce_cleanup",mode=self.mode,source=source.source_id,ordinal=z["cleanup"],tick=int(core.chemistry.tick),raw=array_receipt(q0),actual=array_receipt(q1.detach().cpu().numpy()),selected=array_receipt(p.detach().cpu().numpy()),top_index=int(ro.last_top_pole_idx),resonance=float(ro.last_top_pole_resonance),no_match=bool(ro.last_ca3_no_match),control=record))
            return p,info
        try:
            with contextlib.ExitStack() as st:
                st.enter_context(_hook(core,"_prepare_language_query",prepare))
                st.enter_context(_hook(ro,"clean_up_stimulus_in_ca3_attractor",cleanup))
                yield self
        finally:
            self.thread=None;require(self.active is None,"leaked native source")
            if self.atlas is not None:require(self.atlas.summary()["model_sha"]==self.model_sha,"geometry mutated during native use")
