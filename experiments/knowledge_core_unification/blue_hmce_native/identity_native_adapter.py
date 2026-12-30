"""Explicit-source identity ablation at real CA3 64D boundary.

The root I1 IdentityBinding authorizes the tag present in each current source.
Registration is ephemeral for this observed raw source (no held-source prefit,
no persistent held ledger). Only typed identity block changes; residual blocks,
atlas fit, source grammar, role binder and geodesic remain the same.
"""
from __future__ import annotations
import contextlib,functools,threading,hashlib
import numpy as np
from source_panel import Source
from identity_source_panel import parse,fit_partition
from native_adapter import require,sha,array_receipt,transport as base_transport,_binder,_hook,ANGLE

MODES=("stock","literal","opaque","opaque_sham")

def observations(source):
    from typed_geometry import Observation,Span,AField,BField
    f=parse(source.raw);require(f is not None,"unsupported explicit-tag grammar")
    sp=lambda x:Span(x.start,x.end)
    out=[]
    for p in f.participants:
        o=Observation(source.source_id,source.revision,source.raw,sp(p.identity),
                      a=(AField("mass",sp(p.measurement),0.,20.),),
                      b=(BField("kind",p.kind.resolve(source.raw).decode(),True,sp(p.kind)),
                         BField("texture",p.texture.resolve(source.raw).decode(),True,sp(p.texture))),
                      role=sp(p.role_marker),context=(sp(f.situation),sp(f.query_marker),sp(f.question)),
                      path=tuple(sp(z)for z in f.path))
        o.validate();out.append(o)
    require(len(out)==2 and out[0].identity!=out[1].identity,"two actual identity spans")
    return f,tuple(out)

def make_atlas(first_phase,seed=3407):
    from typed_geometry import TypedAtlas64
    atlas=TypedAtlas64(seed=seed,angle=ANGLE);receipts=[]
    for s,split in fit_partition(first_phase):
        _,os=observations(s)
        for o in os:
            atlas.observe(o,split=split);receipts.append(dict(source=s.source_id,split=split,raw_sha=s.digest,observation=o.receipt_sha()))
    report=atlas.fit()
    require(report["fit_sources"]==12 and report["cal_sources"]==4 and report["fit_rows"]==24 and report["cal_rows"]==8 and report["fit_cal_source_disjoint"],"actual fit/cal")
    return atlas,dict(summary=report,source_receipts=receipts,snapshot=atlas.bridge_snapshot(),identity_ablation="same literal atlas; ephemeral current explicit source claim changes identity block only")

def direction(atlas,source,mode):
    from identity_binding import IdentityBinding
    require(mode in MODES and mode!="stock","identity geometry mode")
    f,os=observations(source)
    recs=[atlas.encode(o,base_query=None,variant="adaptive")for o in os]
    literal=[np.asarray(z.typed,dtype=np.float64)for z in recs]
    auth=[];vectors=literal
    if mode!="literal":
        ledger=IdentityBinding(namespace="HMCE-UKC-native-identity",min_groups=2)
        pin=ledger.register(source.source_id,source.revision,source.source_id,source.raw)
        try:
            got=[ledger.detached_anchor(atlas,o,pin,variant="adaptive")for o in os]
            vectors=[np.asarray(x["typed"],dtype=np.float64)for x in got]
            w=atlas.layout.identity
            require(all(np.array_equal(x[w:],y[w:])for x,y in zip(literal,vectors)),"identity block replacement changed residual")
            for p,x in zip(f.participants,got):
                r=x["resolution"]
                require(r["status"]=="source_claim" and r["candidates"]==(p.tag.resolve(source.raw).decode(),),"current explicit source tag authority")
                auth.append(dict(status=r["status"],literal=r["literal"],tag=r["candidates"][0],anchor_digest=r["authorized_digest"],pin_sha=r["pin_sha"],residual_equal=x["residual_equal"],typed_sha=x["typed_sha"],literal_typed_sha=x["literal_geometry_sha"]))
        finally:ledger.atlas.close(ledger.owner)
    p,s=_binder();d=vectors[0]+vectors[1][p]*s;norm=float(np.linalg.norm(d))
    require(d.shape==(64,)and np.isfinite(d).all()and norm>1e-10,"joint identity direction")
    d/=norm
    return d,dict(source=source.source_id,raw_sha=source.digest,template=f.template,mode=mode,model_sha=recs[0].model_sha,
         role_parser="literal_tag_both_participants_no_selected_answer",
         identities=[dict(span=[o.identity.start,o.identity.end],literal=o.identity.text(o.raw),tag_span=[p.tag.start,p.tag.end],tag_literal=p.tag.resolve(source.raw).decode(),role_literal=o.role.text(o.raw),observation=o.receipt_sha())for o,p in zip(os,f.participants)],
         receipts=[dict(digest=x.digest,typed_sha=sha(x.typed_bytes),model_sha=x.model_sha,known=bool(x.identity_known),variant=x.variant)for x in recs],
         explicit_source_authority=auth,ephemeral_authority_closed=True if auth else None,identity_width=atlas.layout.identity,literal_typed_receipts=[array_receipt(v)for v in literal],delivered_typed_receipts=[array_receipt(v)for v in vectors],joint_direction=array_receipt(d))

def bpe_witness(core,source):
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(source.prompt));require(ids and all(type(t)is int and t>=0 for t in ids),"actual public BPE")
    pieces=[bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids]
    require(b"".join(pieces)==b" "+source.raw,"actual input BPE/source bytes")
    f=parse(source.raw)
    if f is None:return list(ids),[]
    spans=[getattr(p,name)for p in f.participants for name in("tag","identity","measurement","kind","texture","role_marker")]+[f.query_marker,f.situation]
    interval=[];n=0
    for i,b in enumerate(pieces):interval.append((n,n+len(b),i,ids[i]));n+=len(b)
    receipts=[]
    for sp in spans:
        hit=[(a,b,i,t)for a,b,i,t in interval if a<sp.end+1 and b>sp.start+1]
        require(hit,"literal source span not BPE covered")
        receipts.append(dict(span=[sp.start,sp.end],literal=sp.resolve(source.raw).decode(),actual_bpe_sites=[i for a,b,i,t in hit],actual_ids=[t for a,b,i,t in hit]))
    return list(ids),receipts

class NativeScope:
    def __init__(self,core,atlas,mode,sources,emit,training=False):
        require(mode in MODES and(mode=="stock"or atlas is not None),"native identity mode")
        self.core=core;self.ro=core.dendritic_plateau_readout;self.atlas=atlas;self.mode=mode;self.sources={s.prompt:s for s in sources}
        require(len(self.sources)==len(sources)and all(type(x)is Source for x in sources),"exact sources no teacher")
        self.emit=emit;self.training=training;self.active=None;self.calls=0;self.thread=None
        self.model_sha=atlas.summary()["model_sha"]if atlas is not None else None
    def _thread(self):require(self.thread==threading.get_ident(),"foreign identity scope")
    @contextlib.contextmanager
    def scope(self):
        require(self.thread is None and self.active is None,"nested identity scope")
        core=self.core;ro=self.ro;self.thread=threading.get_ident()
        old_prepare=core._prepare_language_query;old_cleanup=ro.clean_up_stimulus_in_ca3_attractor
        @functools.wraps(old_prepare)
        def prepare(prompt,q_raw,*a,**kw):
            self._thread();require(self.active is None,"nested preparation")
            require(kw.get("query_preparation_mode","native")=="native"and not kw.get("enable_multi_hop",False)and not kw.get("use_ngrams",False),"stock native query")
            source=self.sources.get(prompt)
            require(source is not None and prompt.encode()==source.raw,"unknown actual source")
            require(not self.training or source.split=="train","held/negative during training")
            ids,w=bpe_witness(core,source);f=parse(source.raw)
            d,g=(None,None)if self.mode=="stock"or f is None else direction(self.atlas,source,self.mode)
            self.active=dict(source=source,direction=d,geometry=g,cleanup=0)
            self.emit(dict(stage="hmce_begin",source=source.source_id,split=source.split,train=self.training,raw_sha=source.digest,prompt_ids=ids,bpe_spans=w,grammar_parsed=f is not None,mode=self.mode,geometry=g))
            try:
                result=old_prepare(prompt,q_raw,*a,**kw);require(len(result)==3,"actual native preparation")
                self.emit(dict(stage="hmce_selected",source=source.source_id,mode=self.mode,cleanup_calls=self.active["cleanup"],selected_query=array_receipt(result[0].detach().cpu().numpy()),poles=[array_receipt(x.detach().cpu().numpy())for x in result[1]],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances)))
                self.calls+=1;return result
            finally:self.active=None
        @functools.wraps(old_cleanup)
        def cleanup(q,*a,**kw):
            self._thread()
            if self.active is None:return old_cleanup(q,*a,**kw)
            import torch
            require(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=="cpu"and q.shape==(64,),"actual CPU64")
            z=self.active;source=z["source"];z["cleanup"]+=1;q0=q.detach().cpu().numpy().copy()
            if z["direction"]is None:q1=q;record=dict(status="stock_or_unparsed_passthrough",angle=0.,norm_before=float(q.norm()),norm_after=float(q.norm()))
            else:
                y,r=base_transport(q0,z["direction"],"sham"if self.mode=="opaque_sham"else self.mode)
                q1=torch.from_numpy(y).to(q);record=dict(status="exact_geodesic",**r)
            p,info=old_cleanup(q1,*a,**kw)
            self.emit(dict(stage="hmce_cleanup",mode=self.mode,source=source.source_id,ordinal=z["cleanup"],tick=int(core.chemistry.tick),raw=array_receipt(q0),actual=array_receipt(q1.detach().cpu().numpy()),selected=array_receipt(p.detach().cpu().numpy()),top_index=int(ro.last_top_pole_idx),resonance=float(ro.last_top_pole_resonance),no_match=bool(ro.last_ca3_no_match),control=record))
            return p,info
        try:
            with contextlib.ExitStack()as st:
                st.enter_context(_hook(core,"_prepare_language_query",prepare));st.enter_context(_hook(ro,"clean_up_stimulus_in_ca3_attractor",cleanup));yield self
        finally:
            self.thread=None;require(self.active is None,"leaked identity source scope")
            if self.atlas is not None:require(self.atlas.summary()["model_sha"]==self.model_sha,"model mutated during native use")
