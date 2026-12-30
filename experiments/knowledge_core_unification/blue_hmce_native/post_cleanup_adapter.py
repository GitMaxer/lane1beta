"""Experimental single-pole source transport **after** real CA3 selection.

Preserves all real stock CA3 cleanup, addresses, selection and telemetry; the
64D source-only cue is sent consistently to physical prep and native writer.
No row selection, teacher labels, or decoder score is consumed in this scope.
"""
from __future__ import annotations
import contextlib,functools,threading
import numpy as np
import native_adapter as pre
from source_panel import Source,parse
from native_adapter import make_atlas,array_receipt,bpe_witness

MODES=("stock","adaptive","sham","post_adaptive","post_sham","post_uniform")
UNIFORM_SEED=343103
require=pre.require

class NativeScope:
    def __init__(self,core,atlas,mode,sources,emit,training=False):
        require(mode in MODES,"prospective transport mode")
        self.base=pre.NativeScope(core,atlas,mode if not mode.startswith("post_")else "stock",sources,emit,training=training)if not mode.startswith("post_")else None
        self.core=core;self.ro=core.dendritic_plateau_readout;self.atlas=atlas;self.mode=mode;self.training=training
        self.sources={s.prompt:s for s in sources}
        require(len(self.sources)==len(sources)and all(type(x)is Source for x in sources),"exact source registry, no teacher rows")
        self.emit=emit;self.active=None;self.calls=0;self.thread=None
        self.model_sha=atlas.summary()["model_sha"]if atlas is not None else None
    @contextlib.contextmanager
    def scope(self):
        if self.base is not None:
            with self.base.scope()as s:yield s
            return
        import torch
        core=self.core;ro=self.ro
        require(self.thread is None and self.active is None and self.atlas is not None,"nested/invalid post-cleanup scope")
        require(getattr(core,"ca3_contrast_memory",None)is None,"competing CA3 contrast route")
        self.thread=threading.get_ident()
        def own():require(self.thread==threading.get_ident(),"foreign source thread")
        old_prepare=core._prepare_language_query;old_cleanup=ro.clean_up_stimulus_in_ca3_attractor;old_poles=core.compute_clause_attractor_poles
        @functools.wraps(old_prepare)
        def prepare(prompt,q_raw,*a,**kw):
            own();require(self.active is None,"nested source preparation")
            require(kw.get("query_preparation_mode","native")=="native"and not kw.get("enable_multi_hop",False)and not kw.get("use_ngrams",False),"stock native query route")
            source=self.sources.get(prompt)
            require(source is not None and prompt.encode()==source.raw and(not self.training or source.split=="train"),"exact admitted source")
            ids,witness=bpe_witness(core,source);frame=parse(source.raw)
            d,g=pre.direction(self.atlas,source,"adaptive")if frame is not None else(None,None)
            if g is not None:g=dict(g,transport_seam="after_stock_pole_before_physical_prepare",mode=self.mode)
            self.active=dict(source=source,direction=d,geometry=g,cleanup=0,post=None,pole_calls=0)
            self.emit(dict(stage="hmce_begin",source=source.source_id,split=source.split,train=self.training,raw_sha=source.digest,prompt_ids=ids,bpe_spans=witness,grammar_parsed=frame is not None,mode=self.mode,geometry=g))
            try:
                result=old_prepare(prompt,q_raw,*a,**kw)
                z=self.active;require(z["pole_calls"]==1,"one actual native stock pole selection")
                if z["post"]is not None:
                    require(len(result[1])==1 and array_receipt(result[0].detach().cpu().numpy())["sha256"]==z["post"]["actual"]["sha256"]and torch.equal(result[0],result[1][0]),"post-cleanup cue did not reach actual returned prepare")
                self.emit(dict(stage="hmce_selected",source=source.source_id,mode=self.mode,cleanup_calls=z["cleanup"],selected_query=array_receipt(result[0].detach().cpu().numpy()),poles=[array_receipt(x.detach().cpu().numpy())for x in result[1]],indices=list(core.last_selected_ca3_pole_indices),resonances=list(core.last_selected_ca3_pole_resonances),post_transport=z["post"]))
                self.calls+=1;return result
            finally:self.active=None
        @functools.wraps(old_cleanup)
        def cleanup(q,*a,**kw):
            own()
            if self.active is None:return old_cleanup(q,*a,**kw)
            require(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=="cpu"and q.shape==(64,),"native cleanup boundary")
            z=self.active;z["cleanup"]+=1
            q0=array_receipt(q.detach().cpu().numpy());p,info=old_cleanup(q,*a,**kw)
            self.emit(dict(stage="hmce_cleanup",mode=self.mode,source=z["source"].source_id,ordinal=z["cleanup"],tick=int(core.chemistry.tick),raw=q0,actual=q0,selected=array_receipt(p.detach().cpu().numpy()),top_index=int(ro.last_top_pole_idx),resonance=float(ro.last_top_pole_resonance),no_match=bool(ro.last_ca3_no_match),control=dict(status="stock_cleanup_passthrough",angle=0.,norm_before=float(q.norm()),norm_after=float(q.norm()))))
            return p,info
        @functools.wraps(old_poles)
        def poles(prompt,*a,**kw):
            own();z=self.active;require(z is not None and prompt==z["source"].prompt,"selected pole source witness")
            chosen=old_poles(prompt,*a,**kw);z["pole_calls"]+=1
            if z["direction"]is None or len(chosen)!=1:return chosen
            p=chosen[0];require(p.dtype==torch.float32 and p.device.type=="cpu"and p.shape==(64,),"selected native pole boundary")
            ids=list(core.last_selected_ca3_pole_indices);res=list(core.last_selected_ca3_pole_resonances)
            # Do not reinterpret a fallback as actual row authority. No row
            # selection/override is allowed, and no new read routing is forced.
            if ids and ids[0]>=0:require(len(ids)==1 and ids[0]<int(ro.w_ca3_attractors.shape[0]) and torch.allclose(p,ro.w_ca3_attractors[ids[0]],rtol=0,atol=2e-6),"stock selected row witness")
            if self.mode=="post_uniform":
                uniform=np.random.default_rng(UNIFORM_SEED).normal(size=64);uniform/=np.linalg.norm(uniform)
                direction=uniform
            else:direction=z["direction"]
            y,ctl=pre.transport(p.detach().cpu().numpy(),direction,"sham"if self.mode=="post_sham"else"adaptive")
            ctl=dict(ctl,direction_source="fixed_global_source_independent"if self.mode=="post_uniform"else"literal_both_participants",transport_direction=pre.array_receipt(direction))
            q=torch.from_numpy(y).to(p)
            z["post"]=dict(status="source_post_transport",base=array_receipt(p.detach().cpu().numpy()),actual=array_receipt(q.detach().cpu().numpy()),native_indices=ids,resonances=res,control=ctl)
            return [q]
        try:
            with contextlib.ExitStack()as stack:
                for obj,name,fn in ((core,"_prepare_language_query",prepare),(ro,"clean_up_stimulus_in_ca3_attractor",cleanup),(core,"compute_clause_attractor_poles",poles)):
                    stack.enter_context(pre._hook(obj,name,fn))
                yield self
        finally:
            self.thread=None
            require(self.active is None and self.atlas.summary()["model_sha"]==self.model_sha,"post source or model mutation")
