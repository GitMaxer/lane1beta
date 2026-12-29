"""Small actual native bridge to pinned shared identity-row/fact-trace APIs.

No partner appears in input. Use shared FactSlotRegistry/SourceScope,
PilotScope/ReadLease, EdgeIndex and FactTraceBank directly. The controlled
one-pole query preparation uses an actual full BPE source vector and the
shared input-only stable-anchor proposal; it is not the stock clause path.
No external fitted decoder, next-token injection, or default hook.
"""
from __future__ import annotations
from contextlib import contextmanager,ExitStack
from unittest.mock import patch
from dataclasses import dataclass,field
import torch

import panel as rp
from proposal import FactSlotRegistry,FactObservation,SourceScope,mix_native
from pilot_scope import LiteralOccurrence,Registry,PilotScope,capture_bank
from reader import ReadLease,FIELDS
from edge_index import EdgeIndex,Schema,Cue
from trace_bank import FactTraceBank
from writer import ReadoutBanks
from native_flat_scope import require,t_sha,pin,trace_pin
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER

@dataclass
class Call:
    source_id:str
    proposal:object=None
    selected:object=None
    decision:object=None
    lease:object=None
    prefix:tuple=()
    pos:int=0
    writes:list=field(default_factory=list)
    reads:list=field(default_factory=list)
    mesh:list=field(default_factory=list)
    transport:list=field(default_factory=list)
    preparation:list=field(default_factory=list)

class StableBridge:
    """Trusted one-owner temporary adapter over shared source/trace contracts."""
    def __init__(self,core,mode):
        require(mode in ("context","sham","off"),"mode")
        self.core=core;self.ro=core.dendritic_plateau_readout;self.mode=mode;self.rows=()
        self.query_registry=Registry();self.fact_sources=Registry();self.declared={q.source_id:q for q in rp.source_panel()}
        self.query={};self.active=None;self.events=0
        def literal(sid,revision,raw,span,cls):
            return LiteralOccurrence(rp.SCOPE,sid,revision,f"{sid}:{span.role}:{span.start}",raw,span.start,span.end,span.role,cls,span.literal)
        for q in self.declared.values():
            cue=literal(q.source_id,q.revision,q.raw,q.cue,"person");context=literal(q.source_id,q.revision,q.raw,q.context,"place")
            self.query_registry.add(cue);self.query_registry.add(context);self.query[q.source_id]=(cue,context)
        self.fact_registry=FactSlotRegistry(self.fact_sources)
        for f in rp.observed_facts():
            g=literal(f.source_id,0,f.raw,f.giver,"person");r=literal(f.source_id,0,f.raw,f.receiver,"person");c=literal(f.source_id,0,f.raw,f.context,"place")
            for x in (g,r,c):self.fact_sources.add(x)
            self.fact_registry.observe(FactObservation(f.source_id,f.group,g,r,c))
        self.pilot=PilotScope(self.ro,self.query_registry,capacity=32)
        schema={role:Schema("request_receiver"if role=="giver"else"request_giver",(role,"context"),0,("operation","context"),(0,1),"unknown")for role in rp.ROLES}
        self.index=EdgeIndex(self.ro,self.pilot,tuple(schema.values()),cap=128)
        self.declarations={}
        for q in self.declared.values():
            if q.operation=="partner" and q.source_status=="witnessed":
                self.declarations[q.source_id]=self.index.declare(self.ro,Cue(schema[q.cue.role],self.query[q.source_id],(q.operation,q.context.literal),()))
        self.tracebank=FactTraceBank(self.ro,self.index,cap=128)
    def close(self):
        require(self.active is None,"active source scope")
        self.tracebank.close();self.index.close();self.pilot.close();self.fact_registry.close()

    @contextmanager
    def scope(self,sid,*,writing=False,route="controlled",writer_source="full",source_policy="fact"):
        require(source_policy in ("fact","source_only") and (route!="controlled" or source_policy=="fact"),"source policy")
        require(writer_source in ("full","native"),"writer source convention")
        require(route in ("controlled","stock_clause","source_fallback"),"query route")
        require(self.active is None and self.core.dendritic_plateau_readout is self.ro,"foreign/nested receiver")
        call=Call(sid);core=self.core;ro=self.ro;q=self.declared[sid];cue,ctx=self.query[sid]
        ids=tuple(core.encode_text(q.prompt));source=SourceScope(core,q,cue,ctx,self.query_registry,self.fact_registry,ids,_GPT2_BYTE_DECODER,self.declared)
        self.active=call
        original_components=core._language_token_components;original_cue=core._language_apical_cue;original_transmit=core._transmit_temporal_vector
        def current():
            return call.proposal is not None and source.validate_current(core,call.proposal)
        def current_fact():
            if source_policy=="fact":return "QUALIFIED",current()
            status,permit=self.fact_registry.qualify(self.query_registry,cue,ctx,q.operation)
            if permit is None:return status,False
            try:return status,self.fact_registry.current(permit,self.query_registry,cue,ctx,q.operation)
            finally:self.fact_registry.release(permit)
        def new_lease(raw,writer_ids=None):
            if call.lease is not None:call.lease.close()
            lease=ReadLease(ro,self.pilot,self.rows);call.lease=lease
            sdr=ro._compute_cortical_sdr2048(list(ids)if writer_ids is None else list(writer_ids),normalize=False)
            decision=lease.cleanup(ro,q.prompt,cue,raw,sdr);return decision
        def prepare(prompt,q_raw,**kwargs):
            require(prompt.strip().encode()==q.raw and call.proposal is None,"native input source mismatch/nested prepare")
            require(not kwargs.get("use_ngrams",False)and not kwargs.get("enable_multi_hop",False),"unsupported native legacy/hop")
            detail_pending=getattr(core.spiking_language_loop,"detail_pending",None)
            if detail_pending is not None:detail_pending.zero_()
            raw=core.compute_stimulus_vec64(list(ids))
            clause=source.capture_clause(core,ids,raw)
            prop=source.propose(core,clause,raw,qualification="fact")if clause is not None else None
            call.proposal=prop
            if prop is None:
                selected=raw.detach().clone();decision=None
            else:
                decision=new_lease(prop.anchor64)
                selected=decision.vector if decision.authority else prop.anchor64
                source.bind_selected(core,prop,selected)
            call.selected=selected;call.decision=decision
            row=None if decision is None or not decision.authority else decision.receipt.row
            score=0. if decision is None or not decision.authority else decision.receipt.score
            core.last_selected_ca3_pole_indices=[-1 if row is None else row];core.last_selected_ca3_pole_resonances=[score]
            core.last_selected_ca3_pole_saliences=[1. if row is None else float(ro.w_ca3_salience[row])]
            core.last_ca3_top1_resonance=score;core.last_multi_hop_used=False;core.last_identity_profile_used=False
            core.last_consolidated_schema_boost_used=False
            ro.last_top_pole_idx=-1 if row is None else row
            ro.last_top_pole_resonance=score
            ro.last_top_pole_salience=1. if row is None else float(ro.w_ca3_salience[row])
            ro.last_ca3_no_match=row is None;ro.last_consolidated_boost_applied=False
            call.preparation.append(dict(actual_source_ids=ids,raw_sha=t_sha(raw),anchor_sha=None if prop is None else t_sha(prop.anchor64),
                  residual_sha=None if prop is None else t_sha(prop.context_residual64),initial_row=row,source_status=source.last_reason,
                  stable_key=cue.key,selected_sha=t_sha(selected),slot=None if prop is None else prop.slot_permit.slot,
                  slot_evidence=None if prop is None else prop.slot_permit.evidence_digest))
            # Deliberate controlled source-projected one-pole path; actual
            # original physiological preparation and all teacher steps.
            first=core._prepare_language_sequence(selected,[selected],fast=kwargs.get("fast",False),
                   concepts=core._language_concept_labels(list(ids)),
                   hippocampal_learning_override=kwargs.get("hippocampal_learning_override"))
            return selected,[selected],first
        @torch.no_grad()
        def imprint(receiver,query,stimulus_ids,response_content_ids,f_mod):
            require(writing and receiver is ro and not call.writes and current()and current_fact()[1],"unbound actual shared write/fact")
            require(torch.allclose(query,call.proposal.anchor64,atol=2e-6,rtol=2e-6),"actual native memory query changed")
            # Explicit historical full source reference versus exact original
            # native filtered writer input. Both admit source before targets.
            used=list(ids)if writer_source=="full"else list(stimulus_ids)
            if writer_source=="native":
                k=0
                for token in used:
                    while k<len(ids)and ids[k]!=token:k+=1
                    require(k<len(ids),"native writer source not ordered subset of observed prompt");k+=1
                cue_ids=tuple(source._spans[cue.role]);require(any(tuple(used[i:i+len(cue_ids)])==cue_ids for i in range(len(used)-len(cue_ids)+1)),"native writer lost complete witnessed cue span")
            bank=capture_bank(ro);stage=self.pilot.stage(ro,bank,self.rows,cue,query.detach().cpu().numpy(),used,response_content_ids,f_mod)
            require(stage is not None and self.pilot.validate_stage(ro,bank,self.rows,stage),"shared native writer stage refused")
            if call.lease is not None:call.lease.close();call.lease=None
            for k in FIELDS:setattr(ro,k,getattr(stage.bank,k).clone())
            self.rows=stage.rows
            call.writes.append(dict(row=stage.row,status=stage.status,actual_memory_query=t_sha(query),source_bpe=list(ids),
                  native_filtered_source=list(stimulus_ids),imprint_source_bpe=used,writer_source=writer_source,native_response_content=list(response_content_ids),bank_before=stage.prior_digest,bank_after=stage.result_digest))
            return stage.row
        def register(row,payload):
            require(writing and current()and current_fact()[1]and len(call.writes)==1 and row==call.writes[0]["row"],"actual writer registration mismatch")
            decision=new_lease(call.proposal.anchor64,call.writes[0]["imprint_source_bpe"]if writer_source=="native"else None)
            require(decision.authority and decision.receipt.row==row,"actual scoped row not available after native writer")
            factcue=self.declarations[sid];annotation=f"{sid}:actual:{self.events}"
            require(self.index.observe(ro,factcue,call.lease,decision,annotation,"positive"),"shared fact annotation refused")
            with self.tracebank.capture(ro,factcue,call.lease,decision,annotation,f"actual-trace:{self.events}")as native:
                require(current_fact()[1],"fact permit revoked before actual capture")
                status=native(row,payload)
                require(current_fact()[1],"fact permit revoked during actual capture")
            self.events+=1
            call.writes[0].update(native_global_status=status,actual_teacher_trace=list(payload),
                global_trace=ro.episode_trace(row),fact_counts=self.tracebank.counts(),trace_event=f"actual-trace:{self.events-1}")
            return status
        def apical(syntax_q):
            if not(current()and call.decision is not None and call.decision.authority):
                result=dict(pole_idx=None,resonance=0.,trace=[],trace_status="no_authority",reason="no_current_source_row")
            else:
                require(source.resolve_selected(core,call.selected)is call.proposal,"selected source provenance")
                if source_policy=="fact":
                    with self.tracebank.read_scope(ro,call.lease)as rr:
                        result=rr.apical_context(self.declarations[sid],call.decision,syntax_q,prefix=call.prefix,pos=call.pos)
                else:
                    fact_status,permit=self.fact_registry.qualify(self.query_registry,cue,ctx,q.operation)
                    if permit is None:
                        result=dict(pole_idx=None,resonance=0.,trace=[],trace_status="no_authority",reason="fact_slot_"+fact_status)
                    else:
                        try:
                            require(self.fact_registry.current(permit,self.query_registry,cue,ctx,q.operation),"fact permit stale before trace query")
                            with self.tracebank.read_scope(ro,call.lease)as rr:
                                result=rr.apical_context(self.declarations[sid],call.decision,syntax_q,prefix=call.prefix,pos=call.pos)
                            require(self.fact_registry.current(permit,self.query_registry,cue,ctx,q.operation),"fact permit stale after trace query")
                        finally:self.fact_registry.release(permit)
            call.reads.append(dict(pos=call.pos,prefix=call.prefix,syntax_sha=t_sha(syntax_q),context=dict(result)))
            return result
        def cue_fn(ctx_value,pos):
            v=original_cue(ctx_value,pos)
            require(call.reads and call.reads[-1]["context"]==ctx_value,"unbound native cue")
            call.reads[-1]["cue_sha"]=None if v is None else t_sha(v)
            return v
        def transport(x):
            if not current():return original_transmit(x)
            y,changed=mix_native(x,call.proposal.context_residual64,self.mode)
            call.transport.append(dict(mode=self.mode,changed=changed,raw=t_sha(x),transmitted=t_sha(y),
                     norm_before=float(x.norm()),norm_after=float(y.norm()),
                     cosine=float(torch.dot(torch.nn.functional.normalize(x,dim=0),torch.nn.functional.normalize(y,dim=0)))))
            return original_transmit(y)
        def components(*args,**kwargs):
            call.prefix=tuple(args[1]if len(args)>1 else kwargs["prefix"]);call.pos=int(args[2]if len(args)>2 else kwargs["pos"])
            before=core.chemistry.tick
            with patch.object(core,"_transmit_temporal_vector",transport):result=original_components(*args,**kwargs)
            heads,out,_,tokens=result;m=core._last_mesh_context
            logits=heads.get("mesh_decoder",heads.get("spiking"))
            call.mesh.append(dict(position=call.pos,physical_ticks=core.chemistry.tick-before,frame_ticks=[f.tick_id for f in out.zone_event_frames],
                row=m["ca3_pole_idx"],trace_status=m["ca3_trace_status"],cue_available=m["ca3_cue_available"],input_sha=t_sha(out.presented_input),
                feature_sha=t_sha(core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features)),
                scores_sha=t_sha(logits)if isinstance(logits,torch.Tensor)else None,vocab_count=len(tokens),eventful=bool(core.spiking_language_loop.last_spike_nonzero)))
            return result
        if route in ("stock_clause","source_fallback"):
            from stock_clause_route import StockClauseRoute
            stock=StockClauseRoute(core,ro,source,self.pilot,self.rows,call,q,cue,retain=route=="source_fallback",qualification=source_policy)
            prepare=stock.prepare
        try:
            with ExitStack()as stack:
                stack.enter_context(patch.object(core,"_prepare_language_query",prepare))
                stack.enter_context(patch.object(core,"_language_apical_context",apical))
                stack.enter_context(patch.object(core,"_language_apical_cue",cue_fn))
                stack.enter_context(patch.object(core,"_language_token_components",components))
                stack.enter_context(patch.object(ro,"get_linked_next_episode_pole",lambda *a,**k:None))
                if writing:
                    stack.enter_context(patch.object(ReadoutBanks,"_imprint_ca3_pole",staticmethod(imprint)))
                    stack.enter_context(patch.object(ro,"register_episode_trace",register))
                yield call
        finally:
            if call.lease is not None:call.lease.close()
            source.close();self.active=None

def render(c):
    return dict(preparation=c.preparation,writes=c.writes,reads=c.reads,mesh=c.mesh,transport=c.transport)
