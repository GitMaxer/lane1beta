"""Opt-in disposable Flat transaction-local CA3 row routing.

Original teacher wave, native writer arithmetic, native register_episode_trace,
native cortical path. Experimental scoped hooks only; never modify default
Flat/runtime files, never inject output IDs or fabricate physical events.
"""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from unittest.mock import patch
import torch
import torch.nn.functional as F

from address import AddressAuthority
from bank import Entry,FIELDS
from pilot_scope import capture_bank,_NATIVE_IMPRINT
from writer import ReadoutBanks,ReadoutMath
from pole_witness import sim,THRESHOLD,BOUNDARY,vector
from ziwago.organism.trainer_handoff import data_sha256


class InjectedFailure(RuntimeError):pass

def t_sha(t):
    return data_sha256(t.detach().cpu().contiguous())

def pin(core):
    state=core.export_runtime_state()
    return data_sha256(state)

def trace_pin(ro):
    return data_sha256(dict(trace=ro.w_episode_trace,lengths=ro.w_episode_trace_len,
                            links=dict(ro.w_ca3_episode_links)))

def require(ok,msg):
    if not ok:raise RuntimeError(msg)


@dataclass
class Panel:
    req:object
    qualification:object
    selected:int|None=None
    prepared:bool=False
    returned:list=None
    writes:list=None
    reads:list=None
    mesh:list=None
    cleanup:list=None
    def __post_init__(self):
        self.returned=[];self.writes=[];self.reads=[];self.mesh=[];self.cleanup=[]


class NativeScope:
    def __init__(self,core,authority:AddressAuthority,capacity=32):
        if type(authority)is not AddressAuthority or not 1<=capacity<=4096:raise ValueError("invalid scope")
        if len(core.dendritic_plateau_readout.w_ca3_attractors):raise ValueError("fresh disposable Flat required")
        self.core=core;self.authority=authority;self.entries=();self.capacity=capacity;self._active=None

    def _qual(self,req):
        return self.authority.qualify(req)

    def _eligible(self,req):
        qual=self._qual(req)
        if qual.status!="observed":return qual,()
        rows=[]
        for i,e in enumerate(self.entries):
            if e.address!=qual.address:continue
            now=self._qual(e.request)
            if (now.status=="observed" and now.address==e.address and
                set(e.proof)<=set(now.proof) and set(e.input_proof)<=set(now.input_proof)):
                rows.append(i)
        return qual,tuple(rows)

    def _publish(self,ro,bank):
        for f in FIELDS:setattr(ro,f,getattr(bank,f).clone())

    @contextmanager
    def scope(self,req,*,writing=False,inject_failure=False):
        if self._active is not None:raise ValueError("nested scope")
        core=self.core;ro=core.dendritic_plateau_readout
        p=Panel(req,self._qual(req));self._active=p
        old_prepare=core._prepare_language_query
        old_register=ro.register_episode_trace
        old_cue=core._language_apical_cue
        old_components=core._language_token_components
        qualification_pin=(self.authority.core.epochs.get(req.scope,0),self.authority.input_epoch)
        def epoch():return (self.authority.core.epochs.get(req.scope,0),self.authority.input_epoch)
        def check_source():
            q,rows=self._eligible(req)
            if q!=p.qualification or epoch()!=qualification_pin:raise RuntimeError("scope source changed during call")
            if len(ro.w_ca3_attractors)!=len(self.entries):raise RuntimeError("bank/sidecar shape mismatch")
            return q,rows

        def cleanup(q_raw,q_sdr2048=None,beta=18.,recent_poles=None):
            qual,eligible=check_source()
            sub=capture_bank(ro).clone(list(eligible))
            # Exclude q-only recent-pole habituation / second-hop alternatives
            # in this minimal scoped arm. No threshold or score change.
            chosen,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,q_raw,q_sdr2048,beta,None)
            i=sub.last_top_pole_idx;glob=eligible[i] if i>=0 else None
            for f in ("last_ca3_no_match","last_consolidated_boost_applied","last_top_pole_resonance","last_top_pole_salience"):
                setattr(ro,f,getattr(sub,f))
            ro.last_top_pole_idx=-1 if glob is None else glob
            p.returned.append((chosen,glob));p.cleanup.append(dict(eligible=eligible,global_row=glob,
                    source_status=qual.status,score=float(info[0][0]) if info else None,
                    query_sha=t_sha(q_raw),selected_sha=t_sha(chosen)))
            return chosen,info

        def telemetry(poles,resonances):
            indices=[];sal=[]
            for x in poles:
                matches=[row for obj,row in p.returned if obj is x]
                if not matches or len(set(matches))!=1 or matches[0] is None:indices.append(-1);sal.append(1.)
                else:
                    i=matches[0];indices.append(i);sal.append(round(float(ro.w_ca3_salience[i]),4))
            core.last_selected_ca3_pole_indices=indices
            core.last_selected_ca3_pole_saliences=sal
            core.last_selected_ca3_pole_resonances=list(resonances)
            current={i for i in indices if i>=0}
            p.selected=next(iter(current)) if len(current)==1 and -1 not in indices else None
            p.prepared=True

        def prepare(prompt,q_raw,**kwargs):
            require(prompt.strip().encode()==req.raw,"training/read prompt does not match scoped source")
            require(not kwargs.get("use_ngrams",False) and not kwargs.get("enable_multi_hop",False),"unqualified scoped multi-hop/legacy route")
            p.returned.clear();p.selected=None;p.prepared=False
            result=old_prepare(prompt,q_raw,**kwargs)
            return result

        @torch.no_grad()
        def imprint(receiver,query,stimulus_ids,response_content_ids,f_mod):
            require(writing and receiver is ro and not p.writes,"unexpected scoped teacher write")
            qual,eligible=check_source()
            require(qual.status=="observed" and p.prepared,"unqualified teacher source")
            original=capture_bank(ro);before=original.digest();x=vector(query.detach().cpu().numpy())
            scores=[(sim(original.w_ca3_attractors[i].numpy(),x),i)for i in eligible]
            score,row=max(scores,key=lambda z:(z[0],-z[1])) if scores else (-1.,None)
            if abs(score-THRESHOLD)<=BOUNDARY:raise ValueError("native numeric boundary")
            mode="MERGE" if score>THRESHOLD+BOUNDARY else "APPEND"
            if mode=="APPEND":
                require(len(self.entries)<self.capacity,"scoped capacity")
                row=len(self.entries)
            sub=original.clone([] if mode=="APPEND"else [row])
            # Use full exact BPE source sequence rather than lossy native
            # short-content filter. Actual original teacher-response content
            # enters native SDR arithmetic only *after* source admission.
            source=list(self.authority.native_ids(req))
            j=_NATIVE_IMPRINT(sub,query,source,response_content_ids,f_mod)
            require(j==0 and len(sub.w_ca3_attractors)==1,"native subset refused")
            new=original.clone()
            for f in FIELDS[:-1]:
                if mode=="APPEND":setattr(new,f,torch.cat([getattr(new,f),getattr(sub,f)],0))
                else:getattr(new,f)[row].copy_(getattr(sub,f)[0])
            new.sdr_column_usage=sub.sdr_column_usage.clone()
            require(capture_bank(ro).digest()==before and epoch()==qualification_pin,"write receiver changed")
            self._publish(ro,new)
            if mode=="APPEND":self.entries=self.entries+(Entry(qual.address,req,qual.proof,qual.input_proof),)
            p.writes.append(dict(row=row,mode=mode,query=query.detach().cpu().tolist(),query_sha=t_sha(query),
                       native_filtered_source=list(stimulus_ids),actual_bpe_source=source,native_response_content=list(response_content_ids),
                       modulation=float(f_mod),bank_before=before,bank_after=new.digest(),trace_before=trace_pin(ro),trace_status="pending"))
            return row

        def register(row,ids):
            require(writing and len(p.writes)==1 and p.writes[0]["row"]==row,"trace not linked to actual scoped write")
            if inject_failure is True or inject_failure=="before_trace":raise InjectedFailure("after actual CA3 write before trace registration")
            status=old_register(row,ids)
            p.writes[0].update(trace_status=status,trace=tuple(ro.episode_trace(row)),
                              native_teacher_trace=list(ids),trace_after=trace_pin(ro))
            require(status=="unique" and list(ro.episode_trace(row))==list(ids[:ro.max_pos]),"native trace not unique")
            if inject_failure=="after_trace":raise InjectedFailure("after actual native trace registration")
            return status

        def apical(q):
            qual,eligible=check_source()
            row=p.selected
            status="scoped_no_cue"
            ctx=dict(pole_idx=None,resonance=0.,trace=[],trace_status=status)
            if qual.status=="observed" and row is not None and row in eligible:
                sub=capture_bank(ro).clone([row]);sub.apical_min_resonance=ro.apical_min_resonance
                j,res=ReadoutMath.resolve_episode_pole(sub,q)
                if j==0:
                    actual=ro.episode_trace_status(row);trace=ro.episode_trace(row)
                    if actual=="unique" and trace:
                        ctx=dict(pole_idx=row,resonance=res,trace=trace,trace_status=actual)
                    else:ctx["trace_status"]="scoped_"+actual
                else:ctx["trace_status"]="scoped_below_native_threshold"
            p.reads.append(dict(query=q.detach().cpu().tolist(),query_sha=t_sha(q),
                                selected=row,eligible=eligible,ctx=dict(ctx),source_status=qual.status))
            return ctx

        def cue(ctx,pos):
            result=old_cue(ctx,pos)
            require(p.reads and p.reads[-1]["ctx"]==ctx,"apical receipt missing")
            p.reads[-1].update(pos=pos,cue_sha=None if result is None else t_sha(result),
                               cue=None if result is None else result.detach().cpu().tolist())
            return result

        def components(*args,**kwargs):
            before=core.chemistry.tick
            result=old_components(*args,**kwargs)
            heads,out,_,tokens=result
            logits=heads.get("mesh_decoder",heads.get("spiking"))
            m=core._last_mesh_context
            p.mesh.append(dict(position=int(args[2] if len(args)>2 else kwargs["pos"]),
                   before=before,after=core.chemistry.tick,frame_ticks=[f.tick_id for f in out.zone_event_frames],
                   ca3_row=m["ca3_pole_idx"],ca3_trace_status=m["ca3_trace_status"],ca3_cue_available=m["ca3_cue_available"],
                   ca3_norm=float(m["ca3_norm"]),input_sha=t_sha(out.presented_input),
                   eventful=bool(core.spiking_language_loop.last_spike_nonzero),vocab_count=len(tokens),
                   score_sha=t_sha(logits) if isinstance(logits,torch.Tensor)else None,
                   cue_sha=p.reads[-1].get("cue_sha") if p.reads else None))
            return result

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(ro,"clean_up_stimulus_in_ca3_attractor",cleanup))
                stack.enter_context(patch.object(ro,"discover_second_hop_ca3_pole",lambda *a,**k:None))
                stack.enter_context(patch.object(ro,"get_linked_next_episode_pole",lambda *a,**k:None))
                stack.enter_context(patch.object(core,"_record_pole_telemetry_from_vectors",telemetry))
                stack.enter_context(patch.object(core,"_prepare_language_query",prepare))
                stack.enter_context(patch.object(core,"_language_apical_context",apical))
                stack.enter_context(patch.object(core,"_language_apical_cue",cue))
                stack.enter_context(patch.object(core,"_language_token_components",components))
                if writing:
                    stack.enter_context(patch.object(ReadoutBanks,"_imprint_ca3_pole",staticmethod(imprint)))
                    stack.enter_context(patch.object(ro,"register_episode_trace",register))
                yield p
        finally:self._active=None

    def select_explicit(self,p,q):
        """Controlled real native cleanup on fixed q, not a natural prompt run."""
        require(self._active is p,"inactive controlled scope")
        ro=self.core.dendritic_plateau_readout
        sdr=ro._compute_cortical_sdr2048(list(self.authority.native_ids(p.req)),normalize=False) if p.qualification.status=="observed" else None
        v,info=ro.clean_up_stimulus_in_ca3_attractor(q,q_sdr2048=sdr)
        self.core._record_pole_telemetry_from_vectors([v],[float(info[0][0])if info else 0.])
        return p.selected
