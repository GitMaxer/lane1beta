"""V11 read-scope adapter for frozen V10 candidate, no owner construction.
Preserve original native calls; exact source G8 delivery and cap audit, optional one-pole transport.
"""
from __future__ import annotations
import contextlib,functools,threading,inspect
from pathlib import Path
import numpy as np
from typed_geometry import require,sha,canon
from candidate_v10 import CandidateV10,BPEInput

V10_SHA='ee0df522005e8e55ec7c1b8aba5945c4b43b8d9fa8e0330ce0fc690d4371819c'
FLAT_SHA='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
GATE_SHA='c675914fe215b7412ff91122a450fc3754947f72ad980624511d59cdcea497f8'
def _sha_tensor(x):
    return sha(x.detach().cpu().contiguous().numpy().tobytes())
def bpe_from_actual(core,src,scheme='v7'):
    """Actual native tokenizer bytes only; preflight outside frozen evaluation baseline."""
    from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
    ids=tuple(core.encode_text(src.prompt))
    pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in core._id_to_token_raw[t])for t in ids)
    return BPEInput(src.source_id,src.revision,scheme,src.raw,ids,pieces).validate()
def provider_digest(core,nr,runtime_sha):
    """Actual VSA provider tensor identity; no extra get_vec64/compute calls."""
    e=core.vsa_encoder
    return sha(canon({'runtime':runtime_sha,'base_bins':nr.data_sha256(e.base_active_bins),
                      'projection':nr.data_sha256(e.w_proj),'hashed_micro_weights':nr.data_sha256(e.hashed_sdr.micro_weights)}))
@contextlib.contextmanager
def _hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        require(vars(obj).get(name)is fn,'foreign replaced V11 native hook')
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

class NativeReadScope:
    """One exact read source. G5b Gate/G7 live scopes can be installed EXTERNALLY.
    No teacher IDs, no new row selection. Optional weighting deliberately not applied:
    stock Flat does not expose actual delivered weights before transmit.
    """
    def __init__(self,core,candidate,bpe,owner_digest,provider_sha,emit,*,gate=None,g7=None,fixture=False):
        require(type(candidate)is CandidateV10 and type(bpe)is BPEInput and callable(emit),'frozen V10/native source')
        require(sha((Path(__file__).with_name('candidate_v10.py')).read_bytes())==V10_SHA,'exact frozen V10 component')
        if not fixture:
            require(sha(Path(inspect.getsourcefile(type(core))).read_bytes())==FLAT_SHA,'exact reviewed Flat owner source')
        self.core=core;self.candidate=candidate;self.bpe=bpe.validate();self.owner_digest=owner_digest;self.provider_sha=provider_sha
        self.emit=emit;self.gate=gate;self.g7=g7;self.fixture=fixture
        self.tx=None;self.thread=None;self.active=False;self.in_poles=False;self.prepare_calls=0;self.pole_calls=0
        self.plans={};self.delivered={};self.stimuli=[];self.sdrs=[];self.refusals=[];self.q_return=None;self.poles_return=();self.start_tick=None;self.final=False
    def _own(self):require(self.thread==threading.get_ident()and self.tx is not None,'exact active native source thread')
    def _refuse(self,point,reason,ids=None):
        d=dict(stage='v11_refusal',point=point,reason=reason,ids=None if ids is None else list(ids));self.refusals.append(d);self.emit(d)
    def _plan(self,point,stock):
        ids=tuple(int(i)for i in stock)
        if point in self.plans:
            p=self.plans[point]
            if p.stock_ids!=ids:
                self._refuse(point,'repeated_point_different_stock_occurrences',ids);return list(stock)
            return list(p.actual_ids)
        selected=set(ids);sites=tuple(i for i,t in enumerate(self.bpe.token_ids)if t in selected)
        if tuple(self.bpe.token_ids[i]for i in sites)!=ids:
            self._refuse(point,'unverified_actual_stock_occurrence_order',ids);return list(stock)
        p=self.tx.filter_plan(point,ids,sites);self.plans[point]=p
        self.emit(dict(stage='v11_filter_plan',point=point,source_sha=self.bpe.raw_sha,status=p.status,digest=p.digest,
                       stock_ids=list(p.stock_ids),stock_sites=list(p.stock_sites),actual_ids=list(p.actual_ids),actual_sites=list(p.actual_sites),protected_sites=list(p.protected_sites)))
        return list(p.actual_ids)
    def _mark(self,point,kind,ids,h):
        p=self.plans.get(point)
        if p is None or tuple(ids)!=p.actual_ids:return
        x=self.delivered.setdefault(point,{});x.setdefault(kind,[]).append(h)
    @contextlib.contextmanager
    def scope(self):
        require(self.thread is None and not self.final,'single read scope')
        core=self.core;ro=core.dendritic_plateau_readout
        self.start_tick=int(core.chemistry.tick)
        with self.candidate.owner_scope(core,self.owner_digest,self.provider_sha,evidence='fixture'if self.fixture else'native_adapter')as owner:
            self.tx=self.candidate.begin_source(owner,self.bpe)
            if self.gate is not None:
                g=self.gate
                require(type(g).__name__=='Gate'and sha(Path(inspect.getsourcefile(type(g))).read_bytes())==GATE_SHA and g.core is core and g.batch is None,'actual external read-only G5b Gate scope')
                g.check();require(self.bpe.source_id in g.sources and g.sources[self.bpe.source_id].raw==self.bpe.raw,'external gate exact source')
            self.thread=threading.get_ident()
            pr=core._prepare_language_query;cl=core.clause_content_ids;st=core.compute_stimulus_vec64;po=core.compute_clause_attractor_poles
            sd=core.ca3_sdr_address;actual_sdr=ro._compute_cortical_sdr2048
            ids=self.bpe.token_ids;raw=self.bpe.raw
            p_strip=" .,!?;:'()[]{}"+chr(34)
            # Recognition of ACTUAL fallback input only. Same pinned formula as G8,
            # never sends this calculated list to native instead of actual stock args.
            stock4=[t for t in ids if len(core.decode_token(t).strip(p_strip))>=4 and core.decode_token(t).strip(p_strip).lower()not in core.CONTENT_STOP]or list(ids)
            @functools.wraps(pr)
            def prepare(prompt,q,*a,**kw):
                self._own();require(not self.active and prompt.encode()==raw and self.prepare_calls==0,'one exact native source prepare')
                self.prepare_calls+=1;self.active=True
                if self.candidate.flags.weighting:self._refuse('weighting','no_verified_native_weight_delivery_seam; stock weighting preserved')
                self.emit(dict(stage='v11_begin',source=self.bpe.source_id,source_sha=self.bpe.raw_sha,bpe_sha=self.bpe.digest,source_status=self.tx.source_status))
                gate_begun=False
                try:
                    if self.gate is not None:
                        s=self.gate.sources[self.bpe.source_id]
                        self.gate.source_event(dict(stage='hmce_begin',source=s.source_id,raw_sha=s.digest,split=s.split,prompt_ids=list(ids),train=False));gate_begun=True
                    result=pr(prompt,q,*a,**kw)
                    q_out,poles,*_=result;self.q_return=q_out.detach().cpu().clone();self.poles_return=tuple(_sha_tensor(v)for v in poles)
                    if self.tx.transport is None:
                        if self.candidate.flags.transport:self._refuse('transport','non-single-or-no-verified_full_source_pole')
                        else:self.tx.transport_plan(q_out.detach().cpu().numpy())
                    if self.tx.transport is not None:
                        require(self.tx.transport.query_bytes==q_out.detach().cpu().contiguous().numpy().tobytes(),'actual returned q differs from transport seam')
                    # Sidecar diagnostics only; exact original q object returned.
                    if self.candidate.flags.sidecar:
                        s=self.tx.sidecar_plan(q_out.detach().cpu().numpy());self.emit(dict(stage='v11_sidecar',status=s.status,digest=s.digest,payload=s.payload,query_sha=sha(s.query_bytes)))
                    if self.candidate.flags.address_provenance:
                        cert=self.tx.accept_cleanup(self.g7,q_out);self.emit(dict(stage='v11_address',status=cert.status,actual_selected_row=cert.actual_selected_row,digest=cert.digest,output_authority=False))
                    self.emit(dict(stage='v11_selected',q_sha=_sha_tensor(q_out),poles=list(self.poles_return),pole_calls=self.pole_calls,
                                   transport=None if self.tx.transport is None else self.tx.transport.status))
                    return result
                finally:
                    if gate_begun:self.gate.source_event(dict(stage='hmce_selected',source=self.bpe.source_id))
                    self.active=False
            @functools.wraps(po)
            def poles(prompt,*a,**kw):
                self._own();require(self.active and prompt.encode()==raw and not self.in_poles,'actual exact clause context')
                self.in_poles=True;self.pole_calls+=1
                try:chosen=po(prompt,*a,**kw)
                finally:self.in_poles=False
                # Preserve native multi-pole chronology; no external row. Transform only
                # actual single selected cue BEFORE stock preparation, never after return.
                if self.candidate.flags.transport:
                    if len(chosen)!=1 or not self.plans or getattr(core,'ca3_contrast_memory',None)is not None:
                        self._refuse('transport','multi_pole_or_unverified_full_source_or_competing_native_contrast')
                        return chosen
                    p=chosen[0];t=self.tx.transport_plan(p.detach().cpu().numpy())
                    if t.changed:
                        import torch
                        q=torch.from_numpy(t.query.copy()).to(p)
                        self.emit(dict(stage='v11_post_cleanup_transport',base_sha=_sha_tensor(p),actual_sha=_sha_tensor(q),digest=t.digest,angle=t.angle,norm=t.norm))
                        return [q]
                return chosen
            @functools.wraps(cl)
            def clause(t):
                self._own();out=cl(t)
                if self.active and self.in_poles and tuple(t)==ids:
                    if not self.tx.clauses:
                        # Actual native full-source clause, do not manufacture a separate question clause.
                        d=self.tx.diagnose_clauses(((0,len(raw)),))
                        self.emit(dict(stage='v11_actual_clause_diagnostic',digest=d.digest,payload=d.payload))
                    return self._plan('primary_clause',out)
                if self.active and self.in_poles:
                    self._refuse('primary_clause','partial_or_rewritten_clause_preserved',t)
                return out
            @functools.wraps(st)
            def stimulus(t):
                self._own();given=list(t);delivered=t
                if self.active and self.in_poles and given==stock4:
                    delivered=self._plan('fallback_stimulus',t)
                value=st(delivered) # EXACT original native compute/transmit, once
                if self.active and self.in_poles:
                    h=_sha_tensor(value);d=dict(stage='v11_actual_stimulus',given_ids=given,delivered_ids=list(delivered),vector_sha=h,tick=int(core.chemistry.tick))
                    self.stimuli.append(d);self.emit(d)
                    if 'primary_clause'in self.plans:self._mark('primary_clause','stimulus',delivered,h)
                    if given==stock4:self._mark('fallback_stimulus','stimulus',delivered,h)
                return value
            @functools.wraps(sd)
            def address(text,t):
                self._own()
                if self.active and self.in_poles and text.encode()==raw and list(t)==stock4:
                    planned=self._plan('fallback_sdr',t)
                    result=sd(text,planned) # preserve original fragment/address implementation
                    if tuple(result)!=tuple(planned):self._refuse('fallback_sdr','native_address_transformed_planned_ids',result)
                    return result
                return sd(text,t)
            @functools.wraps(actual_sdr)
            def sdr(t,*a,**kw):
                self._own();value=actual_sdr(t,*a,**kw)
                if self.active and self.in_poles:
                    h=_sha_tensor(value);d=dict(stage='v11_actual_sdr',delivered_ids=list(t),sdr_sha=h,tick=int(core.chemistry.tick));self.sdrs.append(d);self.emit(d)
                    self._mark('primary_clause','sdr',t,h);self._mark('fallback_sdr','sdr',t,h)
                return value
            try:
                with contextlib.ExitStack()as stack:
                    for name,fn in [('_prepare_language_query',prepare),('compute_clause_attractor_poles',poles),('clause_content_ids',clause),('compute_stimulus_vec64',stimulus),('ca3_sdr_address',address)]:stack.enter_context(_hook(core,name,fn))
                    stack.enter_context(_hook(ro,'_compute_cortical_sdr2048',sdr))
                    yield self
            finally:
                require(not self.active and not self.in_poles,'leaked source prepare scope')
                self.thread=None;self.tx=None
    def finalize(self,events,*,tick_after,eventful):
        """Actual independent cap observer from existing native read-only run.
        Verify source/filter/delivered tensor hashes/physical clock, not output or target.
        """
        self._own();require(not self.active and not self.in_poles and self.prepare_calls==1 and not self.final,'one completed source receipt')
        self.final=True
        chosen=[x for x in events if x['stage']=='selected_query'];raw=[x for x in events if x['stage']=='raw_query'];prep=[x for x in events if x['stage']=='preparation']
        require(len(raw)==len(chosen)==1 and raw[0]['prompt'].encode()==self.bpe.raw,'actual cap source receipt')
        require(chosen[0]['q']['sha256']==_sha_tensor(self.q_return)and tuple(x['sha256']for x in chosen[0]['poles'])==self.poles_return,'actual cap selected q/poles')
        require(prep and prep[0]['q']['sha256']==chosen[0]['q']['sha256'],'actual stock physical prepare q seam')
        dec=[x for x in events if x['stage']=='decoder_component'and x['pos']==0]
        if len(self.poles_return)==1 and dec:require(dec[0]['q']['sha256']==chosen[0]['q']['sha256'],'single-pole actual first decoder q seam')
        frames=[x for x in events if x['stage']=='physical']
        require(tick_after==int(self.core.chemistry.tick)and [x['tick']for x in frames]==list(range(self.start_tick+1,tick_after+1))
                and all(x['before']==x['tick']-1 for x in frames),'actual cap physical tick/frame sequence')
        # Outer cap sees original argument to our wrapper (stock fallback IDs), but actual vector.
        stim=[x for x in events if x['stage']=='stimulus_vector'and x['caller'][0]=='compute_clause_attractor_poles']
        require(len(stim)==len(self.stimuli),'actual source stimulus capture count')
        for a,b in zip(stim,self.stimuli):
            require(a['ids']==b['given_ids'] and a['vector']['sha256']==b['vector_sha']and a['tick']==b['tick'],'actual source stimulus vector receipt')
        cleanup_sdr={x['sdr']['sha256']for x in events if x['stage']=='ca3_cleanup'and x['sdr']is not None}
        # Only certify actual delivery when appropriate real stimulus and SDR were witnessed.
        for point,p in self.plans.items():
            ds=self.delivered.get(point,{})
            ok=bool(ds.get('stimulus'))if point=='fallback_stimulus'else bool(ds.get('sdr'))if point=='fallback_sdr'else bool(ds.get('stimulus')and ds.get('sdr'))
            if ds.get('sdr'):ok=ok and all(h in cleanup_sdr for h in ds['sdr'])
            if point=='primary_clause':
                cap_ids=[tuple(x['selected'])for x in events if x['stage']=='primary_filter'and tuple(x['input'])==self.bpe.token_ids]
                ok=ok and p.actual_ids in cap_ids
            if ok:self.tx.record_delivery(point,p.actual_ids,p.actual_sites)
            else:self._refuse(point,'actual_stimulus_or_sdr_delivery_not_verified')
        if not self.plans or set(self.tx.deliveries)!=set(self.plans)or self.tx.transport is None:
            result=dict(stage='v11_physical_receipt_refused',reason='no_complete_exact_source_filter_or_transport_receipt',source_sha=self.bpe.raw_sha,
                        cap_verified=True,physical_ticks=tick_after-self.start_tick,eventful=eventful,plans=list(self.plans),deliveries=list(self.tx.deliveries))
            self.emit(result);return result
        point='fallback_sdr'if 'fallback_sdr'in self.plans else'primary_clause'if 'primary_clause'in self.plans else'fallback_stimulus'
        p=self.plans[point]
        # Actual cap receipt digest: physical source/prep/cleanup evidence only, no teacher/output target.
        cap_sha=sha(canon({'raw':raw,'selected':chosen,'prep':prep,'physical':frames,'stimulus':stim,'cleanup':[x for x in events if x['stage']=='ca3_cleanup']}))
        receipt,result=self.tx.physical_receipt(point=point,actual_ids=p.actual_ids,actual_sites=p.actual_sites,actual_query=self.q_return.numpy(),
            tick_before=self.start_tick,tick_after=tick_after,eventful=bool(eventful),adapter_receipt_sha=cap_sha)
        out=dict(stage='v11_physical_receipt',physical_sha=receipt.digest,payload=receipt.payload,observation_result=result,cap_verified=True)
        self.emit(out);return out
