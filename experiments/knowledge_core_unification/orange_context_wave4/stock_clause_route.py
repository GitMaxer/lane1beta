"""Opt-in stock clause seam: actual consumed IDs and selected objects only.

Does not replace the Flat clause computation, scoring threshold, ordering,
or fallback chronology. Unqualified scopes see an empty CA3 bank, never a
cross-source global read. A cold proposal is not an admitted CA3 row.
"""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from reader import ReadLease,FIELDS,_View,ReadoutMath
from native_flat_scope import require,t_sha

class StockClauseRoute:
    def __init__(self,core,ro,source,pilot,rows,call,q,cue,retain=False,qualification="fact"):
        self.core=core;self.ro=ro;self.source=source;self.pilot=pilot;self.rows=rows
        self.call=call;self.q=q;self.cue=cue;self.capture=[];self.results=[];self.leases=[]
        self.running=False;self.telemetry_calls=0;self.original_prepare=core._prepare_language_query;self.retain=retain;self.retention=[];self.qualification=qualification
    def prepare(self,prompt,q_raw,**kwargs):
        c=self.core;r=self.ro;s=self.source;call=self.call;q=self.q
        require(prompt.strip().encode()==q.raw and not self.running and not self.capture,'source/nested native prepare')
        require(not kwargs.get('use_ngrams',False) and not kwargs.get('enable_multi_hop',False) and kwargs.get('query_preparation_mode','native')=='native','unsupported native legacy/hop/mode')
        original_prepare=self.original_prepare;original_clause=c.compute_clause_attractor_poles
        if self.retain:
            from source_fallback_retention import FallbackRetention,native_with_retention
            original_clause=native_with_retention(original_clause,FallbackRetention(s,c,self.retention,self.qualification))
        original_compute=c.compute_stimulus_vec64;original_telemetry=c._record_pole_telemetry_from_vectors
        def compute(ids,*args,**kw):
            v=original_compute(ids,*args,**kw)
            if self.running:
                rec=s.capture_clause(c,tuple(ids),v)
                self.capture.append((v,rec,tuple(ids)))
            return v
        def cleanup(raw,q_sdr2048=None,beta=18.,recent_poles=None):
            require(self.running,'cleanup outside stock clause path')
            found=[(rc,ids)for v,rc,ids in self.capture if v is raw]
            require(len(found)==1,'native cleanup raw was not exact captured compute object')
            rec,ids=found[0];prop=s.propose(c,rec,raw,qualification=self.qualification)if rec is not None else None
            decision=lease=None
            if prop is None:
                # Native empty-bank arithmetic: preserve no-row fallback and do
                # not let global CA3 rows grant source authority.
                empty=_View(r,());chosen,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(empty,raw,q_sdr2048,beta,recent_poles=None)
                tele=empty.telemetry(())
            else:
                lease=ReadLease(r,self.pilot,self.rows);self.leases.append(lease)
                decision=lease.cleanup(r,q.prompt,self.cue,prop.anchor64,q_sdr2048,recent_poles=None)
                chosen=decision.vector if decision.authority else prop.anchor64
                info=list(decision.candidates)if decision.authority else []
                tele=decision.telemetry
            r.last_top_pole_idx=-1 if tele['row'] is None else tele['row'];r.last_top_pole_resonance=tele['resonance'];r.last_top_pole_salience=tele['salience']
            r.last_ca3_no_match=tele['no_match'];r.last_consolidated_boost_applied=tele['consolidated_boost']
            summary=dict(ids=list(ids),raw_sha=t_sha(raw),selected_sha=t_sha(chosen),candidate=prop is not None,source_status=s.last_reason,authority=bool(decision and decision.authority),row=tele['row'],score=tele['resonance'],info_count=len(info),anchor_sha=None if prop is None else t_sha(prop.anchor64),residual_sha=None if prop is None else t_sha(prop.context_residual64),recent_count=len(recent_poles or ()))
            self.results.append((chosen,prop,decision,lease,summary));return chosen,info
        def telemetry(poles,resonances):
            require(self.running and self.telemetry_calls==0,'unexpected telemetry chronology');self.telemetry_calls+=1
            original_telemetry(poles,resonances)
            selected=[]
            # Native telemetry computes a cosine row match. This value is not
            # authority; require exact object continuity from our own cleanup.
            for i,pole in enumerate(poles):
                matches=[x for x in self.results if x[0] is pole]
                require(len(matches)<=1,'ambiguous exact selected object')
                selected.append(matches[0] if matches else None)
            if len(selected)==1 and selected[0] is not None:
                chosen,prop,decision,lease,summary=selected[0]
                if prop is not None and s.validate_current(c,prop):
                    if decision and decision.authority:
                        require(c.last_selected_ca3_pole_indices==[decision.receipt.row],'native telemetry disagrees with scoped exact row')
                    s.bind_selected(c,prop,chosen);call.proposal=prop;call.selected=chosen;call.decision=decision;call.lease=lease
            call.preparation.append(dict(actual_source_ids=list(s.ids),route='source_fallback'if self.retain else 'stock_clause',source_policy=self.qualification,retention=self.retention,cleanup=[x[-1]for x in self.results],selected_objects=[None if x is None else next(i for i,v in enumerate(self.results)if v is x)for x in selected],selected_count=len(poles),selected_sha=[t_sha(x)for x in poles],native_resonances=list(resonances),native_rows=list(c.last_selected_ca3_pole_indices),bound=call.proposal is not None,source_status=s.last_reason))
        def clause(*args,**kw):
            require(not self.running,'nested stock clause');self.running=True
            try:
                with ExitStack()as stack:
                    stack.enter_context(patch.object(c,'compute_stimulus_vec64',compute));stack.enter_context(patch.object(r,'clean_up_stimulus_in_ca3_attractor',cleanup));stack.enter_context(patch.object(c,'_record_pole_telemetry_from_vectors',telemetry))
                    stack.enter_context(patch.object(r,'discover_second_hop_ca3_pole',lambda **k:None))
                    return original_clause(*args,**kw)
            finally:self.running=False
        try:
            with patch.object(c,'compute_clause_attractor_poles',clause):result=original_prepare(prompt,q_raw,**kwargs)
            require(self.telemetry_calls==1,'stock clause telemetry missing')
            if call.proposal is not None:
                require(result[0] is call.selected and len(result[1])==1 and result[1][0] is call.selected and s.resolve_selected(c,call.selected)is call.proposal,'final native preparation lost exact selected object')
            return result
        finally:
            for lease in self.leases:
                if lease is not call.lease:lease.close()
