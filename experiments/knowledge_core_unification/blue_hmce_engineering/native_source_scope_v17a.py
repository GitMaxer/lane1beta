"""Prospective actual source cue scope: literal occurrence→native cleanup→prep.
No external target/row; genuine rowless known composition separately gated.
Native driver never authorized by this module alone. Unknown scope refuses.
"""
from __future__ import annotations
import contextlib,functools,dataclasses,hashlib,math,threading,os
from pathlib import Path
import numpy as np
import torch
from typed_geometry import require,sha,canon
from source_panel import Source
from g12_source_panel import parse,key,PATTERNS
from relation_gate import Gate,BankView,TELEMETRY,digest,hook
from strict_occurrences_v15b import ordered_occurrence
from source_admission_v15 import witness as source_witness,retained,tsha,tensor64
from unified_kernel_v14 import current_task
from address_provenance import AddressProvenance
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from native_phase_adapter_v17a import receipt
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
ANGLE=.35

def expanded_witness(core,s):
    w=source_witness(core,s);f=parse(s.raw);m=PATTERNS[f.template].fullmatch(s.raw);spans=tuple((name,*m.span(name))for name in ('sref','rref','smass','rmass','role','facet'))
    bounds=[];n=0
    for p in w.bpe.pieces:bounds.append((n,n+len(p)));n+=len(p)
    sites=tuple(tuple(i for i,(l,r)in enumerate(bounds)if l<b+1 and r>a+1)for _,a,b in spans);require(all(sites),'all actual literal ref/mass/role/facet BPE occurrence spans')
    return dataclasses.replace(w,spans=spans,sites=sites)

def stock_positions(core,w,length):
    strip=" .,!?;:'()[]{}"+chr(34);p=[]
    for i,t in enumerate(w.bpe.token_ids):
        x=core.decode_token(t).strip(strip)
        if len(x)>=length and x.lower()not in core.CONTENT_STOP:p.append(i)
    if not p and length==4:p=list(range(len(w.bpe.token_ids)))
    return tuple(p)

def literal_plan(core,w,actual,length):
    ids=tuple(actual);sites=stock_positions(core,w,length);require(ordered_occurrence(w.bpe.token_ids,sites,ids),'actual exact stock lexical occurrence IDs')
    p=retained(w,ids,True);require(p['stock_sites']==sites and p['complete'],'actual protected occurrence plan, all six fields delivered')
    return p

def cue_transport(q,route,mode):
    require(mode in ('source_cue','common_sham'),'fixed source factor mode');q=tensor64(q);a=q.detach().numpy().astype(np.float64);n=float(np.linalg.norm(a));require(n>1e-8,'nonzero actual native pre-cleanup')
    k=route if mode=='source_cue'else ('V17.common.role','all_sources');d=np.unpackbits(np.frombuffer(hashlib.sha256(canon(('V17.native.literal-source',k))).digest(),dtype=np.uint8))[:64].astype(np.float64);d=(2*d-1)/8.;u=a/n;t=d-(d@u)*u;norm=float(np.linalg.norm(t));require(norm>1e-8,'actual fixed source tangent nondegenerate')
    b=(n*(math.cos(ANGLE)*u+math.sin(ANGLE)*t/norm)).astype(np.float32);z=b.astype(np.float64);m=float(np.linalg.norm(z));angle=math.acos(float(np.clip(z@u/m,-1,1)));require(abs(m/n-1)<2e-6 and abs(angle-ANGLE)<2e-6,'matched actual geodesic norm/angle')
    return torch.from_numpy(b),dict(direction_sha=sha(d.tobytes()),mode=mode,angle=angle,norm_before=n,norm_after=m,source_only=True)

def empty_cleanup(ro,q,*a,**kw):
    sub=BankView(ro,[]);out=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,q,*a,**kw);require(not out[1]and sub.last_top_pole_idx==-1 and sub.last_ca3_no_match,'actual native empty eligible-bank refusal')
    for f in TELEMETRY:setattr(ro,f,getattr(sub,f))
    return out

def guarded_apical(ap,orig,q,eligible):
    """G11 witness guard semantics: never fallback to foreign native apical."""
    row=ap.valid()
    if not ap.active_token or row is None or row not in eligible:return None,'no_current_actual_eligible_row'
    if not bool(getattr(ap.core,'apical_feedback_enabled',False)):return None,'native_apical_disabled'
    if q.dtype!=ap.ro.w_ca3_attractors.dtype or q.device!=ap.ro.w_ca3_attractors.device or q.shape!=ap.prepared.shape or not torch.isfinite(q).all():return None,'invalid_native_query'
    norm=torch.nn.functional.normalize(q.detach().float(),dim=0);score=float((ap.ro.w_ca3_attractors[row:row+1]@norm)[0]);threshold=float(ap.ro.apical_min_resonance)
    if not math.isfinite(score)or not math.isfinite(threshold)or score<threshold+1e-6:return None,'native_resonance_refused'
    x=ap.apical(orig,q);require(x is not None and x.get('pole_idx')==row,'actual live selected source row native apical trace');return x,'actual_current_eligible_row'

class NativeSourceScope:
    """Actual methods bound only on a disposable owner, no global activation.
    Caller must supply exact verified prospective policy and external Gate.scope.
    One selected source cue receipt, all distinct primary/fallback attempts kept.
    """
    def __init__(self,core,gate,sources,witnesses,mode,emit,*,training,wave,allow_known_rowless_read=False,experimental_token=None,instances=None):
        require(experimental_token is EXPERIMENT_TOKEN,'native source scope internal prospective harness only; public gate closed')
        require(type(gate)is Gate and gate.core is core and gate.mode=='keyed'and mode in ('source_cue','common_sham')and callable(emit),'fixed source-only native gate')
        self.core=core;self.gate=gate;self.ro=core.dendritic_plateau_readout;self.sources={s.prompt:s for s in sources};self.witnesses=dict(witnesses);self.mode=mode;self.emit=emit;self.training=training;self.wave=wave;self.rowless=allow_known_rowless_read
        self.instances={}if instances is None else dict(instances);self.trainrefs=frozenset(r for s in gate.sources.values()if s.split=='train'for r in key(s)[0]);self.lease=None;self.active=None;self.ap=None;self.in_poles=False;self.n=0;self.receipts={};self.native_writer_receipts=[];self.last_teacher=None
    def own(self):require(self.lease==(os.getpid(),threading.get_ident(),current_task())and self.gate.core is self.core and self.ro is self.core.dendritic_plateau_readout,'exact live source owner/task/thread')
    def current_teacher(self,lesson,position,out):
        self.own();r=self.last_teacher;require(r is not None and r['lesson']==lesson and r['position']==position and r['out']is out and lesson in self.receipts,'actual native ordinary teacher source/prefix/out join')
        return {k:v for k,v in r.items()if k!='out'}
    def _emit(self,stage,**payload):self.emit(dict(stage=stage,**payload))
    def _close_ap(self):
        if self.ap is not None:self.ap.selected=None;self.ap.prepared=None;self.ap.witness.close();self.ap.closed=True;self.ap.thread=None;self.ap=None
    def _close_previous(self):self._close_ap();self.active=None;self.last_teacher=None
    def _source(self,prompt):
        s=self.sources.get(prompt);require(s is not None and s.prompt==prompt and s.raw==prompt.encode()and s.revision==0 and s.source_id in self.witnesses and parse(s.raw)is not None,'exact current enrolled source; unknown scoped request refuses before native prep')
        w=self.witnesses[s.source_id];require(w.source is s and set(key(s)[0])<=self.trainrefs,'exact known refs and literal source occurrence')
        require(not self.training or s.split=='train','held cannot open ordinary teacher')
        route=key(s);eligible=tuple(i for i,rs in enumerate(self.gate.rows)if route in rs)
        if not self.training and not eligible:require(self.rowless,'known rowless composition has separate gated source-only physical read; no foreign fallback')
        return s,w,route,eligible
    @contextlib.contextmanager
    def scope(self):
        require(self.lease is None,'one native source lease');self.gate.check();self.lease=(os.getpid(),threading.get_ident(),current_task());c=self.core;ro=self.ro
        oldprep=c._prepare_language_query;oldpoles=c.compute_clause_attractor_poles;oldcl=c.clause_content_ids;oldstim=c.compute_stimulus_vec64;oldsdr=ro._compute_cortical_sdr2048;oldaddr=c.ca3_sdr_address;oldclean=ro.clean_up_stimulus_in_ca3_attractor;oldtele=c._record_pole_telemetry_from_vectors;oldtoken=c._language_token_components;oldap=c._language_apical_context;oldcue=c._language_apical_cue
        require(oldcl.__func__ is Flat.clause_content_ids,'actual original clause method at native scope install')
        @functools.wraps(oldprep)
        def prepare(prompt,q,*a,**kw):
            self.own();self._close_previous();s,w,route,eligible=self._source(prompt);require(kw.get('query_preparation_mode','native')=='native'and not kw.get('use_ngrams',False)and not kw.get('enable_multi_hop',False)and getattr(c,'ca3_contrast_memory',None)is None,'one native source preparation, no competing geometry')
            i=self.n;self.n+=1;lesson=f'wave{self.wave}-{i}-{s.source_id}'
            self.active=dict(source=s,source_instance_sha=self.instances.get(s.source_id,s.digest),w=w,route=route,eligible=eligible,lesson=lesson,plans={},stimuli=[],sdr=[],attempts=[])
            self.ap=AddressProvenance(c,s.digest,self.emit,enable_apical=True);self.ap.thread=threading.get_ident()
            self.gate.source_event(dict(stage='hmce_begin',source=s.source_id,split=s.split,train=self.training,raw_sha=s.digest,prompt_ids=list(w.bpe.token_ids)))
            self._emit('v17_source_begin',source_sha=s.digest,source_instance_sha=self.active['source_instance_sha'],source_id=s.source_id,lesson=lesson,source_occurrence_sha=w.digest,route=repr(route),eligible=list(eligible),raw_bpe_ids=list(w.bpe.token_ids),bpe_piece_shas=[sha(p)for p in w.bpe.pieces],protected_sites=w.sites,source_only=True)
            try:
                result=oldprep(prompt,q,*a,**kw);self.ap.prepare_result(result);x=self.active;out,poles,*_=result
                require(len(poles)==1 and poles[0]is out,'actual single selected native cue')
                matches=[z for z in x['attempts']if z['returned']is out];require(len(matches)==1,'exact selected actual cleanup object, never nearest guess')
                z=matches[0];row=self.ap.valid()
                if row is not None:require(row in eligible and z['row']==row,'actual valid eligible native chosen row')
                else:require(z['row'] is None,'positive actual row without live provenance forbidden')
                p=dict(stage='v17_source_cue',source_sha=s.digest,source_instance_sha=x['source_instance_sha'],source_id=s.source_id,lesson=lesson,mode=self.mode,occurrence_sha=w.digest,source_key=repr(route),protected_delivery=True,
                    base=z['base'],delivered=z['delivered'],postcleanup=receipt(out),actual_precleanup_sha=z['delivered']['raw_sha'],actual_postcleanup_sha=tsha(out),source_direction=z['direction'],selected_row=row,live_row_receipt_sha=None if row is None else sha(canon(dict(source_sha=s.digest,row=row,pole_sha=tsha(out),bank_before=z['bank_before'],eligible=list(eligible)))),
                    foreign_fallback=False,selected_attempt=z['ordinal'],actual_cleanup_attempts=len(x['attempts']),rowless_known_geometry=row is None and not self.training,source_only=True,output_authority=False)
                p['cue_sha']=sha(canon(p));self.receipts[lesson]=dict(p,prepared=out.detach().clone(),primary=x['plans']['primary']);self._emit('v17_source_selected',**{k:v for k,v in p.items()if k!='stage'});return result
            finally:self.gate.source_event(dict(stage='hmce_selected',source=s.source_id))
        @functools.wraps(oldpoles)
        def poles(prompt,*a,**kw):
            self.own();require(self.active is not None and prompt.encode()==self.active['source'].raw and not self.in_poles,'exact one literal clause source');self.in_poles=True
            try:return oldpoles(prompt,*a,**kw)
            finally:self.in_poles=False
        @functools.wraps(oldcl)
        def clause(ids):
            out=oldcl(ids);self.own()
            if self.in_poles:
                x=self.active;require(tuple(ids)==x['w'].bpe.token_ids and 'primary'not in x['plans'],'one full-source native primary occurrence; partial/multiclause refused')
                p=literal_plan(c,x['w'],out,3);x['plans']['primary']=p;return list(p['ids'])
            return out
        @functools.wraps(oldstim)
        def stimulus(ids):
            self.own();given=tuple(ids);deliver=ids
            if self.in_poles:
                x=self.active;w=x['w'];fb=tuple(w.bpe.token_ids[i]for i in stock_positions(c,w,4));p=x['plans'].get('primary');pt='primary'
                if p is None or given!=p['ids']:
                    require(given==fb and 'fallback'not in x['plans'],'actual fallback stock list or refuse partial source cue');p=literal_plan(c,w,given,4);x['plans']['fallback']=p;pt='fallback';deliver=list(p['ids'])
                require(tuple(deliver)==p['ids'],'actual protected stimulus input occurrence');val=oldstim(deliver);z=dict(point=pt,actual_ids=p['ids'],actual_sites=p['sites'],q=receipt(val),given_ids=given);x['stimuli'].append(z);self._emit('v17_native_stimulus',lesson=x['lesson'],**z);return val
            return oldstim(deliver)
        @functools.wraps(oldaddr)
        def address(text,ids):
            self.own()
            if self.in_poles:
                x=self.active;w=x['w'];require(text.encode()==x['source'].raw and tuple(ids)==tuple(w.bpe.token_ids[i]for i in stock_positions(c,w,4)),'exact actual fallback SDR source')
                p=x['plans'].get('fallback')or literal_plan(c,w,ids,4);x['plans']['fallback']=p;z=oldaddr(text,list(p['ids']));require(tuple(z)==p['ids'],'actual native address preserves protected occurrence');return z
            return oldaddr(text,ids)
        @functools.wraps(oldsdr)
        def sdr(ids,*a,**kw):
            z=oldsdr(ids,*a,**kw);self.own()
            if self.in_poles:
                x=self.active;matches=[(k,v)for k,v in x['plans'].items()if v['ids']==tuple(ids)];require(matches,'actual protected SDR occurrence')
                pt,p=matches[-1];r=dict(point=pt,actual_ids=p['ids'],actual_sites=p['sites'],sdr=receipt(z));x['sdr'].append(r);self._emit('v17_native_sdr',lesson=x['lesson'],**r)
            return z
        @functools.wraps(oldclean)
        def cleanup(q,*a,**kw):
            self.own();x=self.active;require(self.in_poles and x is not None and self.gate.active is not None and len(x['stimuli'])==len(x['attempts'])+1 and len(x['sdr'])==len(x['attempts'])+1,'actual one source stimulus+SDR evidence per cleanup attempt')
            st=x['stimuli'][-1];sd=x['sdr'][-1];native_sdr=kw.get('q_sdr2048',a[0]if a else None);require(tsha(q)==st['q']['raw_sha']and native_sdr is not None and tsha(native_sdr)==sd['sdr']['raw_sha']and st['actual_sites']==sd['actual_sites'],'actual native protected stimulus/SDR q join')
            cue,m=cue_transport(q,x['route'],self.mode);b=digest(ro)
            def native(q,*a,**kw):
                if not x['eligible']:
                    out=empty_cleanup(ro,q,*a,**kw);self._emit('v17_native_empty_eligible',lesson=x['lesson'],eligible=[],foreign_fallback=False,selected_row=None);return out
                return oldclean(q,*a,**kw)
            out=self.ap.cleanup(native,cue,*a,**kw);row=self.ap.witness.selected_row(out[0]);require(row is None or row in x['eligible'],'no foreign native cleanup row')
            z=dict(ordinal=len(x['attempts']),base=receipt(q),delivered=receipt(cue),postcleanup=receipt(out[0]),direction=m,row=row,bank_before=b,returned=out[0],source_plan=st['actual_sites']);x['attempts'].append(z);self._emit('v17_native_cleanup_attempt',lesson=x['lesson'],**{k:v for k,v in z.items()if k!='returned'});return out
        @functools.wraps(oldtele)
        def telemetry(vs,res):
            self.own();require(self.ap is not None,'actual source telemetry');z=self.ap.telemetry(oldtele,vs,res)
            if len(vs)==1 and self.ap.witness.selected_row(vs[0])is None and c.last_selected_ca3_pole_indices:
                c.last_selected_ca3_pole_indices=[-1];c.last_selected_ca3_pole_saliences=[1.]
            return z
        @functools.wraps(oldtoken)
        def token(q,prefix,pos,*a,**kw):
            self.own();x=self.active;require(x is not None and self.ap is not None and x['lesson']in self.receipts,'actual source prepared before native token');row=self.ap.valid()
            require(row is None or row in x['eligible'],'actual native live row authority before decoder')
            z=self.ap.token(oldtoken,q,prefix,pos,*a,**kw);out=z[1];frames=tuple(out.zone_event_frames);ticks=tuple(f.tick_id for f in frames)
            rr=[]
            for f in frames:
                rr.append(dict(tick=f.tick_id,active=list(f.active_zone_ids),router_input=receipt(f.router_input)if isinstance(getattr(f,'router_input',None),torch.Tensor)else None,mesh_activity=receipt(f.mesh_activity),spikes=receipt(f.spikes_by_zone),final=receipt(f.mesh_final_source)if isinstance(getattr(f,'mesh_final_source',None),torch.Tensor)else None))
            r=dict(lesson=x['lesson'],source_sha=x['source'].digest,source_instance_sha=x['source_instance_sha'],cue_sha=self.receipts[x['lesson']]['cue_sha'],position=int(pos),prefix=list(prefix),ticks=ticks,eventful=bool(c.spiking_language_loop.last_spike_nonzero),physical_sha=sha(canon(rr)),out=out)
            self.last_teacher=r;self._emit('v17_token_physical',**{k:v for k,v in r.items()if k!='out'},frames=rr,live_row=row);return z
        @functools.wraps(oldap)
        def apical(q):
            self.own();out,reason=guarded_apical(self.ap,oldap,q,self.active['eligible']);self._emit('v17_actual_apical_context',lesson=self.active['lesson'],reason=reason,row=None if out is None else out.get('pole_idx'),status=None if out is None else out.get('trace_status'),query_sha=tsha(q));return out
        @functools.wraps(oldcue)
        def apical_cue(ctx,pos):
            self.own();row=self.ap.valid();require(row is not None and row in self.active['eligible']and ctx.get('pole_idx')==row,'actual live source row apical cue, no fallback');z=oldcue(ctx,pos);self._emit('v17_actual_apical_cue',lesson=self.active['lesson'],position=pos,row=row,cue=None if z is None else receipt(z));return z
        writer=ReadoutBanks._imprint_ca3_pole
        @functools.wraps(writer)
        def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):
            self.own();i=len(self.gate.writes);require(readout is ro and self.training and self.gate.batch is not None and i<len(self.gate.train_sources),'actual native source writer slot')
            s,route,_=self.gate.train_sources[i];lesson=f'wave{self.wave}-{i}-{s.source_id}';r=self.receipts[lesson];p=r['primary'];w=self.witnesses[s.source_id]
            require(tuple(stimulus_ids)==p['stock']and ordered_occurrence(w.bpe.token_ids,p['stock_sites'],tuple(stimulus_ids)),'actual original native writer lexical occurrence sequence')
            q=torch.nn.functional.normalize(r['prepared'],dim=0);require(torch.equal(query,q),'actual native memory writer prepared q exact normalization')
            require(ordered_occurrence(w.bpe.token_ids,p['sites'],p['ids']),'actual protected source writer occurrence')
            row=writer(readout,query,list(p['ids']),response_content_ids,f_mod) # ordinary teacher IDs never inspected here
            z=dict(lesson=lesson,source_sha=s.digest,source_instance_sha=self.instances.get(s.source_id,s.digest),cue_sha=r['cue_sha'],actual_native_writer_raw_input=list(stimulus_ids),actual_native_writer_delivered=list(p['ids']),actual_delivered_sites=p['sites'],actual_query=receipt(query),row=row,bank_after=digest(ro),source_only=True,output_authority=False);self.native_writer_receipts.append(z);self._emit('v17_native_source_writer',**z);return row
        try:
            with contextlib.ExitStack()as stack:
                for obj,n,f in ((c,'_prepare_language_query',prepare),(c,'compute_clause_attractor_poles',poles),(c,'clause_content_ids',clause),(c,'compute_stimulus_vec64',stimulus),(c,'ca3_sdr_address',address),(ro,'_compute_cortical_sdr2048',sdr),(ro,'clean_up_stimulus_in_ca3_attractor',cleanup),(c,'_record_pole_telemetry_from_vectors',telemetry),(c,'_language_token_components',token),(c,'_language_apical_context',apical),(c,'_language_apical_cue',apical_cue)):
                    stack.enter_context(hook(obj,n,f))
                if self.training:stack.enter_context(hook(ReadoutBanks,'_imprint_ca3_pole',staticmethod(imprint)))
                yield self
            require(self.n>0 and (not self.training or len(self.native_writer_receipts)==self.n),'complete actual source prepare/writer chain')
        finally:self._close_previous();self.lease=None
# Capability is only used by test fixtures/locked prospective runner. It is not
# a security boundary or permission; public runner native entry remains closed.
EXPERIMENT_TOKEN=object()
