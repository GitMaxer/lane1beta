"""Prospective G12c: passive true provenance, conflict-only native eligibility.

Ordinary stock until a *real* distinct raw-admitted native facet writer has
established a live dual-facet family. Only actual positive foreign cleanup
with genuine same-source qualified local rows permits actual native subset
retrieval. No phase/target label, no forced new row, no synthetic cue.
Reuses frozen G12 admission and native Gate arithmetic, same-owner scopes.
"""
from __future__ import annotations
import base64,contextlib,functools,hashlib,json,math,os,threading
import numpy as np
from dataclasses import dataclass
import torch
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from relation_gate import Gate,BankView,TELEMETRY,FIELDS,NATIVE_IMPRINT,hook,digest,req,sha
from g12_source_panel import parse,key
from g12_precleanup_admission import Admission,tensor,bytes_sha,MERGE

POLICIES=('stock','precleanup_only','conflict_true','conflict_sham')
def family(k):return (k[0],k[1])if k is not None else None

def same_facet(k,j):return k is not None and j is not None and k[2]==j[2]
def opposed(k,j):return k is not None and j is not None and family(k)==family(j)and k[2]!=j[2]

def full_tensor(t):
    if t is None:return None
    a=t.detach().cpu().contiguous().numpy();req(np.isfinite(a).all(),'finite actual native local lookup tensor');b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())

def pole_sha(ro,i):return bytes_sha(ro.w_ca3_attractors[i])
def row_ptr(a,b):return a.data_ptr()==b.data_ptr()and a.shape==b.shape and a.dtype==b.dtype and torch.equal(a,b)

def row_cossim(ro,i,j):
    a=torch.nn.functional.normalize(ro.w_ca3_attractors[i],dim=0);b=torch.nn.functional.normalize(ro.w_ca3_attractors[j],dim=0);return float(torch.dot(a,b))

@dataclass(frozen=True)
class ForkProvenance:
    owner_token:int
    readout_token:int
    owner_digest:str
    W_digest:str
    clock:int
    bank_digest:str
    row_digest:str
    rows:tuple
    verified:tuple

class ConflictAdmission(Admission):
    def finish(self,s,result,core):
        data=self.accepted
        if data is not None:
            v,r=data;g=self.gate;req(g.batch is not None and len(g.train_sources)>0,'actual native train admission')
            i=len(g.train_sources)-1;req(i not in g.admitted,'one actual raw admission per real lesson');g.admitted[i]=dict(source=s.source_id,raw_sha=s.digest,vector=v.detach().clone(),receipt=r)
        return super().finish(s,result,core)

class ConflictGate(Gate):
    def __init__(self,core,sources,emit,capacity=128,seed=3581):
        super().__init__(core,sources,'stock',emit,capacity=capacity,key_fn=key,parse_fn=parse)
        self.seed=seed;self.policy='stock';self.admission=ConflictAdmission(self,emit,False);self.verified={};self.admitted={};self.corrected={};self.current=None;self.selected={}
    def configure(self,policy):
        req(policy in POLICIES and self.thread is None and self.active is None and self.mode=='stock','safe owner policy switch outside scope')
        self.policy=policy;self.admission.enabled=policy!='stock'
    def state_digest(self):
        payload=dict(rows=self.row_digest(),verified={repr(k):v for k,v in sorted(self.verified.items(),key=lambda z:repr(z[0]))})
        return sha(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    def freeze_fork(self,owner_digest,W_digest,clock):
        req(self.thread is None and self.active is None and self.mode=='stock' and self.core.dendritic_plateau_readout is self.ro and len(self.rows)==len(self.ro.w_ca3_attractors),'exact acquired owner at checkpoint')
        req(int(self.core.chemistry.tick)==clock and not self.verified,'ordinary stock checkpoint has no fabricated dual-facet authority')
        return ForkProvenance(id(self.core),id(self.ro),owner_digest,W_digest,clock,digest(self.ro),self.row_digest(),tuple(tuple(sorted(x,key=repr))for x in self.rows),tuple())
    def restore_fork(self,checkpoint,owner_digest,W_digest,clock):
        req(type(checkpoint)is ForkProvenance and checkpoint.owner_token==id(self.core)and checkpoint.readout_token==id(self.ro)and self.core.dendritic_plateau_readout is self.ro,'foreign owner provenance refused')
        req(self.thread is None and self.active is None and self.mode=='stock' and checkpoint.owner_digest==owner_digest and checkpoint.W_digest==W_digest and checkpoint.clock==clock==int(self.core.chemistry.tick)and checkpoint.bank_digest==digest(self.ro),'exact acquired owner/bank continuity required')
        self.rows=[set(x)for x in checkpoint.rows];self.verified={};req(len(self.rows)==len(self.ro.w_ca3_attractors)and self.row_digest()==checkpoint.row_digest,'exact passive acquired row provenance restore')
        self.admitted={};self.corrected={};self.current=None;self.selected={};req(self.admission.accepted is None,'unconsumed raw admission')
    def source_event(self,r):
        if r['stage']=='hmce_begin':
            req(self.current is None,'one active conflict source');super().source_event(r);self.current=dict(source=r['source'],correction=None,cleanup_calls=0);return
        if r['stage']=='hmce_selected':
            req(self.current is not None and self.current['source']==r['source'],'same observed source completion')
            c=self.current['correction']
            if c is not None:
                req(r['selected_query']['sha256']==c['chosen_sha']and list(r['indices'])==[c['chosen_row']],'actual qualified native local cue selected, not foreign row')
                if self.batch is not None:
                    i=len(self.train_sources)-1;req(i not in self.corrected,'one correction per real lesson');self.corrected[i]=c
                self.emit(dict(stage='conflict_selected',source=r['source'],raw_sha=c['raw_sha'],actual_foreign_row=c['foreign_row'],actual_local_row=c['chosen_row'],selected_q_sha=r['selected_query']['sha256'],sham=c['sham']))
            if self.batch is not None:self.selected[len(self.train_sources)-1]=r['selected_query']['sha256']
            super().source_event(r);self.current=None;return
        super().source_event(r)
    def _live_evidence(self,k):
        f=family(k);ev=self.verified.get(f)
        if ev is None:return False
        i=ev['own_row'];rows=ev['opposing_rows']
        if not(0<=i<len(self.rows)and pole_sha(self.ro,i)==ev['own_sha']and ev['key']in self.rows[i] and not any(opposed(ev['key'],x)for x in self.rows[i])):return False
        return bool(rows and all(0<=j<len(self.rows)and j!=i and pole_sha(self.ro,j)==h and ev['key']not in self.rows[j] and any(opposed(ev['key'],x)for x in self.rows[j])and row_cossim(self.ro,i,j)<MERGE for j,h in rows))
    def _rule(self,q,foreign):
        self.check();req(self.active is not None,'source-scoped actual conflict')
        s,k,_=self.active
        if self.policy not in ('conflict_true','conflict_sham'):return None,'inactive_policy'
        if k is None or parse(s.raw)is None:return None,'unknown_source'
        if not self._live_evidence(k):return None,'no_verified_live_dual_facet'
        if foreign<0 or foreign>=len(self.rows):return None,'no_positive_native_foreign'
        if k in self.rows[foreign]and not any(opposed(k,x)for x in self.rows[foreign]):return None,'ordinary_selected_own_route'
        if not any(opposed(k,j)for j in self.rows[foreign]):return None,'foreign_not_same_family_competing_facet'
        req(isinstance(q,torch.Tensor)and q.dtype==torch.float32 and q.device.type=='cpu'and q.shape==(64,)and bool(torch.isfinite(q).all())and float(q.norm())>1e-8,'actual finite native conflict query')
        z=torch.nn.functional.normalize(q,dim=0);sims=self.ro.w_ca3_attractors@z
        group=[i for i,rs in enumerate(self.rows)if k in rs and not any(opposed(k,x)for x in rs)]
        eligible=[i for i in group if i!=foreign and float(sims[i])>=MERGE and row_cossim(self.ro,i,foreign)<MERGE]
        if not eligible:return None,'no_qualified_distinct_same_source_row'
        route=k;ix=eligible
        if self.policy=='conflict_sham':
            # Deterministic cardinality-matched source derangement. True
            # conflict detector unchanged; wrong same-facet source groups only.
            # No teacher, no outcome-based selection, no fabricated local rows.
            candidates=[]
            keys=sorted({x for rs in self.rows for x in rs if same_facet(x,k)and family(x)!=family(k)},key=repr)
            for zkey in keys:
                loc=[i for i,rs in enumerate(self.rows)if zkey in rs and k not in rs and i!=foreign and i not in eligible]
                if len(loc)==len(eligible):candidates.append((zkey,loc))
            if not candidates:return None,'matched_sham_cardinality_unavailable'
            j=int.from_bytes(hashlib.sha256(str(self.seed).encode()+b'\0'+s.raw+b'\0'+repr(k).encode()).digest()[:8],'big')%len(candidates);route,ix=candidates[j]
        return dict(source=s.source_id,raw_sha=s.digest,lesson=len(self.train_sources)-1 if self.batch is not None else None,key=k,route=route,foreign_row=foreign,own_eligible=eligible,chosen_eligible=ix,own_cosines=[float(sims[i])for i in eligible],sham=self.policy=='conflict_sham'),None
    def _lookup(self,old,q,*args,**kw):
        self.check();p,info=old(q,*args,**kw)
        if self.active is None or self.policy not in ('conflict_true','conflict_sham'):return p,info
        req(self.current is not None,'real source prepare conflict scope');self.current['cleanup_calls']+=1
        s,k,_=self.active;ro=self.ro
        if self.current['cleanup_calls']!=1 or not info or float(info[0][0])<.25:return p,info
        foreign=int(ro.last_top_pole_idx);req(0<=foreign<len(self.rows)and row_ptr(p,ro.w_ca3_attractors[foreign]),'actual native global row pointer')
        d,reason=self._rule(q,foreign)
        if d is None:
            self.emit(dict(stage='conflict_refusal',source=s.source_id,raw_sha=s.digest,lesson=len(self.train_sources)-1 if self.batch is not None else None,foreign_row=foreign,reason=reason));return p,info
        ix=d['chosen_eligible'];sub=BankView(ro,ix)
        sd=kw.get('q_sdr2048',args[0]if len(args)>0 else None);beta=kw.get('beta',args[1]if len(args)>1 else 18.0);recent=kw.get('recent_poles',args[2]if len(args)>2 else None)
        local_inputs=dict(q=full_tensor(q),q_sdr2048=full_tensor(sd),beta=float(beta),recent_poles=[full_tensor(x)for x in recent[-3:]]if recent else[],poles=full_tensor(sub.w_ca3_attractors),sdr=full_tensor(sub.w_ca3_sdr),salience=full_tensor(sub.w_ca3_salience),sdr_column_usage=full_tensor(sub.sdr_column_usage))
        local,localinfo=ReadoutMath.clean_up_stimulus_in_ca3_attractor(sub,q,*args,**kw)
        li=int(sub.last_top_pole_idx)
        if not localinfo or li<0 or float(localinfo[0][0])<.25:
            self.emit(dict(stage='conflict_refusal',source=s.source_id,raw_sha=s.digest,lesson=len(self.train_sources)-1 if self.batch is not None else None,foreign_row=foreign,reason='native_local_cleanup_no_positive_match',eligible=ix,sham=d['sham']));return p,info
        req(0<=li<len(ix)and row_ptr(local,sub.w_ca3_attractors[li]),'actual local cleanup row pointer')
        row=ix[li];mapped=[]
        for sc,v in localinfo:
            ids=[j for j in range(len(ix))if row_ptr(v,sub.w_ca3_attractors[j])];req(len(ids)==1,'native local returned row actual object provenance');mapped.append((sc,ro.w_ca3_attractors[ix[ids[0]]]))
        req(torch.equal(local,ro.w_ca3_attractors[row])and row_ptr(mapped[0][1],ro.w_ca3_attractors[row]),'same physical selected local vector and live row')
        oldtele={f:getattr(ro,f)for f in TELEMETRY}
        for f in TELEMETRY:setattr(ro,f,row if f=='last_top_pole_idx'else getattr(sub,f))
        record=dict(d,chosen_row=row,chosen_sha=pole_sha(ro,row),q=tensor(q),foreign_pole=tensor(p),foreign_score=float(info[0][0]),actual_local_pole=tensor(mapped[0][1]),local_score=float(localinfo[0][0]),old_native_telemetry=oldtele,bank_digest=digest(ro),actual_native_local_lookup=True,local_native_inputs=local_inputs,local_candidates=[dict(score=float(sc),row=ix[next(j for j in range(len(ix))if row_ptr(v,sub.w_ca3_attractors[j]))])for sc,v in localinfo],live_verified_evidence=self.verified[family(k)])
        req(self.current['correction']is None,'one source-local correction');self.current['correction']=record
        self.emit(dict(stage='conflict_corrected',**{k:repr(v)if k in ('key','route')else v for k,v in record.items()}))
        return mapped[0][1],mapped
    def _establish(self,i,row,query):
        ev=self.admitted.get(i)
        if ev is None:return
        s,k,_=self.train_sources[i];req(s.source_id==ev['source']and s.digest==ev['raw_sha']and self.selected[i]==bytes_sha(ev['vector']),'actual own source admitted native selected q')
        v=torch.nn.functional.normalize(ev['vector'],dim=0);req(torch.allclose(query,v,atol=2e-7,rtol=0),'actual admitted q reaches native writer')
        req(k in self.rows[row],'actual writer row registered own source truth')
        opposing=[j for j,rs in enumerate(self.rows)if any(opposed(k,x)for x in rs)]
        if not opposing or row in opposing or any(row_cossim(self.ro,row,j)>=MERGE for j in opposing):
            self.emit(dict(stage='dual_facet_refusal',source=s.source_id,raw_sha=s.digest,row=row,opposing=opposing,reason='no_distinct_live_competing_facet'));return
        f=family(k);ev0=dict(key=k,source=s.source_id,source_sha=s.digest,own_row=row,own_sha=pole_sha(self.ro,row),opposing_rows=[(j,pole_sha(self.ro,j))for j in opposing],writer_query_sha=bytes_sha(query))
        self.verified[f]=ev0;self.emit(dict(stage='dual_facet_established',source=s.source_id,source_sha=s.digest,family=repr(f),key=repr(k),own_row=row,own_sha=ev0['own_sha'],opposing_rows=ev0['opposing_rows'],actual_writer_q_sha=ev0['writer_query_sha']))
    def _merge_local(self,source,k,route,ix,query,stimulus_ids,response_content_ids,f_mod):
        """Use exact stock native arithmetic on the *verified actual subset*.

        Only existing eligible merge allowed, never new row insertion. Truth
        sidecar tracks actual source even for explicit deranged control.
        """
        self.check();req(self.batch is not None and self.sources.get(source.source_id)is source and self.key_fn(source)==k,'actual registered source writer authority')
        n=len(self.rows);ro=self.ro;before=digest(ro);side0=self.row_digest()
        req(query.shape==(64,)and query.dtype==torch.float32 and all(0<=j<n for j in ix)and ix and len(set(ix))==len(ix),'qualified scoped actual native writer subset')
        sub=BankView(ro,ix);li=NATIVE_IMPRINT(sub,query,stimulus_ids,response_content_ids,f_mod)
        req(0<=li<len(ix)and len(sub.w_ca3_attractors)==len(ix),'no new native row at conflict writer')
        row=ix[li];candidate=BankView(ro,list(range(n)));old={f:getattr(ro,f)for f in FIELDS};oldrows=[set(r)for r in self.rows]
        for f in FIELDS[:3]:getattr(candidate,f)[row].copy_(getattr(sub,f)[li])
        candidate.sdr_column_usage=sub.sdr_column_usage.clone()
        req(all(torch.equal(getattr(candidate,f)[j],getattr(ro,f)[j])for j in range(n)if j!=row for f in FIELDS[:3])and digest(ro)==before,'no unrelated actual physical row change')
        try:
            for f in FIELDS:setattr(ro,f,getattr(candidate,f))
            self.rows[row].add(k);req(digest(ro)==digest(candidate)and len(self.rows)==n,'exact actual scoped native merge and truth sidecar')
        except BaseException:
            for f,v in old.items():setattr(ro,f,v)
            self.rows=oldrows;raise
        rec=dict(stage='relation_write',source=source.source_id,source_key=repr(k),route_key=repr(route),raw_sha=source.digest,eligible=list(ix),row=row,new=False,cross_route_merge=bool(route!=k),bank_before=before,bank_after=digest(ro),side_before=side0,side_after=self.row_digest(),query_sha=bytes_sha(query),actual_stimulus_ids=list(stimulus_ids))
        self.writes.append(rec);self.emit(rec);return row
    def _writer(self,old,readout,query,stimulus_ids,response_content_ids,f_mod):
        self.check();i=len(self.writes);req(self.batch is not None and i<len(self.train_sources)and readout is self.ro,'real owner/source writer scope');source,k,inputs=self.train_sources[i];req(source.source_id==self.batch[i]and source.split=='train'and all(t in inputs for t in stimulus_ids),'actual source BPE join');d=self.corrected.get(i);local_writer=False
        if d is not None:
            req(d['source']==source.source_id and d['raw_sha']==source.digest and self.selected[i]==d['chosen_sha'],'actual source-specific corrected writer cue')
            v=self.ro.w_ca3_attractors[d['chosen_row']];req(pole_sha(self.ro,d['chosen_row'])==d['chosen_sha']and torch.allclose(query,torch.nn.functional.normalize(v,dim=0),atol=2e-7,rtol=0),'actual corrected cue true writer')
            route=d['route'];eligible=[j for j in d['chosen_eligible']if route in self.rows[j]];sims=self.ro.w_ca3_attractors@query;global_row=int(sims.argmax());req(d['chosen_row']in eligible and max(float(sims[j])for j in eligible)>=MERGE,'no forced new native row at actual corrected writer')
            if global_row not in eligible:
                local_writer=True;row=self._merge_local(source,k,route,eligible,query,stimulus_ids,response_content_ids,f_mod)
                req(row in eligible and not self.writes[-1]['new'],'actual native subset writer merged local existing row')
            else:row=old(readout,query,stimulus_ids,response_content_ids,f_mod);req(row in eligible and not self.writes[-1]['new'],'actual ordinary writer remains within corrected source scope')
            self.emit(dict(stage='conflict_writer',source=source.source_id,raw_sha=source.digest,lesson=i,query_sha=bytes_sha(query),chosen_read_row=d['chosen_row'],actual_writer_row=row,global_nearest=global_row,local_writer=local_writer,sham=d['sham'],route_key=repr(route),true_key=repr(k),truth_side_after=self.row_digest(),native_new=False))
        else:row=old(readout,query,stimulus_ids,response_content_ids,f_mod)
        self._establish(i,row,query);return row
    @contextlib.contextmanager
    def scope(self,batch=None):
        req(self.mode=='stock'and self.current is None,'default passive stock before conflict scope')
        self.admitted={};self.corrected={};self.selected={};before=self.state_digest()
        with super().scope(batch)as g:
            old=self.ro.clean_up_stimulus_in_ca3_attractor;writer=ReadoutBanks._imprint_ca3_pole
            @functools.wraps(old)
            def lookup(q,*args,**kw):return self._lookup(old,q,*args,**kw)
            @functools.wraps(writer)
            def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):return self._writer(writer,readout,query,stimulus_ids,response_content_ids,f_mod)
            with contextlib.ExitStack()as stack:
                stack.enter_context(hook(self.ro,'clean_up_stimulus_in_ca3_attractor',lookup))
                if batch is not None:stack.enter_context(hook(ReadoutBanks,'_imprint_ca3_pole',staticmethod(imprint)))
                yield g
            req(self.current is None and self.mode=='stock','no conflict or mode leaked')
        if batch is None:req(self.state_digest()==before,'read-only actual source/facet sidecar unchanged')
