"""Detached source-qualified relational proposal, no native owner creation/writes.
Caller must bind actual native hook provenance; source/fact annotations are supplied
observations, NOT independently authenticated truth. No teacher ledger or target IDs.
"""
from dataclasses import dataclass
from collections import defaultdict
import asyncio,hashlib,math,os,threading,weakref,inspect
from pathlib import Path
import torch
from torch.nn import functional as F
import panel as rp
import role_source_panel as legacy
from pilot_scope import LiteralOccurrence,Registry
PANEL_SHA="8641267dd15b7b846b5bd8e813f33a40bfcc3d39c49272d5281f36d8578c0988"
LEGACY_SHA="500ceb76242312c5dfd5558abe04a7ac5323f3b7307b3a87f46948cdc90a4cdd"
SCOPE_SHA="cc306a50a778c0a7bb284dec987598d5263ecfba67a21732549c7d18949e62aa"
ANGLE=.125
def req(v,m):
    if not v:raise ValueError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def source_sha(x):return sha(Path(x).read_bytes())
def task():
    try:return asyncio.current_task()
    except RuntimeError:return None
def token_ok(t):return type(t)is int and 0<=t<50256
def v64(x):
    return isinstance(x,torch.Tensor)and x.dtype==torch.float32 and x.device.type=="cpu"and x.shape==(64,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8
def td(x):return sha(x.detach().contiguous().numpy().tobytes())
def current(reg,r):
    return type(reg)is Registry and type(r)is LiteralOccurrence and reg._occ.get(r.occurrence_id)is r and reg.current(r)
def _same_raw(rs):
    a=rs[0];return all((r.scope,r.source_id,r.revision,r.raw)==(a.scope,a.source_id,a.revision,a.raw)for r in rs) and len({r.occurrence_id for r in rs})==len(rs) and all(x.end<=y.start for x,y in zip(sorted(rs,key=lambda r:r.start),sorted(rs,key=lambda r:r.start)[1:]))
def _query_current(reg,cue,context):
    return current(reg,cue)and current(reg,context)and cue.scope==rp.SCOPE and cue.role in rp.ROLES and cue.source_class=="person"and context.role=="context"and context.source_class=="place"and _same_raw((cue,context))
def _execution_identity():return (os.getpid(),threading.get_ident(),task())
def _pins():
    req(source_sha(rp.__file__)==PANEL_SHA and source_sha(legacy.__file__)==LEGACY_SHA and source_sha(inspect.getsourcefile(LiteralOccurrence))==SCOPE_SHA,"reviewed source pins")

@dataclass(frozen=True,eq=False)
class FactObservation:
    annotation_id:str
    group:str
    giver:LiteralOccurrence
    receiver:LiteralOccurrence
    context:LiteralOccurrence
    status:str="positive"
    @property
    def receipts(self):return self.giver,self.receiver,self.context
@dataclass(frozen=True,eq=False)
class SlotPermit:
    # No fact identity or partner ID exposed. Digest/epoch are freshness guards,
    # NEVER sensory inputs, native row selectors, training targets or evidence truth.
    slot:tuple
    status:str
    evidence_digest:str
    fact_epoch:int
    fact_source_epoch:int
    query_source_epoch:int
    authority:bool=False
    execution_permitted:bool=False

class FactSlotRegistry:
    """Pre-row functional-slot qualifier over independently supplied actual fact
    occurrences. Internal full relation signatures detect conflict; no answer
    lookup API. Supplied group claims are not cryptographic source independence.
    """
    def __init__(self,fact_sources,cap=512):
        _pins();req(type(fact_sources)is Registry and type(cap)is int and 1<=cap<=2048,"bounded fact sources")
        self.sources=fact_sources;self.cap=cap;self._owner=_execution_identity();self._closed=False;self._obs={};self._source_group={};self._issued=[];self.epoch=0
    def _check(self):
        req(not self._closed and self._owner==_execution_identity(),"foreign or expired fact registry")
    def close(self):
        req(self._owner==_execution_identity(),"foreign fact registry close")
        self._closed=True;self._issued.clear()
    def _valid(self,o):
        if type(o)is not FactObservation:return False
        g,r,c=o.receipts
        return (all(current(self.sources,x)for x in o.receipts)and _same_raw(o.receipts)and g.scope==rp.SCOPE
            and (g.role,r.role,c.role)==("giver","receiver","context")and(g.source_class,r.source_class,c.source_class)==("person","person","place")
            and g.identity!=r.identity and o.status in ("positive","negative","unknown")
            and type(o.annotation_id)is str and 0<len(o.annotation_id)<=256 and type(o.group)is str and 0<len(o.group)<=256)
    def observe(self,o):
        self._check();req(self._valid(o),"current actual fact occurrence triplet required")
        g,r,c=o.receipts;key=(g.scope,g.source_id,g.revision)
        old=self._obs.get(o.annotation_id)
        if old is not None:
            req(old is o,"conflicting annotation replay");return False
        sig=(o.group,g.key,r.key,c.key,o.status,g.raw_sha)
        req(key not in self._source_group or self._source_group[key]==sig,"conflicting annotation or fabricated independent group")
        req(len(self._obs)<self.cap,"fact cap")
        self._source_group[key]=sig;self._obs[o.annotation_id]=o;self.epoch+=1;self._issued.clear();return True
    def _qualify(self,query_sources,cue,context,operation):
        # Only direct partner relation. Future inverse is relation direction, not
        # target lookup; a current observed inverse fact may qualify as evidence,
        # but actual native trace still requires actual supervised native write.
        self._check()
        if not _query_current(query_sources,cue,context)or operation!="partner":
            return "NO_SOURCE",None,sha(b"no_source")
        slot=(cue.key,context.identity,operation)
        pos=defaultdict(list);neg=defaultdict(list)
        for o in self._obs.values():
            if not self._valid(o):continue
            g,r,c=o.receipts
            if c.identity!=context.identity or c.scope!=cue.scope:continue
            a,b=(g,r)if cue.role=="giver"else(r,g)
            if a.key!=cue.key:continue
            if o.status=="positive":pos[b.key].append(o)
            elif o.status=="negative":neg[b.key].append(o)
        # A rival positive witness is conflict even if it is only one group.
        if len(pos)>1 or any(k in neg for k in pos):status="CONFLICT"
        elif not pos:status="UNKNOWN"
        else:
            rows=next(iter(pos.values()))
            # Avoid duplicate raw source/group inflation. Distinct groups and
            # raw texts must actually coexist in a pair, not independent counts.
            independent=any(a.group!=b.group and a.giver.source_id!=b.giver.source_id and a.giver.raw_sha!=b.giver.raw_sha for i,a in enumerate(rows)for b in rows[i+1:])
            status="QUALIFIED"if independent else"INSUFFICIENT"
        # Evidence digest only, excludes partner ID field from exported view.
        # Raw SHA indirectly commits to full input factual bytes; not used by geometry.
        allrows=[o for rows in (*pos.values(),*neg.values())for o in rows]
        proof=tuple(sorted((o.annotation_id,o.group,o.giver.source_id,o.giver.revision,o.giver.raw_sha,o.status)for o in allrows))
        return status,slot,sha(repr(proof).encode())
    def qualify(self,query_sources,cue,context,operation):
        status,slot,h=self._qualify(query_sources,cue,context,operation)
        if status!="QUALIFIED":return status,None
        req(len(self._issued)<4096,"permit cap")
        p=SlotPermit(slot,status,h,self.epoch,self.sources.epoch,query_sources.epoch)
        self._issued.append((p,query_sources,cue,context,operation));return status,p
    def current(self,p,query_sources,cue,context,operation):
        try:
            self._check()
            if type(p)is not SlotPermit or p.authority or p.execution_permitted:return False
            if not any(x is p and qr is query_sources and a is cue and b is context and op==operation for x,qr,a,b,op in self._issued):return False
            if (p.fact_epoch,p.fact_source_epoch,p.query_source_epoch)!=(self.epoch,self.sources.epoch,query_sources.epoch):return False
            status,slot,h=self._qualify(query_sources,cue,context,operation)
            return status=="QUALIFIED"and(slot,h)==(p.slot,p.evidence_digest)
        except (ValueError,RuntimeError):return False
    def release(self,p):
        self._check()
        self._issued=[x for x in self._issued if x[0]is not p]

@dataclass(frozen=True,eq=False)
class ClauseReceipt:
    ids:tuple
    q:torch.Tensor
    digest:str
@dataclass(frozen=True,eq=False)
class Proposal:
    cue:LiteralOccurrence
    context:LiteralOccurrence
    operation:str
    anchor64:torch.Tensor
    context_residual64:torch.Tensor
    slot_status:str
    slot_permit:SlotPermit|None
    qualification:str
    authority:bool=False
    execution_permitted:bool=False

class SourceScope:
    """One current independently declared query source, one calling owner/thread.
    The actual native caller must invoke capture_clause from the trusted
    compute_stimulus_vec64 hook and bind_selected ONLY at actual telemetry.
    Object identity here proves issued-object continuity, not arbitrary caller's
    claimed physical provenance. No native writes, no owner restoration claims.
    """
    def __init__(self,core,declaration,cue,context,query_registry,fact_registry,prompt_ids,byte_decoder,declared):
        _pins()
        req(type(declaration)is rp.QuerySource and type(declared)is dict and declared.get(declaration.source_id)is declaration,"independent source declaration")
        req(type(query_registry)is Registry and type(fact_registry)is FactSlotRegistry,"verified source registries")
        self._owner=weakref.ref(core);self._execution=_execution_identity();self._closed=False;self.declaration=declaration;self.declared=declared
        self.cue=cue;self.context=context;self.query_registry=query_registry;self.fact_registry=fact_registry
        self._clauses=[];self._proposals=[];self._selected=[];self.last_reason="not_issued";self.ids=tuple(prompt_ids);self._spans=None
        self._source_valid=self._current_source()
        if self._source_valid:
            self._spans=self._bind_bpe(core,byte_decoder)
    def _check(self,core):
        req(not self._closed and self._owner()is core and self._execution==_execution_identity(),"foreign/expired source proposal scope")
    def _current_source(self):
        d=self.declaration;a,b=self.cue,self.context
        if self.declared.get(d.source_id)is not d or d.source_status!="witnessed"or d.operation!="partner":return False
        if not _query_current(self.query_registry,a,b):return False
        for r,s,sc in ((a,d.cue,"person"),(b,d.context,"place")):
            if (r.scope,r.source_id,r.revision,r.raw,r.start,r.end,r.role,r.identity,r.source_class)!=(rp.SCOPE,d.source_id,d.revision,d.raw,s.start,s.end,s.role,s.literal,sc):return False
        return a.key==d.key
    def _bind_bpe(self,core,byte_decoder):
        req(self.ids and len(self.ids)<=1024 and all(token_ok(t)for t in self.ids),"actual prompt ids")
        req(tuple(core.encode_text(self.declaration.prompt))==self.ids,"actual canonical BPE source mismatch")
        pieces=[bytes(byte_decoder[c]for c in core._id_to_token_raw[t])for t in self.ids];whole=b"".join(pieces)
        req(whole==b" "+self.declaration.raw,"actual BPE reversibility")
        iv=[];p=0
        for t,b in zip(self.ids,pieces):iv.append((p,p+len(b),t));p+=len(b)
        out={}
        for r in (self.cue,self.context):
            a,b=r.start+1,r.end+1;hits=[i for i in iv if i[0]<b and i[1]>a]
            req(hits and whole[a:b].decode("utf8")==r.identity and all(x in b" \t\r\n"for x in whole[hits[0][0]:a]+whole[b:hits[-1][1]]),"exact literal BPE span")
            out[r.role]=tuple(i[2]for i in hits)
        return out
    def capture_clause(self,core,actual_ids,q):
        self._check(core);ids=tuple(actual_ids)
        req(len(self._clauses)<32 and len(ids)<=1024 and all(token_ok(t)for t in ids),"bounded actual clause source IDs")
        if not v64(q):self.last_reason="INVALID_CLAUSE_VECTOR";return None
        r=ClauseReceipt(ids,q,td(q));self._clauses.append(r);return r
    def _qualified_clause(self,r,q):
        if not any(x is r for x in self._clauses)or r.q is not q or not v64(q)or r.digest!=td(q):return False
        # Ordered subset of original actual source BPE (native content filtering
        # may drop words); require complete contiguous cue span in actual clause.
        i=0
        for t in r.ids:
            while i<len(self.ids)and self.ids[i]!=t:i+=1
            if i>=len(self.ids):return False
            i+=1
        cue=self._spans[self.cue.role]
        return any(r.ids[i:i+len(cue)]==cue for i in range(len(r.ids)-len(cue)+1))
    def propose(self,core,clause,q,qualification="source_only"):
        self._check(core);req(qualification in ("source_only","fact"),"explicit qualification")
        if not self._source_valid or not self._current_source():
            self.last_reason="NO_CURRENT_SOURCE";return None
        if not self._qualified_clause(clause,q):
            self.last_reason="NO_ACTUAL_CUE_CLAUSE";return None
        # This slot permit is never passed into address arithmetic.
        req(len(self._proposals)<32,"source proposal cap")
        if qualification=="fact":
            status,permit=self.fact_registry.qualify(self.query_registry,self.cue,self.context,self.declaration.operation)
            if permit is None:self.last_reason=status;return None
        else:status,permit="NOT_REQUESTED",None # source-only arm does not inspect any fact evidence
        def sensory(ids):
            values=[core.get_vec64(t)for t in ids]
            req(all(v64(v)for v in values),"actual source sensory vectors")
            x=torch.stack(values).sum(0);req(v64(x),"observed source sensory sum")
            return F.normalize(x,dim=0)
        try:
            basis=torch.from_numpy(legacy.role_projection()).to(q)
            role=rp.ROLES.index(self.cue.role)
            cue=sensory(self._spans[self.cue.role]);context=sensory(self._spans[self.context.role])
            ci=basis[:,:24].T@cue;cx=basis[:,:24].T@context;rq=basis[:,56:].T@F.normalize(q,dim=0)
            req(float(ci.norm())>1e-6 and float(cx.norm())>1e-6 and float(rq.norm())>1e-6,"degenerate actual source projection")
            anchor=torch.zeros_like(q);anchor[24*role:24*(role+1)]=F.normalize(ci,dim=0)
            res=torch.zeros_like(q);res[24*(1-role):24*(2-role)]=.9*F.normalize(cx,dim=0)
            res[48]=.3 # independently declared supported partner operation
            res[56:]=.1*F.normalize(rq,dim=0)
            res=F.normalize(res,dim=0)
            req(v64(anchor)and v64(res)and abs(float(torch.dot(anchor,res)))<1e-6,"orthogonal source axes")
        except Exception:
            if permit is not None:self.fact_registry.release(permit)
            raise
        p=Proposal(self.cue,self.context,self.declaration.operation,anchor,res,status,permit,qualification)
        self._proposals.append((p,clause,td(anchor),td(res),self.query_registry.epoch))
        self.last_reason="CANDIDATE_ONLY";return p
    def validate_current(self,core,p):
        try:
            self._check(core)
            hit=[x for x in self._proposals if x[0]is p]
            if len(hit)!=1 or not self._current_source()or p.authority or p.execution_permitted:return False
            _,c,ah,rh,ep=hit[0]
            if ep!=self.query_registry.epoch or not self._qualified_clause(c,c.q)or not v64(p.anchor64)or not v64(p.context_residual64)or td(p.anchor64)!=ah or td(p.context_residual64)!=rh:return False
            if p.cue is not self.cue or p.context is not self.context or p.operation!=self.declaration.operation:return False
            if p.qualification=="source_only":return p.slot_permit is None
            return p.qualification=="fact" and self.fact_registry.current(p.slot_permit,self.query_registry,self.cue,self.context,p.operation)
        except (RuntimeError,ValueError):return False
    def bind_selected(self,core,p,actual_selected):
        self._check(core);req(self.validate_current(core,p)and v64(actual_selected),"actual selected candidate unavailable")
        req(not self._selected,"one exact selected native object per source scope")
        self._selected.append((actual_selected,p,td(actual_selected)))
    def resolve_selected(self,core,actual_selected):
        try:self._check(core)
        except ValueError:return None
        hit=[(p,h)for x,p,h in self._selected if x is actual_selected]
        if len(hit)!=1 or not v64(actual_selected):return None
        p,h=hit[0]
        return p if td(actual_selected)==h and self.validate_current(core,p)else None
    def close(self):
        req(self._execution==_execution_identity(),"foreign source scope close")
        try:
            if not self._closed:
                for p,*_ in self._proposals:
                    if p.slot_permit is not None:self.fact_registry.release(p.slot_permit)
        finally:self._closed=True;self._clauses.clear();self._proposals.clear();self._selected.clear()

def mix_native(x,residual,mode):
    """Same fixed .125 angle in actual native Mesh tangent plane; OFF exact
    object, sham context-independent direction; neither changes magnitude.
    """
    req(mode in ("off","context","sham")and v64(x),"valid actual native Mesh mode")
    if mode=="off":return x,False
    req(v64(residual),"valid current source residual")
    n=x.norm();u=x/n;real=residual.detach()-torch.dot(residual,u)*u
    if float(real.norm())<=1e-6:return x,False # common support gate for real/sham
    real=F.normalize(real,dim=0)
    # Deterministic context-independent reference; common support/degeneracy
    # gate for context/sham, not a context-selected alternative direction.
    z=torch.zeros_like(u);z[int(u.abs().argmin())]=1
    z=z-torch.dot(z,u)*u
    if float(z.norm())<=1e-6:return x,False
    z=F.normalize(z,dim=0)
    if abs(float(torch.dot(z,real)))>=.999:return x,False
    t=z if mode=="sham"else real
    y=F.normalize(math.cos(ANGLE)*u+math.sin(ANGLE)*t,dim=0)*n
    req(v64(y)and abs(float(torch.dot(F.normalize(y,dim=0),u))-math.cos(ANGLE))<2e-6 and abs(float(y.norm()-n))<=2e-6*max(1.,float(n)),"matched actual angle/norm")
    return y,True
