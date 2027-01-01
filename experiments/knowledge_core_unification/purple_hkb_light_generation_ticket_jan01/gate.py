"""Exact unchanged privately audited *lightweight* generation ticket reuse for the local bank.

Actual target/guard/source Tape Issuers bind exact immutable roots, state,
map identities and private source tokens. Every publication and real source
transaction independently reconstructs all changed current inventories and all
active finite-output proofs; exact unchanged privately audited stamps may reuse their proof. Fast read uses only this exact in-process issued
identity; no external/resealed state adoption. Full proof audit callable.
"""
from dataclasses import dataclass,replace
from contextvars import ContextVar
from time import perf_counter
import numpy as np
import gc,sys
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP,WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import heap
from ..purple_hkb_packed_domains_jan01.domains import slot,slots,D
from ..purple_hkb_mixed_transfer_jan01.gate import check_independent
from ..purple_hkb_triple_route_jan01.gate import unpack,WHOLE,Gate as BaseGate
from .authority import Issuer
from .library import FastLibrary,reissue
from ..purple_hkb_local_pair_bank_jan01.gate import Gate as SlowGate,Handle,_issue_handle
from ..purple_hkb_local_pair_bank_jan01.model import decode,seal,certificate,collect,fit_proof,guard_proof,categorized,root,upper,MAX_SERIAL
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_direct_pair_compression_jan01.model import cat,axes_of
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..hkb.contract import encode
from hashlib import sha256

class ExactBase(BaseGate):
    """Same W23 algorithm/layout; source-issued Stamp points into metered
    source authority just like TapeGate pointer, not model numeric state.
    Count source-owner graph separately via W22 tape_memory; exclude only
    exact current source token identities from model heap to avoid double
    charging actual immutable receipt authority."""
    __slots__=()
    def size(self,state=None):
        skip={id(self.actual),id(self.independent),id(self.tape.token),id(self.guard.token)}|{id(t)for t in self.state.library.tapes}
        return heap(self,skip)if state is None else heap(self,skip|{id(self.state)})+heap(state,skip|{id(self.state)})
    def admit(self,parents=None,allow_split=True,force_layout=False,only=None,single_only=False,route_subset=None,work_cap=WORK_CAP,fit_mode=None,max_arity=3,proof_screen=True):
        t=perf_counter();parents=list(range(D))if parents is None else list(parents);old=self.state
        proposals,layouts,metrics=self.plan(parents,allow_split,force_layout,only,single_only,route_subset,work_cap,fit_mode,max_arity,proof_screen);pre={str(k):v[0]for k,v in proposals.items()}
        project,_=self._construct(old,proposals,parents,layouts,None,only);projected=self.size(project)
        if projected>BYTE_CAP:
            # Drop complete new parent proposals by target-only priority.
            # Do not turn an infeasible 2-leaf split into a post-hoc best leaf.
            order=sorted({leaf[0]for leaf in proposals},key=lambda i:(sum(v[2]["cal"]for k,v in proposals.items()if k[0]==i),-max(v[2]["cal_max"]for k,v in proposals.items()if k[0]==i),i))
            while proposals and self.size(project)>BYTE_CAP:
                i=order.pop(0);proposals={k:v for k,v in proposals.items()if k[0]!=i};project,_=self._construct(old,proposals,parents,layouts,None,only)
        require(self.size(project)<=BYTE_CAP,"base split gate cap")
        gd,_=self.guard.arrays(8);gx,gy=gd["validate"];require(len(gx)>=128 and not len(gd["fit"][0]),"independent guard floor")
        td,_=self.tape.arrays(8);require(not {tuple(x)for p in ("fit","validate")for x in td[p][0]}&{tuple(x)for x in gx},"guard cell overlap")
        new,gm=self._construct(old,proposals,parents,layouts,(gx,gy),only);joint=heap((old,new),{id(self),id(self.actual),id(self.independent),id(self.tape.token),id(self.guard.token)}|{id(t)for t in old.library.tapes})
        require(self.size(new)<=BYTE_CAP and joint<=2*BYTE_CAP,"split gate cap")
        self._publish(new)
        require(self.size()<=BYTE_CAP,"published split gate cap")
        return dict(preselected=pre,layouts={str(k):v for k,v in layouts.items()},guard=gm,active=[h.idx for h in new.handles if h is not None],projected=projected,heap=self.size(),joint_heap=joint,
                    fit_cal=metrics,work=sum(v.get("work",0)for m in metrics.values()for z in m.values()for v in z.values())+sum(v.get("work",0)for v in gm.values()),wall_ms=(perf_counter()-t)*1000)
class ClassicGate(SlowGate):
    __slots__=()
    def __init__(self,actual,independent,lib):
        self.base=ExactBase(actual,independent,lib);self._raw=None;self._issued=None;self._stamp=self.base.state;self._token=object()
    def size(self):return heap(self,{id(self.actual),id(self.independent),id(self.tape.token),id(self.guard.token)}|{id(t)for t in self.state.library.tapes})
    def projected(self,raw,joint=False):
        skip={id(self.actual),id(self.independent),id(self.tape.token),id(self.guard.token)}|{id(t)for t in self.state.library.tapes};shadow=object.__new__(type(self));shadow.base=self.base;shadow._raw=raw;shadow._issued=raw;shadow._stamp=self.base.state;shadow._token=self._token
        return heap((self,shadow),skip)if joint else heap(shadow,skip|{id(self)})

def changed_indices(old,current,force=False):
    require(len(current)==8 and (old is None or len(old)==8),'fixed source audit inventory')
    return tuple(i for i,s in enumerate(current)if force or old is None or s is not old[i])

# Ephemeral operation accounting, not retained model state or evidence cache.
_log=ContextVar('purple_local_fast_operation_log',default=None)
def _factory():
    permit=object();ticket_key=object();blocked=object()
    @dataclass(frozen=True,slots=True,init=False)
    class Snapshot:
        owner:object
        serials:bytes
        active:int
        _token:object
        def __init__(self,key,owner,serials,active,token):
            require(key is ticket_key,'consumer snapshot issued by owner only')
            for k,v in (('owner',owner),('serials',serials),('active',active),('_token',token)):object.__setattr__(self,k,v)
        def current(self,k):
            try:
                if not 0<=k<16 or not(self.active&(1<<k))or self._token is not self.owner._token:return False
                s=self.owner._checked();return bool(s is not None and s.active_at(k)and int(s.serial[k])==int.from_bytes(self.serials[2*k:2*k+2],'little'))
            except (ValueError,TypeError,AttributeError):return False
        def handle(self,k):return _issue_handle(self.owner,16+k,int.from_bytes(self.serials[2*k:2*k+2],'little'),self._token)if self.current(k)else None
        def __copy__(self):raise TypeError('issued snapshot cannot be copied')
        def __deepcopy__(self,memo):raise TypeError('issued snapshot cannot be copied')
        def __reduce__(self):raise TypeError('issued snapshot cannot be serialized')
    class Gate(SlowGate):
        __slots__=('_permit','_audit_stamps','__audit_issued','__model_issued')
        def __init__(self,actual,independent,lib):
            require(type(self)is Gate and type(actual)is Issuer and type(independent)is Issuer and actual.current()and independent.current()and type(lib)is FastLibrary and lib.intact()and all(type(t)is Issuer and t.current()for t in lib.tapes),'exact issued source owners/library required')
            self._permit=None;self._audit_stamps=None;self.__audit_issued=None;self.__model_issued=None;self.base=ExactBase(actual,independent,lib);self._raw=None;self._issued=None;self._stamp=self.base.state;self._token=object()
        def __copy__(self):raise TypeError('issued fast bank cannot be copied')
        def __deepcopy__(self,memo):raise TypeError('issued fast bank cannot be copied')
        def __reduce_ex__(self,protocol):raise TypeError('issued fast bank cannot be serialized')
        @property
        def _audit_issued(self):return self.__audit_issued
        def _issuers(self):return (self.actual,self.independent)+tuple(self.state.library.tapes)
        def _stamps(self):return tuple(v.ticket() for v in self._issuers())
        def _skip(self):
            # Current Stamp and ticket objects are already metered source
            # authority. The tuple holding 8 references IS counted; former
            # ticket bytes are counted as bounded transient separately.
            return {id(self.actual),id(self.independent),id(permit),*(id(t)for t in self.state.library.tapes),*(id(v.tape.token)for v in self._issuers()),*(id(t)for t in self._stamps()),*(id(t)for t in (self._audit_stamps or()))}
        def size(self):return heap(self,self._skip())
        def projected(self,raw,joint=False):
            skip=self._skip();shadow=object.__new__(type(self));shadow.base=self.base;shadow._raw=raw;shadow._issued=raw;shadow._stamp=self.base.state;shadow._token=self._token;shadow._permit=None;shadow._audit_stamps=self._audit_stamps;shadow.__audit_issued=self.__audit_issued;shadow.__model_issued=raw
            return heap((self,shadow),skip)if joint else heap(shadow,skip|{id(self)})
        def _model_identity(self):return getattr(self,"_Gate__model_issued",permit) is getattr(self,"_raw",None)
        def current(self):
            return type(self)is Gate and self._issued is not blocked and self._model_identity() and type(self.base)is ExactBase and super().current()and type(self.actual)is Issuer and self.actual.current()and type(self.independent)is Issuer and self.independent.current()and type(self.state.library)is FastLibrary and all(type(t)is Issuer and t.current()for t in self.state.library.tapes)
        def _checked(self):
            # Exact private raw identity, state Stamp, source Issuer identities
            # and immutable roots. External equal-content root replacement
            # fails issuer.current() even when bytes are identical.
            if not self.current()or self._raw is None or self._audit_stamps is None or self._audit_stamps is not self.__audit_issued or not all(a is b for a,b in zip(self._audit_stamps,self._stamps(),strict=True)):return None
            s=decode(self._raw);return s if self.state.library.current(s.fam)else None
        def _inventory(self,force=False,commit=True):
            require(self._permit is permit or not commit,'private source audit issuance required')
            lib=self.state.library;owners=self._issuers();require(all(type(v)is Issuer and v.current()for v in owners),'stale/unissued exact source authority audit')
            stamps=self._stamps();old=self._audit_stamps;require(old is self.__audit_issued,'external/resealed audit tuple prohibited');require(len(stamps)==8,'fixed bounded eight-source audit')
            t=perf_counter();records=[];changed=[];reused=[];required=set(changed_indices(old,stamps,force))
            for i,(v,s)in enumerate(zip(owners,stamps,strict=True)):
                if i not in required:records.append(dict(reused=True,owner=v.owner._owner.namespace));reused.append(i)
                else:
                    q=v.audit();require(v.current()and v.ticket() is s,'source changed during independent audit');records.append(dict(reused=False,owner=v.owner._owner.namespace,proof=q));changed.append(i)
            # Independently reverify actual reusable numeric prior on every
            # publication; changed prior conflicts cannot borrow a proof.
            numeric=[lib.audit_prior(i)if lib.current(i)else dict(stale=True)for i in range(lib.n)]
            require(all(v.current()and v.ticket() is s for v,s in zip(owners,stamps,strict=True)),'source audit generation changed')
            # Audit seals hold only bare generation tickets. Current ticket
            # memory is already in current source Stamp authority. Old tickets
            # have zero referents and are counted explicitly until replaced.
            require(all(type(s)is object and not gc.get_referents(s)for s in stamps) and (old is None or all(type(s)is object and not gc.get_referents(s)for s in old)),"non-lightweight ticket in exact audit")
            old_extra=0 if old is None else sum(sys.getsizeof(old[i])for i in changed if old[i] is not stamps[i])
            require(old_extra<=8*sys.getsizeof(object()),"bounded old ticket transient")
            if commit:self._audit_stamps=stamps;self.__audit_issued=stamps
            return dict(records=records,reconstructed=changed,reused=reused,numeric_prior=numeric,wall_ms=(perf_counter()-t)*1000,old_stamp_graph_extra=0,old_ticket_extra=old_extra,current_ticket_bytes=sum(sys.getsizeof(s)for s in stamps),retained_seal_heap=heap(stamps,{id(s)for s in stamps}))
        def bootstrap_audit(self):
            require(self.current()and self._raw is None and self._audit_stamps is None and self.__audit_issued is None,'fresh source audit bootstrap only')
            r,logs=self.__run(lambda:self._inventory(force=True,commit=True));require(len(r['reconstructed'])==8,'complete initial audit');return r
        def _model(self,raw):
            if raw is None:return dict(active=0,wall_ms=0.)
            t=perf_counter();s=decode(raw);lib=self.state.library
            require(lib.current(s.fam)and s.target==root(categorized(self.tape,s.axis))and s.guard==root(categorized(self.guard,s.axis))and s.cert==certificate(lib,s),'independent current category certificate mismatch')
            td,_=self.tape.arrays(8);gd,_=self.guard.arrays(8);check_independent(lib,self.tape,self.guard);require(not {tuple(z)for p in ('fit','validate')for z in td[p][0]}&{tuple(z)for z in gd['validate'][0]},'independent coordinates')
            records=[]
            for k in range(s.n()):
                if not s.active_at(k):continue
                data,meta=collect(lib,s,td,gd,k);require(data is not None,'independent category source span reconstruction');ok,p=fit_proof(lib,s,k,s.coefficients(k),data,meta);good,g=guard_proof(lib,s,k,s.coefficients(k),data,meta)
                require(ok and good and p['bound']<=upper(int(s.bounds[k])),'independent current category finite proof mismatch');records.append(dict(category=k,bound=p['bound'],guard_max=g['guard_max']))
            return dict(active=len(records),categories=records,wall_ms=(perf_counter()-t)*1000)
        def _block(self):
            self._raw=None;self._issued=blocked;self.__model_issued=blocked;self._token=object();self._audit_stamps=None;self.__audit_issued=None
        def _verified_audit(self,raw,force=False,commit=True):
            try:return dict(inventory=self._inventory(force,commit),model=self._model(raw))
            except Exception:
                # Independently detected source/model discrepancy permanently
                # retires fast trust even if prior identity checks still pass.
                self._block();raise
        def audit_full(self):
            require(self.current(),'no independently issued fast audit');return self._verified_audit(self._raw,force=True,commit=False)
        def _publish(self,raw):
            require(self._permit is permit,'external fast state adoption prohibited')
            # Full independent proof before publication. Retirement on error
            # is fail-closed and may skip rebuilding an already rejected raw.
            if raw is not None:
                m=self._verified_audit(raw);logs=_log.get();require(logs is not None,'private operation audit log');logs.append(m)
            SlowGate._publish(self,raw);self.__model_issued=raw
        def __run(self,fn):
            if self._audit_stamps is not self.__audit_issued:
                self._block();raise ValueError("externally resealed audit tuple cannot authorize operation")
            require(self._model_identity() and self._permit is None and self._issued is not blocked and self.__model_issued is not blocked,'nested or blocked fast publication prohibited');self._permit=permit;logs=[];tok=_log.set(logs)
            try:return fn(),logs
            finally:self._permit=None;_log.reset(tok)
        def initialize(self):
            v,logs=self.__run(lambda:SlowGate.initialize(self));return v
        def admit_initial(self,eps=5e-8,lp=True):
            require(self._audit_stamps is not None and all(a is b for a,b in zip(self._audit_stamps,self._stamps(),strict=True)),'complete current cold source audit required');v,logs=self.__run(lambda:SlowGate.admit_initial(self,eps,lp));v['independent_audits']=logs;return v
        def admit(self,k):
            v,logs=self.__run(lambda:SlowGate.admit(self,k));v['independent_audits']=logs;return v
        def transact(self,which,ops):
            require(self.current(),'stale audited local source');oldraw=self._raw;s=self._checked();require(oldraw is None or s is not None,'invalid old audited model');old_tokens=(self.actual.ticket(),self.independent.ticket());rollback=[self._stamp]
            if s is not None:ot=categorized(self.tape,s.axis);og=categorized(self.guard,s.axis)
            def run():
                affected,res=self.base.transact(which,ops)
                # Actual source CAS has succeeded. Exact old BaseState was
                # retained only for rollback check. Drop it before independent
                # full changed-source audit; the old seal stores bare tickets.
                rollback.clear();self._stamp=None
                require(not self.current()and self._checked()is None,"pending post-CAS model must not be readable")
                if s is None:
                    _log.get().append(self._verified_audit(None));self._stamp=self.base.state;return affected,[],res
                nt=categorized(self.tape,s.axis);ng=categorized(self.guard,s.axis);touch=[k for k in range(s.n())if ot[k]!=nt[k]or og[k]!=ng[k]]
                if not touch:
                    _log.get().append(self._verified_audit(self._raw));self._stamp=self.base.state;require(self._checked()is not None,'unchanged audited bank proof');return affected,[],res
                for k in touch:
                    s.active&=~(1<<k);s.escaped&=~(1<<k);s.patches.pop(k,None);s.bounds[k]=0;s.serial[k]=min(MAX_SERIAL,int(s.serial[k])+1)
                s.target=root(nt);s.guard=root(ng);raw=seal(self.state.library,s);require(self.projected(raw)<=BYTE_CAP,'local invalidation cap');self._publish(raw);require(self._checked()is not None,'local audited invalidation proof');return affected,touch,res
            try:r,logs=self.__run(run)
            except Exception:
                if self._issued is blocked or not self.actual.current() or not self.independent.current() or self.actual.ticket() is not old_tokens[0]or self.independent.ticket() is not old_tokens[1]or not rollback or self._stamp is not rollback[0]or self._raw is not oldraw:
                    self._block()
                raise
            a,t,result=r;return a,t,dict(source_result=result,independent_audits=logs,pending_not_readable=True)
        def invalidate_sources(self,audit_report=False):
            def run():
                r=SlowGate.invalidate_sources(self);_log.get().append(self._verified_audit(self._raw));return r
            v,logs=self.__run(run);return (v,logs)if audit_report else v
        def replace_prior(self,i,new,audit_report=False):
            def run():
                require(self._raw is None or decode(self._raw).fam!=i,'invalidate shared source dependency first');old=self.base.state;require(all(r[3]!=i for r in unpack(old.table,old.layout)),'invalidate dependent outside first');lib=reissue(old.library,i,new);check_independent(lib,self.tape,self.guard);require(all(lib.entry(j)==old.library.entry(j)for j in range(lib.n)if j!=i),'other prior entry changed');self.base._publish(replace(old,library=lib));self._stamp=self.base.state;_log.get().append(self._verified_audit(self._raw))
            v,logs=self.__run(run);return logs if audit_report else v
        def rebind_outside(self,indices,audit_report=False):
            def run():
                require(self.current()and all(i>=2 for i in indices),'outside reissue only')
                if indices:self.base.admit(sorted({i//2 for i in indices}),force_layout=True,only=indices)
                self._stamp=self.base.state;_log.get().append(self._verified_audit(self._raw));require(self._raw is None or self._checked()is not None,'outside proof changed')
            v,logs=self.__run(run);return logs if audit_report else v
        def snapshot(self):
            s=self._checked();require(s is not None,'no current issued local bank');return Snapshot(ticket_key,self,s.serial.astype('<u2').tobytes(),s.active,self._token)
        def row(self,idx):
            if idx<16:return self.base.row(idx)
            s=self._checked();k=idx-16;require(s is not None and s.active_at(k),'unissued category')
            # Only actual current category histories, no hidden cached rows.
            a,b=axes_of(s.axis);rows=[];counts=[];res=[];digests=[]
            for tape in (self.tape,self.guard):
                parts={'fit':[],'validate':[]};inventory=[]
                for c in leaves(tape.roots[0]):
                    if slot(c.cell)!=0 or c.cell[a]*SHAPE[b]+c.cell[b]!=k:continue
                    parts[c.part].append((c.cell,c.alphas[0]));inventory.append((c.cell,c.part,c.target,c.events,c.groups,c.alphas[0].hex(),c.receipt_proof.hex()))
                require(len(inventory)==len({v[0]for v in inventory}),'same-feature duplicate category')
                digests.append(sha256(encode(sorted(inventory))).digest());rows.append(parts)
            for part in (rows[0]['fit'],rows[0]['validate'],rows[1]['validate']):
                x=np.asarray([v[0]for v in part]);y=np.asarray([v[1]for v in part]);counts.append(len(x));res.append(float(np.max(abs(.5+design(self.state.library,s.fam,x)@s.coefficients(k)-y))))
            return (0,WHOLE,0,s.fam,*counts,res[1],res[2],digests[0],digests[1],s.cert,b'',9)
    return Gate,Snapshot
Gate,Snapshot=_factory()
