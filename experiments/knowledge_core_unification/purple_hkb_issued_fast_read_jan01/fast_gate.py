"""Packed active-leaf split gate. Only candidate fit/cal selects a split.
No incompatible law averaging; independent guard can only refuse.
Actual target/guard/source receipt proof; inactive leaves have no model.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import Struct
from time import perf_counter
import math
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX,BYTE_CAP,WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import ALL,SHAPE,heap
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,D,OWN,slot,slots
from ..purple_hkb_mixed_transfer_jan01.gate import EPS,DELTA,errors,operator,upper32,check_independent
from .library import FastLibrary,reissue
from .authority import Issuer,Stamp
from ..purple_hkb_boolean_route_jan01.routes import CANDIDATES,SINGLE_CODES,PAIR_CODES,WHOLE,valid_route,arity,decode,side,mask_for,all_cells,domain_levels,full_support,support_report
# Sparse active rows: categorical 22-bit route, side, prior, counts,
# conservative bounds, exact target/guard/operator digests and core bytes.
MODES=("strict","scope");UNKNOWN=255
ROW=Struct("<BIBBBBBff32s32s32s32sB");LAYOUT=Struct("<I");ZERO=bytes(32)
def proof(tape,i,r,v):
    rows=[(c.cell,c.part,c.alphas[0].hex(),c.receipt_proof.hex())for c in leaves(tape.roots[0])if slot(c.cell)==i and side(c.cell,r)==v]
    return sha256(encode(sorted(rows))).digest()
def single_pass(tape,state):
    """Same canonical SHA256 leaf receipt digest, one actual feature scan."""
    rows=tuple(unpack(state.table));buckets={(r[0],r[1],r[2]):[]for r in rows};visits=0
    layouts={r[0]:r[1]for r in rows}
    for c in leaves(tape.roots[0]):
        visits+=1;i=slot(c.cell);route=layouts.get(i)
        if route is None:continue
        k=(i,route,side(c.cell,route))
        if k in buckets:buckets[k].append((c.cell,c.part,c.alphas[0].hex(),c.receipt_proof.hex()))
    return {k:sha256(encode(sorted(v))).digest()for k,v in buckets.items()},visits
def pack(rows):return b"".join(ROW.pack(*(r[:7]+(upper32(r[7]),upper32(r[8]))+r[9:]))for r in rows)
def unpack(table):return tuple(ROW.iter_unpack(table))
def key(r):return r[:3]
from ..purple_hkb_scope_identifiability_jan01.scope import fit,certificate,certify_rows,design,structural_upper
def guard(lib,fam,i,route,v,blob,x,y,mode):
    if len(x)<12 or not full_support(x,i,route,v):return False,None,dict(reason="insufficient guard support",work=0)
    meta={}
    if mode=="scope":
        cells=all_cells(i,route,v);D=design(lib,fam,cells);G=design(lib,fam,x);basis,m=certify_rows(D,G,structural_upper(lib,fam,cells))
        meta=dict(guard_span=m,work=int(48*(len(cells)+len(x))))
        if basis is None:return False,None,{**meta,"reason":"insufficient independent guard scope span"}
    e=errors(operator(lib,fam,i,blob),x,y);rank=int(math.ceil((len(e)+1)*(1-DELTA)));q=float(np.sort(e)[rank-1])if 0<rank<=len(e)else float("inf")
    worst=float(e.max())
    return bool(np.all(np.isfinite(e))and q<=EPS and worst<=EPS),max(q,worst) if np.isfinite(worst) and np.isfinite(q)else None,meta
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    idx:int # packed stable leaf slot parent*2+side
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class State:
    library:object
    table:bytes
    layout:bytes # 4 bytes/parent, inactive layouts explicitly persist
    active_handles:tuple # sparse, no inactive slots or old model references
    proof_modes:bytes # 2 slots/parent; preserve prior proof contract across invalidation
    def at(self,idx):
        return next((h for h in self.active_handles if h.idx==idx),None)
    @property
    def handles(self):
        # Transient diagnostic indexed view, never retained by the gate.
        return tuple(self.at(i)for i in range(2*D))
    target_token:object
    guard_token:object
def _factory():
    def publish(g,s):
        # Lexically private trusted issuance, not an external State adoption
        # API. Check immutable metadata and source identities on every transition.
        require(type(s)is State and type(s.library)is FastLibrary and s.library.intact()
                and type(g.actual)is Issuer and type(g.independent)is Issuer and g.actual.current()and g.independent.current()
                and type(s.target_token)is Stamp and type(s.guard_token)is Stamp and s.target_token.issuer is g.actual and s.guard_token.issuer is g.independent
                and s.target_token is g.tape.token and s.guard_token is g.guard.token,
                "invalid internal source capability issuance")
        require(type(s.table)is bytes and type(s.layout)is bytes and type(s.proof_modes)is bytes and len(s.layout)==4*D and len(s.proof_modes)==2*D,
                "invalid immutable issued layout")
        rows=unpack(s.table);ids=[]
        for r in rows:
            i=r[0]*2+r[2];h=s.at(i);ids.append(i)
            require(h is not None and type(h)is Handle and h.owner is g and h.idx==i and s.proof_modes[i]==r[13] and LAYOUT.unpack_from(s.layout,4*r[0])[0]==r[1],
                    "invalid internal issued handle metadata")
        require(len(ids)==len(set(ids))==len(s.active_handles),"duplicate or missing active handle")
        g.state=s;g._Gate__issued=s
    class Gate:
        __slots__=("actual","independent","state","__issued","_mode")
        def __init__(self,actual,independent,lib,mode="scope"):
            require(mode in MODES,"known observability arm");self._mode=mode
            self.actual=actual;self.independent=independent
            require(type(actual)is Issuer and type(independent)is Issuer and actual.current()and independent.current()and type(lib)is FastLibrary and lib.intact(),"independently issued source capability only")
            check_independent(lib,actual.tape,independent.tape)
            publish(self,State(lib,b"",LAYOUT.pack(WHOLE)*D,(),bytes([UNKNOWN])*(2*D),actual.tape.token,independent.tape.token))
        def __copy__(self):raise TypeError("issued Gate cannot be copied")
        def __deepcopy__(self,memo):raise TypeError("issued Gate cannot be copied")
        def __reduce_ex__(self,protocol):raise TypeError("issued Gate cannot be serialized")
        @property
        def mode(self):return self._mode
        @property
        def tape(self):return self.actual.tape
        @property
        def guard(self):return self.independent.tape
        def current(self):
            s=self.state
            return bool(s is self.__issued and type(self.actual)is Issuer and type(self.independent)is Issuer
                and s.target_token.issuer is self.actual and s.guard_token.issuer is self.independent
                and self.actual.current()and self.independent.current()
                and s.target_token is self.tape.token and s.guard_token is self.guard.token and type(s.library)is FastLibrary and s.library.intact())
        def size(self,state=None):
            skip={id(self.actual),id(self.independent),id(self.tape.token),id(self.guard.token)}|{id(t)for t in self.state.library.tapes}
            return heap(self,skip)if state is None else heap(self,skip|{id(self.state)})+heap(state,skip|{id(self)})
        def layout(self,i):return LAYOUT.unpack_from(self.state.layout,4*i)[0]
        def row(self,idx):
            for r in unpack(self.state.table):
                if r[0]*2+r[2]==idx:return r
            return None
        def locate(self,cell):
            i=slot(cell);return self.state.at(i*2+side(cell,self.layout(i)))
        def handle_current(self,h):
            if not self.current()or type(h)is not Handle or h.owner is not self or self.state.at(h.idx)is not h:return False
            r=self.row(h.idx)
            return bool(r is not None and self.state.proof_modes[h.idx]==r[13] and self.state.library.current(r[3]))
        def proof_mode(self,h):
            return MODES[self.row(h.idx)[13]] if h is not None and h.current()else None
        def alpha(self,cell):
            h=self.locate(cell)
            if h is None or not h.current():return float("nan")
            r=self.row(h.idx);return float(operator(self.state.library,r[3],r[0],r[12]).predict(np.asarray([cell]))[0])
        def leaf_values(self,h,x):
            x=np.asarray(x);out=np.full(len(x),np.nan)
            if h is None or not h.current():return out
            r=self.row(h.idx);m=mask_for(x,*r[:3])
            if m.any():out[m]=operator(self.state.library,r[3],r[0],r[12]).predict(x[m])
            return out
        def predictions(self,x):
            x=np.asarray(x);out=np.full(len(x),np.nan)
            for h in self.state.active_handles:
                v=self.leaf_values(h,x);m=np.isfinite(v);out[m]=v[m]
            return out
        def plan(self,parents=None,allow_split=True,force_layout=False,only=None,single_only=False,route_subset=None,work_cap=WORK_CAP,fit_mode=None):
            require(self.current(),"stale target evidence");check_independent(self.state.library,self.tape,self.guard)
            data,_=self.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
            require(len(fx)>=64 and len(cx)>=128,"target fit/cal floor")
            parents=list(range(D))if parents is None else list(parents);lib=self.state.library;proposals={};metrics={};layouts={};work=0;require(0<=work_cap<=WORK_CAP,"bounded fit budget");require(fit_mode is None or fit_mode in MODES,"explicit leaf proof contract")
            for i in parents:
                mm={};valid=[];partial={}
                routes=tuple(route_subset)if route_subset is not None else SINGLE_CODES if single_only else CANDIDATES
                require(all(valid_route(r)for r in routes),"bounded categorical route")
                cand=(self.layout(i),)if force_layout else (WHOLE,)+tuple(r for r in routes if allow_split and len(all_cells(i,r,0))and len(all_cells(i,r,1)))
                for route in cand:
                    parts=(0,)if route==WHOLE else (0,1);choices=[];detail={}
                    for v in parts:
                        a=mask_for(fx,i,route,v);b=mask_for(cx,i,route,v);opts=[]
                        prev=self.state.proof_modes[i*2+v]
                        method=fit_mode if fit_mode is not None else MODES[prev]if force_layout and prev!=UNKNOWN else self.mode
                        require(not(prev==MODES.index("scope")and method!="scope"),"scope proof downgrade prohibited")
                        for f in range(lib.n):
                            estimated=int(a.sum())*16+(48*(2*len(all_cells(i,route,v))+int(a.sum())+int(b.sum()))if method=="scope"else 0)
                            if work+estimated>work_cap:
                                fm=dict(ok=False,reason="work cap");blob=None
                            else:
                                blob,fm=fit(lib,f,i,route,v,fx[a],fy[a],cx[b],cy[b],method);work+=fm.get("work",0)
                            fm["proof_mode"]=method;detail[f"{v}:{f}"]=fm
                            if blob is not None:opts.append((fm["cal_max"],f,blob,fm))
                        if opts:
                            _,f,blob,fm=min(opts,key=lambda x:x[:2]);choices.append((v,f,blob,fm))
                    mm[str(route)]=detail;partial[route]=choices
                    if len(choices)==len(parts) and (route==WHOLE or len({v[1]for v in choices})==2):
                        # Prefer simpler routing before numerical tie-break.
                        valid.append((arity(route),max(v[3]["cal_max"]for v in choices),route,choices))
                        if route==WHOLE:break
                if valid:
                    _,_,route,cs=min(valid,key=lambda x:x[:3]);proposals.update({(i,route,v):(f,blob,fm)for v,f,blob,fm in cs});layouts[i]=route
                elif force_layout:
                    route=self.layout(i)
                    for v,f,blob,fm in partial[route]:
                        if only is None or i*2+v in only:proposals[(i,route,v)]=(f,blob,fm)
                    layouts[i]=route
                metrics[str(i)]=mm
            if only is not None:
                proposals={k:v for k,v in proposals.items()if k[0]*2+k[2]in only}
            return proposals,layouts,metrics
        def _construct(self,old,proposals,parents,layouts,guard_data=None,only=None):
            rows=[];hs=list(old.handles);layout=bytearray(old.layout);modes=bytearray(old.proof_modes)
            touched=set(i*2+v for i in parents for v in (0,1))if only is None else set(only)
            for r in unpack(old.table):
                if r[0]*2+r[2]not in touched:rows.append(r)
            for z in touched:hs[z]=None
            for i,route in layouts.items():layout[4*i:4*i+4]=LAYOUT.pack(route)
            metrics={}
            for leaf,(f,blob,m)in sorted(proposals.items()):
                i,route,v=leaf;idx=i*2+v;n=0;q=0.;ok=True;method=m["proof_mode"];modes[idx]=MODES.index(method)
                if guard_data is not None:
                    gx,gy=guard_data;g=mask_for(gx,*leaf);n=int(g.sum());ok,q,gm=guard(old.library,f,*leaf,blob,gx[g],gy[g],method)
                    metrics[str(idx)]=dict(prior=f,active=ok,guard=n,q=q,proof_mode=method,**support_report(gx[g],*leaf),**gm)
                if ok:
                    require(max(m["fit"],m["cal"],n)<=255,"bounded leaf count")
                    rows.append((*leaf,f,m["fit"],m["cal"],n,m["cal_max"],q or 0.,proof(self.tape,*leaf),(proof(self.guard,*leaf)if guard_data is not None else ZERO),(certificate(old.library,f,*leaf,blob,self.tape,self.guard,method)if guard_data is not None else ZERO),blob,MODES.index(method)))
                    hs[idx]=Handle(self,idx)
            rows.sort(key=lambda r:r[0]*2+r[2])
            return State(old.library,pack(rows),bytes(layout),tuple(h for h in hs if h is not None),bytes(modes),old.target_token,old.guard_token),metrics
        def admit(self,parents=None,allow_split=True,force_layout=False,only=None,single_only=False,route_subset=None,work_cap=WORK_CAP,fit_mode=None):
            t=perf_counter();parents=list(range(D))if parents is None else list(parents);old=self.state
            proposals,layouts,metrics=self.plan(parents,allow_split,force_layout,only,single_only,route_subset,work_cap,fit_mode);pre={str(k):v[0]for k,v in proposals.items()}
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
            publish(self,new)
            require(self.size()<=BYTE_CAP,"published split gate cap")
            return dict(preselected=pre,layouts={str(k):v for k,v in layouts.items()},guard=gm,active=[h.idx for h in new.handles if h is not None],projected=projected,heap=self.size(),joint_heap=joint,
                        fit_cal=metrics,work=sum(v.get("work",0)for m in metrics.values()for z in m.values()for v in z.values())+sum(v.get("work",0)for v in gm.values()),wall_ms=(perf_counter()-t)*1000)
        def transact(self,which,ops):
            require(self.current()and which in ("target","guard"),"stale source authority")
            old=self.state;g=self.actual if which=="target"else self.independent
            result=g.transact(ops);check_independent(old.library,self.tape,self.guard)
            require(self.independent.current()and self.actual.current()and
                    (self.guard.token is old.guard_token if which=="target"else self.tape.token is old.target_token),
                    "other source authority unexpectedly changed")
            t=perf_counter();stamps,n=single_pass(g.tape,old);rows=[];hs=list(old.handles);affected=[];col=9 if which=="target"else 10
            for r in unpack(old.table):
                if r[col]!=stamps[r[:3]]:
                    i=r[0]*2+r[2];affected.append(i);hs[i]=None
                else:rows.append(r)
            proof_ms=(perf_counter()-t)*1000
            publish(self,replace(old,table=pack(rows),active_handles=tuple(h for h in hs if h is not None),target_token=self.tape.token,guard_token=self.guard.token))
            for i,h in enumerate(old.handles):
                if i not in affected and h is not None:require(self.state.handles[i]is h and h.current(),"unaffected leaf changed")
            return affected,{**result,"receipt_proof_scan_rows":n,"receipt_proof_ms":proof_ms}
        def invalidate_sources(self):
            old=self.state;rows=[];hs=list(old.handles);affected=[]
            for r in unpack(old.table):
                if not old.library.current(r[3]):
                    i=r[0]*2+r[2];affected.append(i);hs[i]=None
                else:rows.append(r)
            publish(self,replace(old,table=pack(rows),active_handles=tuple(h for h in hs if h is not None)))
            return affected
        def replace_prior(self,i,new):
            old=self.state;require(all(r[3]!=i for r in unpack(old.table)),"invalidate affected prior first")
            lib=reissue(old.library,i,new);check_independent(lib,self.tape,self.guard)
            require(all(lib.entry(j)==old.library.entry(j)for j in range(lib.n)if j!=i),"other prior entry changed")
            publish(self,replace(old,library=lib))
        def audit_full(self):
            require(self.current(),"external/resealed/stale model cannot be audited as issued")
            t=perf_counter();sources=[self.actual.audit(),self.independent.audit()]+[a.audit()for a in self.state.library.tapes]
            priors=[self.state.library.audit_prior(i)for i in range(self.state.library.n)]
            data,_=self.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];gd,_=self.guard.arrays(8);gx,gy=gd["validate"]
            check_independent(self.state.library,self.tape,self.guard)
            audited=[]
            for r in unpack(self.state.table):
                leaf=r[:3];f=r[3];mode=MODES[r[13]];h=self.state.at(r[0]*2+r[2])
                require(h is not None and h.current(),"unissued leaf")
                require(r[9]==proof(self.tape,*leaf)and r[10]==proof(self.guard,*leaf),"full leaf source proof mismatch")
                require(r[11]==certificate(self.state.library,f,*leaf,r[12],self.tape,self.guard,mode),"full operator/span certificate mismatch")
                a=mask_for(fx,*leaf);b=mask_for(cx,*leaf);g=mask_for(gx,*leaf)
                blob,m=fit(self.state.library,f,*leaf,fx[a],fy[a],cx[b],cy[b],mode)
                require(blob==r[12] and m["ok"] and m["fit"]==r[4] and m["cal"]==r[5] and m["cal_max"]<=r[7],"independent target coefficient/admission mismatch")
                ok,q,gm=guard(self.state.library,f,*leaf,blob,gx[g],gy[g],mode)
                require(ok and int(g.sum())==r[6] and q<=r[8],"independent guard admission mismatch")
                audited.append(dict(idx=h.idx,mode=mode,fit=m,guard=gm))
            return dict(wall_ms=(perf_counter()-t)*1000,sources=sources,prior_reconstruction=priors,leaves=audited)
        def cold_rebuild(self):
            # Only from an already-issued live policy; no external State/hints
            # can become a fast capability. Reconstruct actual source evidence,
            # then independently fit and guard every previously active leaf.
            require(self.current()and all(h.current()for h in self.state.active_handles),"external/resealed/stale rebuild")
            t=perf_counter();source_audit=[self.actual.audit(),self.independent.audit()]+[a.audit()for a in self.state.library.tapes]
            priors=[self.state.library.audit_prior(i)for i in range(self.state.library.n)]
            new=Gate(self.actual,self.independent,self.state.library,self.mode)
            empty=replace(new.state,layout=self.state.layout,proof_modes=self.state.proof_modes)
            publish(new,empty)
            indices=[h.idx for h in self.state.active_handles]
            result=new.admit(sorted({i//2 for i in indices}),force_layout=True,only=indices)
            require([h.idx for h in new.state.active_handles]==indices,"cold independent rebuild did not qualify same leaves")
            # No model bytes/handle objects copied; compare independently rebuilt.
            np.testing.assert_array_equal(new.predictions(ALL),self.predictions(ALL))
            require(all(new.state.at(i)is not self.state.at(i)for i in indices),"cold rebuild copied handles")
            return new,dict(source_audit=source_audit,prior_reconstruction=priors,admission=result,wall_ms=(perf_counter()-t)*1000,exact_outputs=True)
    return Gate
Gate=_factory()
