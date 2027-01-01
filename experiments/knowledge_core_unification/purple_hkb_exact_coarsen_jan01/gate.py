"""Exact shared-core interning and optional whole-operator proof.
Two leaf source/certification records survive; no evidence domain is merged.
The old local Gate remains independent and no runtime promotion is made.
"""
from dataclasses import dataclass,replace
from struct import Struct
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP,WORK_CAP
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_packed_domains_jan01.domains import D,slots,slot
from ..purple_hkb_mixed_transfer_jan01.gate import EPS,errors,operator,upper32,check_independent
from ..purple_hkb_mixed_transfer_jan01.library import reissue
from ..purple_hkb_triple_route_jan01.routes import WHOLE,mask_for,all_cells,support_report,pack_layout,unpack_layout
from ..purple_hkb_triple_route_jan01.scope import fit,certificate
from ..purple_hkb_triple_route_jan01.gate import Gate as Base,State as BaseState,Handle,MODES,UNKNOWN,ZERO,ROW as ORDINARY_ROW,proof,guard
META=Struct('<BBBBBBff32s32s32sB')
# High bit signals canonical earlier identical same-parent same-prior core.
# Low bit is unchanged proof mode, bits1..4 refer to prior row index.
REF=128

def pack(rows,whole=b''):
    out=[];seen={}
    for n,r in enumerate(rows):
        require(n<16 and r[13] in (0,1),'bounded proof rows')
        k=(r[0],r[3],r[12]);prev=seen.get(k);mode=r[13]
        if prev is not None:mode|=REF|(prev<<1)
        out.append(META.pack(*(r[:1]+r[2:7]+(upper32(r[7]),upper32(r[8]))+r[9:12]+(mode,))))
        if prev is None:out.append(r[12]);seen[k]=n
    if whole:whole_map(whole);out.extend((b'\xff',whole))
    return b''.join(out)

def _unpack(table,layout):
    values=unpack_layout(layout);rows=[];pos=0;seen={};tail=b''
    while pos<len(table):
        if table[pos]==255:
            tail=table[pos+1:];require(bool(tail),'noncanonical empty whole marker');whole_map(tail);pos=len(table);break
        require(len(rows)<16 and pos+META.size<=len(table),'partial or oversized proof row')
        t=META.unpack_from(table,pos);pos+=META.size;flag=t[-1];mode=flag&1
        require(not(flag&96),'noncanonical intern flag')
        if flag&REF:
            ref=(flag>>1)&15;require(ref<len(rows),'dangling/forward core reference')
            old=rows[ref];require(old[0]==t[0] and old[3]==t[2],'cross-parent or prior core reference')
            blob=old[12];require(seen[(t[0],t[2],blob)]==ref,'noncanonical reference chain')
        else:
            require(flag in (0,1) and pos+32<=len(table),'partial inline core')
            blob=table[pos:pos+32];pos+=32;require((t[0],t[2],blob)not in seen,'duplicate inline core not interned')
            seen[(t[0],t[2],blob)]=len(rows)
        require(t[0]<D,'invalid parent')
        rows.append((t[0],values[t[0]],*t[1:-1],blob,mode))
    require(tuple(sorted(rows,key=lambda r:r[0]*2+r[2]))==tuple(rows),'noncanonical leaf ordering')
    require(len({r[0]*2+r[2]for r in rows})==len(rows),'duplicate leaf')
    return tuple(rows),tail

def unpack(table,layout):return _unpack(table,layout)[0]
def whole_raw(state):
    # Extended prototype records retained for independent reproduction.
    return state.whole_proofs if hasattr(state,'whole_proofs')else _unpack(state.table,state.layout)[1]
def intern_stats(state):
    rows,tail=_unpack(state.table,state.layout);ordinary=len(rows)*ORDINARY_ROW.size;rowbytes=len(state.table)-(len(tail)+1 if tail else 0)
    return dict(rows=len(rows),ordinary_row_bytes=ordinary,interned_row_bytes=rowbytes,saved_row_bytes=ordinary-rowbytes,references=(ordinary-rowbytes)//32,whole_tail_bytes=(len(tail)+1 if tail else 0))

def whole_map(raw):
    require(len(raw)%33==0 and len(raw)<=D*33,'whole proof table shape')
    d={raw[i]:raw[i+1:i+33]for i in range(0,len(raw),33)}
    require(len(d)==len(raw)//33 and sorted(d)==list(raw[::33]) and all(i<D for i in d),'noncanonical whole proof table')
    return d

def whole_bytes(d):return b''.join(bytes([i])+d[i]for i in sorted(d))
def clear_parents(raw,parents):return whole_bytes({i:v for i,v in whole_map(raw).items()if i not in parents})
State=BaseState

def word_proof(lib,fam,i,blob,tape,g,rows):
    # Source evidence remains separate by original route/proof class.
    x=certificate(lib,fam,i,WHOLE,0,blob,tape,g,'scope')
    h=sha256(b'purple-exact-whole-v1'+x)
    for r in rows:
        h.update(bytes([r[2],r[3],r[13]]));h.update(r[9]+r[10]+r[11]+r[12])
    return h.digest()

class Gate(Base):
    __slots__=()
    def _publish(self,s):
        require(type(s)is State,'known packed intern state');super()._publish(s)
    def row(self,idx):
        return next((r for r in unpack(self.state.table,self.state.layout)if r[0]*2+r[2]==idx),None)
    def _construct(self,old,proposals,parents,layouts,guard_data=None,only=None):
        rows=[];hs=list(old.handles);layout=list(unpack_layout(old.layout));modes=bytearray(old.proof_modes)
        touched=set(i*2+v for i in parents for v in (0,1))if only is None else set(only)
        for r in unpack(old.table,old.layout):
            if r[0]*2+r[2]not in touched:rows.append(r)
        for z in touched:hs[z]=None
        for i,r in layouts.items():layout[i]=r
        metrics={}
        for leaf,(f,blob,m)in sorted(proposals.items()):
            i,route,v=leaf;idx=i*2+v;n=0;q=0.;ok=True;method=m['proof_mode'];modes[idx]=MODES.index(method)
            if guard_data is not None:
                gx,gy=guard_data;a=mask_for(gx,*leaf);n=int(a.sum());ok,q,gm=guard(old.library,f,*leaf,blob,gx[a],gy[a],method)
                metrics[str(idx)]=dict(prior=f,active=ok,guard=n,q=q,proof_mode=method,**support_report(gx[a],*leaf),**gm)
            if ok:
                require(max(m['fit'],m['cal'],n)<=255,'bounded leaf count')
                rows.append((*leaf,f,m['fit'],m['cal'],n,m['cal_max'],q or 0.,proof(self.tape,*leaf),(proof(self.guard,*leaf)if guard_data is not None else ZERO),(certificate(old.library,f,*leaf,blob,self.tape,self.guard,method)if guard_data is not None else ZERO),blob,MODES.index(method)))
                hs[idx]=Handle(self,idx)
        rows.sort(key=lambda r:r[0]*2+r[2])
        return State(old.library,pack(rows,clear_parents(whole_raw(old),{z//2 for z in touched})),pack_layout(layout),tuple(h for h in hs if h is not None),bytes(modes),old.target_token,old.guard_token),metrics
    def transact(self,which,ops):
        require(self.current()and which in ('target','guard'),'stale source authority')
        old=self.state;g=self.actual if which=='target'else self.independent;result=g.transact(ops);check_independent(old.library,self.tape,self.guard)
        rows=[];hs=list(old.handles);affected=[]
        for r in unpack(old.table,old.layout):
            if r[9]!=proof(self.tape,*r[:3])or r[10]!=proof(self.guard,*r[:3]):
                i=r[0]*2+r[2];affected.append(i);hs[i]=None
            else:rows.append(r)
        self._publish(replace(old,table=pack(rows,clear_parents(whole_raw(old),{z//2 for z in affected})),active_handles=tuple(h for h in hs if h is not None),target_token=self.tape.token,guard_token=self.guard.token))
        for i,h in enumerate(old.handles):
            if i not in affected and h is not None:require(self.state.handles[i]is h and h.current(),'unaffected leaf changed')
        return affected,result
    def invalidate_sources(self):
        old=self.state;rows=[];hs=list(old.handles);affected=[]
        for r in unpack(old.table,old.layout):
            if not old.library.current(r[3]):i=r[0]*2+r[2];affected.append(i);hs[i]=None
            else:rows.append(r)
        self._publish(replace(old,table=pack(rows,clear_parents(whole_raw(old),{z//2 for z in affected})),active_handles=tuple(h for h in hs if h is not None)));return affected
    def replace_prior(self,i,new):
        old=self.state;require(all(r[3]!=i for r in unpack(old.table,old.layout)),'invalidate affected prior first')
        lib=reissue(old.library,i,new);check_independent(lib,self.tape,self.guard)
        require(all(lib.entry(j)==old.library.entry(j)for j in range(lib.n)if j!=i),'other prior entry changed')
        self._publish(replace(old,library=lib))
    def independent_fit(self,fam,i,route,v,mode,blob=None):
        """Independent current fit and selection-cal rowspace, plus exact
        observed error of the proposed (not newly refitted) operator."""
        lib=self.state.library;d,_=self.tape.arrays(8);fx,fy=d['fit'];cx,cy=d['validate'];a=mask_for(fx,i,route,v);c=mask_for(cx,i,route,v)
        fresh,m=fit(lib,fam,i,route,v,fx[a],fy[a],cx[c],cy[c],mode)
        if fresh is None:return None,{**m,'proof_mode':mode}
        if blob is None:return fresh,{**m,'proof_mode':mode}
        fp=errors(operator(lib,fam,i,blob),fx[a],fy[a]);cp=errors(operator(lib,fam,i,blob),cx[c],cy[c])
        good=bool(np.all(np.isfinite(fp)) and np.all(np.isfinite(cp)) and fp.max()<=EPS and cp.max()<=EPS)
        diag={**m,'proof_mode':mode,'shared_fit_max':float(fp.max()),'shared_cal_max':float(cp.max()),'work':m.get('work',0)+4*int(a.sum()+c.sum())}
        if good:diag['cal_max']=float(cp.max())
        return blob if good else None,diag
    def shared_admit(self,idx):
        """Propose exact current sibling core for inactive changed child only.
        Never rewrite an existing active law or fall back to another model."""
        t=perf_counter();old=self.state;i,v=divmod(idx,2);route=self.layout(i)
        def done(accepted,reason,**k):return dict(accepted=accepted,reason=reason,wall_ms=(perf_counter()-t)*1000,**k)
        if not self.current()or route==WHOLE:return done(False,'no current split')
        if old.at(idx)is not None:return done(False,'active leaf cannot be rewritten by sharing')
        sibling=old.at(i*2+1-v)
        if sibling is None or not sibling.current():return done(False,'no current sibling source capability')
        prior=self.row(sibling.idx);fam=prior[3];blob=prior[12]
        pm=old.proof_modes[idx]
        if pm==UNKNOWN:return done(False,'unissued child proof class cannot be guessed')
        mode=MODES[pm];check_independent(old.library,self.tape,self.guard)
        val,m=self.independent_fit(fam,i,route,v,mode,blob)
        if val is None:return done(False,'shared source proposal not independently fit/cal qualified',fit_cal=m)
        proposal={(i,route,v):(fam,blob,m)};project,_=self._construct(old,proposal,[i],{i:route},None,[idx]);projected=self.size(project)
        if projected>BYTE_CAP:return done(False,'prospective shared model cap',fit_cal=m,projected=projected)
        gd,_=self.guard.arrays(8);gx,gy=gd['validate'];td,_=self.tape.arrays(8)
        require(len(gx)>=128 and not len(gd['fit'][0])and not {tuple(x)for p in ('fit','validate')for x in td[p][0]}&{tuple(x)for x in gx},'independent guard floor/overlap')
        new,gm=self._construct(old,proposal,[i],{i:route},(gx,gy),[idx])
        if new.at(idx)is None:return done(False,'independent guard refuses shared proposal',fit_cal=m,guard=gm,projected=projected)
        joint=heap((old,new),{id(self),id(self.actual),id(self.independent)}|{id(t)for t in old.library.tapes})
        if self.size(new)>BYTE_CAP or joint>2*BYTE_CAP:return done(False,'shared model cap',fit_cal=m,guard=gm,projected=projected,joint=joint)
        self._publish(new)
        require(self.state.at(sibling.idx)is sibling and sibling.current(),'shared proposal replaced sibling proof')
        require(self.row(idx)[12]==prior[12] and self.state.at(idx).current(),'shared issued bytes')
        return done(True,'independently qualified exact sibling proposal',fit_cal=m,guard=gm,projected=projected,heap=self.size(),joint=joint,**intern_stats(new))
    def whole_current(self,i):
        if not self.current():return False
        p=whole_map(whole_raw(self.state)).get(i)
        if p is None:return False
        hs=[self.state.at(i*2+v)for v in (0,1)]
        if any(h is None or not h.current()for h in hs):return False
        rs=[self.row(h.idx)for h in hs];a,b=rs
        if a[3]!=b[3]:return False
        if a[12]!=b[12]:
            x=all_cells(i,WHOLE,0);prev=self.predictions(x);candidate=operator(self.state.library,a[3],i,a[12]).predict(x)
            if prev.astype('<f8').tobytes()!=candidate.astype('<f8').tobytes():return False
        return p==word_proof(self.state.library,a[3],i,a[12],self.tape,self.guard,rs)
    def whole_values(self,i,x):
        """Explicit whole-proof API. No fallback to old/local capabilities."""
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if not self.whole_current(i):return out
        r=self.row(i*2);m=slots(x)==i
        if m.any():out[m]=operator(self.state.library,r[3],i,r[12]).predict(x[m])
        return out
    def whole_alpha(self,cell):return float(self.whole_values(slot(cell),np.asarray([cell]))[0])
    def coarsen(self,i):
        """Coarsen operator, not evidence. Keep both proof classes and
        independently validate entire parent. No EPS-based merge."""
        t=perf_counter();old=self.state
        def done(accepted,reason,**k):return dict(accepted=accepted,reason=reason,wall_ms=(perf_counter()-t)*1000,**k)
        if not self.current()or self.layout(i)==WHOLE:return done(False,'no current split')
        hs=[old.at(i*2+v)for v in (0,1)]
        if any(h is None or not h.current()for h in hs):return done(False,'both current leaf proofs required')
        rows=[self.row(h.idx)for h in hs];a,b=rows
        if a[3]!=b[3]:return done(False,'different source prior')
        fam=a[3];blob=a[12];x=all_cells(i,WHOLE,0);prev=self.predictions(x);candidate=operator(old.library,fam,i,blob).predict(x)
        exact=prev.astype('<f8').tobytes()==candidate.astype('<f8').tobytes()
        diag=dict(exact=exact,same_blob=blob==b[12],cells=len(x),changed=int(np.sum(prev.view(np.uint64)!=candidate.view(np.uint64))),max_delta=float(np.max(np.abs(prev-candidate))),modes=[self.proof_mode(h)for h in hs])
        fresh,fm=self.independent_fit(fam,i,WHOLE,0,'scope')
        if fresh is not None:
            newpred=operator(old.library,fam,i,fresh).predict(x);diag.update(whole_refit_changed=int(np.sum(prev.view(np.uint64)!=newpred.view(np.uint64))),whole_refit_max_delta=float(np.max(np.abs(prev-newpred))))
        if not exact:return done(False,'existing categorical outputs not bit-identical; retain exact leaves',fit_cal=fm,**diag)
        val,fitm=self.independent_fit(fam,i,WHOLE,0,'scope',blob)
        if val is None:return done(False,'whole fit/cal independent proof refused',fit_cal=fitm,**diag)
        gd,_=self.guard.arrays(8);gx,gy=gd['validate'];g=mask_for(gx,i,WHOLE,0)
        ok,q,gm=guard(old.library,fam,i,WHOLE,0,blob,gx[g],gy[g],'scope')
        if not ok:return done(False,'whole guard independently refused',fit_cal=fitm,guard=gm,**diag)
        w=whole_map(whole_raw(old));w[i]=word_proof(old.library,fam,i,blob,self.tape,self.guard,rows)
        new=replace(old,table=pack(unpack(old.table,old.layout),whole_bytes(w)));joint=heap((old,new),{id(self),id(self.actual),id(self.independent)}|{id(t)for t in old.library.tapes})
        if self.size(new)>BYTE_CAP or joint>2*BYTE_CAP:return done(False,'whole proof model cap; retain interned leaves',projected=self.size(new),joint=joint,fit_cal=fitm,guard=gm,**diag)
        self._publish(new);require(all(new.at(h.idx)is h and h.current()for h in hs)and self.whole_current(i),'whole proof failed publication')
        require(self.predictions(x).astype('<f8').tobytes()==prev.astype('<f8').tobytes(),'whole proof changed existing categorical output')
        return done(True,'whole operator exact; original leaf evidence remains current',fit_cal=fitm,guard=gm,heap=self.size(),joint=joint,whole_proof_bytes=len(whole_raw(new)),**diag)
