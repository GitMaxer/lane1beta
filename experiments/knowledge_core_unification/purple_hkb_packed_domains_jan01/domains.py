"""Detached domain-local capability gate sharing one packed TT base.
Eight fixed phase-half × context domains. No retained old Law or Spec per slot.
Source mutation must pass the wrapper; bypass fails closed for all handles.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import Struct
from time import perf_counter
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_fast_tape_jan01.tape import leaves
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX,BYTE_CAP,WORK_CAP,select
from ..purple_hkb_patch_bank_jan01.bank import Bank,ALL,SHAPE,fit_edit,Edit,heap,levels
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_long_lifecycle_jan01.policy import repack
from .packed import PackedBank,MAX_EDITS
D=8;WIRE=Struct("<IBHHdd32s32s")
DOMAINS=tuple(Block(((0,(2*p,2*p+1)),(1,(c,))))for p in range(2)for c in range(4))
OWN=(ALL[:,0]//2)*4+ALL[:,1]
ZERO=bytes(32)
def slot(cell):return int(cell[0]//2*4+cell[1])
def slots(x):return x[:,0]//2*4+x[:,1]
def stamps(tape):
    rows=[[]for _ in range(D)]
    for c in leaves(tape.roots[0]):
        rows[slot(c.cell)].append((c.cell,c.part,c.alphas[0].hex(),c.receipt_proof.hex()))
    return tuple(sha256(encode(sorted(v))).digest()for v in rows)
def operator(model,i):
    v=np.asarray(model.predict(ALL[OWN==i]),dtype="<f8")
    # Canonical refusal NaN, preserve every finite FP64 exact bit.
    v[np.isnan(v)]=np.nan
    return sha256(v.tobytes()).digest()
def row_at(table,i):return WIRE.unpack_from(table,i*WIRE.size)
def bytes_table(rows):return b"".join(WIRE.pack(*r)for r in rows)
def assess(model,data,i):
    fx,fy=data["fit"];cx,cy=data["validate"];fm=slots(fx)==i;cm=slots(cx)==i
    x=fx[fm];z=cx[cm];pred=model.predict(z);valid=np.isfinite(pred)&(pred>=0)&(pred<=1)
    e=np.abs(pred[valid]-cy[cm][valid]);mae=float(e.mean())if len(e)else float("inf");worst=float(e.max())if len(e)else float("inf")
    full=bool(len(x)and all(set(map(int,np.unique(x[:,k])))==set(v)for k,v in enumerate(DOMAINS[i].levels())))
    ok=bool(len(x)>=24 and len(z)>=12 and full and valid.all() and mae<=CAL_MAE and worst<=CAL_MAX)
    return dict(ok=ok,fit=len(x),cal=len(z),support=full,mae=mae if np.isfinite(mae)else None,max=worst if np.isfinite(worst)else None)
@dataclass(frozen=True,slots=True)
class Handle:
    owner:object
    i:int
    serial:int
    def current(self):
        try:return self.owner.handle_current(self)
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class State:
    model:PackedBank
    table:bytes
    handles:tuple
    groups:tuple
    token:object
class DomainGate:
    __slots__=("actual","state","pending","owner_id")
    def __init__(self,actual,law):
        require(type(law)is TapeLaw and law.current() and law.tape is actual.tape and law.spec.family=="tt","qualified initial shared core")
        self.actual=actual;self.owner_id=actual.owner._owner;self.pending=0
        data,groups=actual.tape.arrays(8);proofs=stamps(actual.tape)
        model=PackedBank.from_bank(Bank(law.spec,()),proved=False);rows=[];hs=[]
        for i in range(D):
            a=assess(model,data,i);active=int(a["ok"])
            rows.append((0,active,a["fit"],a["cal"],a["mae"]or 0.,a["max"]or 0.,proofs[i],operator(model,i)if active else ZERO))
            hs.append(Handle(self,i,0)if active else None)
        self.state=State(model,bytes_table(rows),tuple(hs),groups,actual.tape.token)
        require(self.size()<=BYTE_CAP,"initial domain capability cap")
    @property
    def tape(self):return self.actual.tape
    def current(self):return self.tape.current() and self.state.token is self.tape.token and self.actual.owner._owner is self.owner_id
    def handle_current(self,h):
        if not self.current()or type(h)is not Handle or h.owner is not self:return False
        r=row_at(self.state.table,h.i)
        return bool(self.state.handles[h.i] is h and r[0]==h.serial and r[1] and r[7]==operator(self.state.model,h.i))
    def size(self,state=None):
        # The actual authoritative source/tape is shared and counted separately,
        # but every operating model/table/handle/group byte is included.
        if state is None:return heap(self,{id(self.actual),id(self.owner_id)})
        # During candidate calculation: account gate overhead + candidate
        # state, excluding only old published state and common authority.
        return heap(self,{id(self.actual),id(self.owner_id),id(self.state)})+heap(state,{id(self),id(self.actual),id(self.owner_id)})
    def active(self):return tuple(i for i,h in enumerate(self.state.handles)if h is not None)
    def predict(self,x):
        x=np.asarray(x);out=np.full(len(x),np.nan)
        if not self.current():return out
        for i in self.active():
            m=slots(x)==i
            if m.any() and self.state.handles[i].current():out[m]=self.state.model.predict(x[m])
        return out
    def transact(self,operations):
        require(self.current(),"unobserved source update invalidates all handles")
        old=self.state;result=self.actual.transact(operations);proofs=stamps(self.tape);rows=[];hs=[];changed=[]
        for i in range(D):
            r=row_at(old.table,i)
            if proofs[i]!=r[6]:
                changed.append(i);self.pending|=1<<i
                rows.append((r[0]+1,0,0,0,0.,0.,proofs[i],ZERO));hs.append(None)
            else:rows.append(r);hs.append(old.handles[i])
        _,groups=self.tape.arrays(8)
        self.state=State(old.model,bytes_table(rows),tuple(hs),groups,self.tape.token)
        # Metadata growth must not allow oversize live capabilities. First
        # prune inaccessible numeric edits with exact active-output proof.
        if self.size()>BYTE_CAP:
            compacted=self.prune(self.state.model,self.active());self.state=replace(self.state,model=compacted)
        if self.size()>BYTE_CAP:
            # No extra old Spec or hidden fallback. Entire active set is
            # refused if even common metadata cannot fit the hard cap.
            rs=[row_at(self.state.table,i)for i in range(D)]
            self.pending=(1<<D)-1
            self.state=State(PackedBank.from_bank(Bank(old.model.base,()),proved=False),
                bytes_table([(r[0]+1,0,0,0,0.,0.,r[6],ZERO)for r in rs]),tuple(None for r in rs),(),self.tape.token)
        require(self.size()<=BYTE_CAP,"source metadata cannot fit even refusal state")
        result["invalidated_domains"]=changed;result["retained_handles"]=sum(a is b and a is not None for a,b in zip(old.handles,self.state.handles))
        return result
    def prune(self,model,admitted):
        # Remove stale edit whose exclusive ownership is entirely inaccessible.
        b=model.bank();active=np.isin(OWN,tuple(admitted));masks=b.masks()
        from ..purple_hkb_patch_bank_jan01.bank import mask_array
        edits=tuple(e for e,m in zip(b.edits,masks[1:],strict=True)if np.any(mask_array(m)&active))
        c=PackedBank.from_bank(Bank(b.base,edits),proved=False)
        require(np.array_equal(c.predict(ALL[active]),model.predict(ALL[active]),equal_nan=True),"prune changed admitted outputs")
        return c
    def candidate_state(self,model,data,affected):
        old=self.state;kept=self.active()
        for i in kept:
            if operator(model,i)!=row_at(old.table,i)[7]:return None,dict(reason="changed protected operator",i=i)
        reports={i:assess(model,data,i)for i in affected}
        new=[i for i in affected if reports[i]["ok"]]
        model=self.prune(model,set(kept)|set(new))
        # One model, no unbounded old Specs or per-domain duplicated cores.
        rows=[];hs=[]
        for i in range(D):
            r=row_at(old.table,i)
            if i in new:
                a=reports[i];serial=r[0]+1
                rows.append((serial,1,a["fit"],a["cal"],a["mae"]or 0.,a["max"]or 0.,r[6],operator(model,i)));hs.append(Handle(self,i,serial))
            else:rows.append(r);hs.append(old.handles[i])
        state=State(model,bytes_table(rows),tuple(hs),old.groups,self.tape.token)
        retained=self.size(state);joint=heap((old,state),{id(self),id(self.actual),id(self.owner_id)})
        report=dict(new_domains=new,domain_cal={str(k):v for k,v in reports.items()},retained_heap=retained,joint_heap=joint,record_count=model.n)
        if retained>BYTE_CAP or joint>2*BYTE_CAP:return None,dict(**report,reason="hard cap")
        return state,report
    def update(self,block,seed):
        require(self.current(),"stale domain gate")
        affected=[i for i in range(D)if self.pending&(1<<i)]
        if not affected:return dict(chosen="no-source-change",active=list(self.active()),heap=self.size())
        start=perf_counter();data,groups=self.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"];fm=block.mask(fx);x=fx[fm];y=fy[fm]
        old=self.state;bank=old.model.bank();reports={};best=None;peak_live=heap(old,{id(self),id(self.actual),id(self.owner_id)});work=0
        # No update / stale components pruned; may requalify only by actual
        # independent cal, never by old serial resurrection.
        def add(label,model,cost):
            nonlocal best,peak_live
            if model.n>MAX_EDITS:return
            candidate,m=self.candidate_state(model,data,affected);m["work"]=int(cost)
            reports[label]=m
            if candidate is not None:
                # Stream tournament: current + best + current candidate
                # only. No retained list of old or losing states.
                peak_live=max(peak_live,heap((old,best[4]if best else None,candidate),{id(self),id(self.actual),id(self.owner_id)}))
                entry=(len(m["new_domains"]),cost,m["retained_heap"],label,candidate)
                key=lambda v:(-v[0],v[1],v[2],v[3])
                if best is None or key(entry)<key(best):best=entry
        add("confirm-or-refuse",old.model,0)
        local=[]
        for k in range(len(SHAPE))if len(x)>=24 else ():
            try:e,c=fit_edit(bank.base,block,x,y,k)
            except ValueError:continue
            work+=c;b=Bank(bank.base,bank.edits+(e,));local.append((k,b))
        for k,b in local:
            if len(b.edits)<=MAX_EDITS:
                add(f"slice-{k}",PackedBank.from_bank(b,proved=False),work)
                r=repack(b)
                if r is not None and len(r.edits)<=MAX_EDITS:add(f"repack-{k}",PackedBank.from_bank(r,proved=False),work)
        # Full control: global only when protected operator equality or
        # entire source invalidated; no forced tolerance switch.
        for label,warm in (("full-cold",None),("full-warm",bank.base)):
            s,m=select("tt",fx,fy,cx,cy,seed,warm=warm)
            if s is not None and m["admitted"]:
                add(label,PackedBank.from_bank(Bank(s,()),proved=False),m["work"])
            else:reports[label]=dict(reason="global cal failed",work=m["work"])
        require(best is not None,"refusal-only state should fit")
        self.state=best[4];self.pending=0
        require(self.size()<=BYTE_CAP,"published domain cap")
        for i,h in enumerate(old.handles):
            if h is not None:require(self.state.handles[i] is h and h.current(),"unaffected capability identity")
        return dict(chosen=best[3],new_domains=best[0],active=list(self.active()),heap=self.size(),records=self.state.model.n,work=best[1],
                    wall_ms=(perf_counter()-start)*1000,stream_model_peak_heap=peak_live,methods=reports)
