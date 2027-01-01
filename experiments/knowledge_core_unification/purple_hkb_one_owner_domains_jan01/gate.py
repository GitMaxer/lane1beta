"""One authoritative source, sole numeric M, optional sample tape and packed domains.

Exact per-domain affected closure, including transient write/revoke (ABA)
within one source CAS. Source commit is never undone by a derived-law failure.
No duplicate TapeGate owner, no default runtime activation.
"""
from dataclasses import dataclass,replace
from time import perf_counter
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_fast_tape_jan01.tape import closure
from ..purple_hkb_same_owner_tape_jan01.observer import Observer,derive
from ..purple_hkb_packed_domains_jan01.domains import (DomainGate,State,D,ZERO,slot,stamps,row_at,bytes_table)
from ..purple_hkb_packed_domains_jan01.packed import PackedBank
from ..purple_hkb_patch_bank_jan01.bank import Bank,fit_edit,SHAPE,heap
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_long_lifecycle_jan01.policy import repack
from ..purple_hkb_packed_domains_jan01.packed import MAX_EDITS
from ..purple_hkb_deep_law_jan01.models import BYTE_CAP,select

@dataclass(frozen=True,slots=True)
class StateAdmission:
    state:object
    token:object
    owner:object
    pending:int

class OneOwnerDomains(DomainGate):
    __slots__=('_admission',)
    def __init__(self,observer,law):
        require(type(observer)is Observer and observer.law_ready(law),'current exact sole-source observer')
        self._admission=None;super().__init__(observer,law);self._seal()
        require(self.size()<=BYTE_CAP,"initial admission cap")

    def _seal(self):self._admission=StateAdmission(self.state,self.state.token,self.owner_id,self.pending)
    def state_admitted(self):
        a=self._admission
        if type(a)is not StateAdmission or a.state is not self.state or a.token is not self.state.token or a.owner is not self.owner_id or a.pending!=self.pending:
            self._admission=None
            return False
        return True

    def current(self):
        try:return self.state_admitted() and self.actual.status().law_ready and super().current()
        except (ValueError,TypeError,AttributeError):return False

    def _retire(self,change,status,reason):
        # Underlying observed source is already committed; do not pretend
        # this was a roll-back. Incomplete derived update cannot revive.
        self.state=replace(self.state,token=object())
        self.pending=(1<<D)-1;self._admission=None
        return dict(source_change=change.status,source_epoch=change.source_epoch,
                    tape_current=status.tape_current,geometry_current=status.memory_generation is not None,
                    domain_state='retired_explicit_rebuild',reason=reason,invalidated_domains=tuple(range(D)),
                    source_authority=False,execution_permitted=False)

    def transact(self,operations):
        require(self.current(),'stale domain capability; explicit recovery required')
        obs=self.actual;old=self.state;t=obs.tape
        change=obs.body.write(operations);self._admission=None
        # Exact source CAS has succeeded. Capture the old affected sample
        # closure before sync mutates the same Tape to the new source state.
        transient_domains=set();transient=False;failure=None
        if not t.current():
            try:
                events,transient,_,_=derive(t,obs.body.transition)
                if transient:
                    for k in closure(t._events,t._needs,events):
                        c=t._chains.get(k)
                        if c is not None and c.alphas[0] is not None:transient_domains.add(slot(c.cell))
            except (ValueError,TypeError,KeyError,AttributeError)as exc:failure=str(exc)
        s=obs.sync()
        if not s.tape_current or failure is not None:return self._retire(change,s,failure or s.reason)
        try:
            proof=stamps(self.tape);rows=[];handles=[];changed=[]
            for i in range(D):
                r=row_at(old.table,i)
                if proof[i]!=r[6] or (transient and i in transient_domains):
                    changed.append(i);self.pending|=1<<i
                    rows.append((r[0]+1,0,0,0,0.,0.,proof[i],ZERO));handles.append(None)
                else:rows.append(r);handles.append(old.handles[i])
            _,groups=self.tape.arrays(8)
            self.state=State(old.model,bytes_table(rows),tuple(handles),groups,self.tape.token);self._seal()
            if self.size()>BYTE_CAP:
                self.state=replace(self.state,model=self.prune(self.state.model,self.active()));self._seal()
            if self.size()>BYTE_CAP:
                rs=[row_at(self.state.table,i)for i in range(D)];self.pending=(1<<D)-1
                self.state=State(PackedBank.from_bank(Bank(old.model.base,()),proved=False),
                    bytes_table([(r[0]+1,0,0,0,0.,0.,r[6],ZERO)for r in rs]),tuple(None for r in rs),(),self.tape.token)
                changed=list(range(D));self._seal()
            require(self.size()<=BYTE_CAP,'source metadata exceeds even refusal cap')
            require(obs.tape.current()and self.state.token is obs.tape.token,'source changed while updating domains')
            return dict(source_change=change.status,source_epoch=change.source_epoch,
                        tape_current=s.tape_current,geometry_current=s.memory_generation is not None,
                        domain_state='current'if s.law_ready else 'geometry_pending',reason=s.reason,
                        invalidated_domains=tuple(changed),transient_domains=tuple(sorted(transient_domains)),
                        forced_aba_features=s.forced_aba_features,
                        retained_handles=sum(a is b and a is not None for a,b in zip(old.handles,self.state.handles)),
                        source_authority=False,execution_permitted=False)
        except (ValueError,TypeError,KeyError,AttributeError)as exc:
            return self._retire(change,s,str(exc))

    def confirm(self):
        """Explicit independent current-calibration admission, no fitting.

        Useful for source Pin-only revisions and transient ABA. A changed
        numerical law is not presumed correct: only requalifying domains
        get a new capability, remaining domains stay pending for refit.
        """
        require(self.current(),'stale domain gate')
        old=self.state;affected=[i for i in range(D)if self.pending&(1<<i)]
        if not affected:return dict(admitted=(),pending=0,work=0,changed=False)
        data,_=self.tape.arrays(8);candidate,metrics=self.candidate_state(old.model,data,affected)
        if candidate is None:return dict(admitted=(),pending=self.pending,work=0,changed=False,metrics=metrics)
        new=tuple(metrics['new_domains'])
        if not new:return dict(admitted=(),pending=self.pending,work=0,changed=False,metrics=metrics)
        require(self.current(),'source changed before explicit confirmation')
        self.state=candidate
        for i in new:self.pending&=~(1<<i)
        self._seal()
        require(self.size()<=BYTE_CAP,'confirmed model cap')
        for i,h in enumerate(old.handles):
            if h is not None:require(self.state.handles[i] is h and h.current(),'retained domain handle')
        return dict(admitted=new,pending=self.pending,work=0,changed=True,metrics=metrics)

    def update(self,block,seed,*,local_first=False):
        """Explicit streaming exact local-refit tournament; never fit on held.
        Any old active domain must retain byte-exact operator and Handle.
        Failed candidates retain pending bits and current admitted domains.
        """
        require(type(block)is Block and type(local_first)is bool and self.current(),'typed block/current domain gate')
        old=self.state;affected=[i for i in range(D)if self.pending&(1<<i)]
        if not affected:return dict(chosen='no-source-change',active=self.active(),work=0)
        data,_=self.tape.arrays(8);fx,fy=data['fit'];cx,cy=data['validate'];mask=block.mask(fx);x,y=fx[mask],fy[mask]
        bank=old.model.bank();best=None;reports={};start=perf_counter();peak=0;work=0
        def add(label,model,cost):
            nonlocal best,peak
            candidate,m=self.candidate_state(model,data,affected);m['work']=int(cost);reports[label]=m
            if candidate is None:return
            peak=max(peak,heap((old,best[4]if best else None,candidate),{id(self),id(self.actual),id(self.owner_id)}))
            entry=(len(m['new_domains']),cost,m['retained_heap'],label,candidate,m)
            if best is None or (-entry[0],entry[1],entry[2],entry[3])<(-best[0],best[1],best[2],best[3]):best=entry
        add('confirm-or-refuse',old.model,0)
        if len(x)>=24 and not(local_first and best is not None and best[0]==len(affected)):
            for k in range(len(SHAPE)):
                try:e,c=fit_edit(bank.base,block,x,y,k)
                except ValueError:continue
                work+=c;b=Bank(bank.base,bank.edits+(e,))
                if len(b.edits)<=MAX_EDITS:
                    add(f'slice-{k}',PackedBank.from_bank(b,proved=False),c)
                    packed=repack(b)
                    if packed is not None and len(packed.edits)<=MAX_EDITS:add(f'repack-{k}',PackedBank.from_bank(packed,proved=False),c)
        full=() if local_first and best is not None and best[0]==len(affected) else (('full-cold',None),('full-warm',bank.base))
        for label,warm in full:
            spec,m=select('tt',fx,fy,cx,cy,seed,warm=warm);work+=m['work']
            if spec is not None and m['admitted']:add(label,PackedBank.from_bank(Bank(spec,()),proved=False),m['work'])
            else:reports[label]=dict(reason='global cal failed',work=m['work'])
        require(self.state is old and self.current(),'source changed before new model issue')
        if best is None or not best[0]:
            return dict(chosen='no-domain-admitted',active=self.active(),work=work,selected_work=0,pending=self.pending,full_controls_run=len(full),methods=reports)
        self.state=best[4]
        for i in best[5]['new_domains']:self.pending&=~(1<<i)
        self._seal();require(self.size()<=BYTE_CAP,'issued model cap')
        for h in old.handles:
            if h is not None:require(self.state.handles[h.i]is h and h.current(),'unaffected capability exact')
        return dict(chosen=best[3],new_domains=best[5]['new_domains'],active=self.active(),pending=self.pending,
                    work=work,selected_work=int(best[1]),full_controls_run=len(full),wall_ms=(perf_counter()-start)*1e3,stream_model_peak_heap=peak,methods=reports)

    def resume_geometry(self,*,budget):
        require(self.state_admitted() and self.actual.tape is not None and self.actual.tape.current()
                and self.state.token is self.actual.tape.token,'derived domain state retired; explicit reconstruction required')
        change=self.actual.body.resume(budget=budget);s=self.actual.sync()
        return dict(source_change=change.status,tape_current=s.tape_current,
                    geometry_current=s.memory_generation is not None,
                    domain_current=self.current(),execution_permitted=False)
