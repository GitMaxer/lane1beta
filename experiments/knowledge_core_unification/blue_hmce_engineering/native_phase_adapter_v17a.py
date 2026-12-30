"""Prospective actual ordinary native teacher instrumentation for V17.
Exact donor phase/slack update source cloned privately; only budget scale
block replaced by verified no-carry V18 matcher. No default/global patch.
"""
from __future__ import annotations
import contextlib,inspect,hashlib,importlib,sys,textwrap,types
from pathlib import Path
import torch
from typed_geometry import require,sha,canon
from acquisition_v12 import h,exact_sgd_expected
from temporal_dose_v18 import Slot,Reference,Actual,TemporalDoseLedger,match_slot
from ziwago.cortex.spiking_language import _PREDICTIONS,_credit_stamp,_update_projector
from ziwago.organism.trainer_handoff import data_sha256
from unified_kernel_v14 import current_task
import os,threading,base64
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
DONOR={'live_equal_credit.py':'f2008112de7ea9b256d91f52f0df3c3e28405ab510559e83f1631930af463010','equal_dose.py':'74e84b393a2dc413681ff0eba9b2ec3e13763aae22ccb242814323c8bec40c9c','phase_sham.py':'5132d48df92b76b8485ed3eee0649d6b8b8098534fb9674108cd348fd67f19e8'}

def receipt(t):
    z=t.detach().cpu().contiguous().numpy();b=z.tobytes();return dict(b64=base64.b64encode(b).decode(),raw_sha=sha(b),native_sha=data_sha256(t),shape=list(z.shape),dtype=str(z.dtype))

def load_donor(path):
    p=Path(path).resolve();require(all(sha((p/n).read_bytes())==v for n,v in DONOR.items()),'exact verified Ask3679 donor phase writer sources')
    for x in (BASE/'next_native',BASE/'blue_credit_candidate',BASE/'blue_phase_credit',p):sys.path.insert(0,str(x))
    m=importlib.import_module('live_equal_credit');require(Path(m.__file__).resolve()==p/'live_equal_credit.py'and m.native_update is _update_projector,'exact donor and native SGD function binding')
    require(Path(sys.modules['phase_sham'].__file__).resolve()==p/'phase_sham.py','exact donor sham')
    require(Path(sys.modules['credit'].__file__).resolve()==BASE/'blue_credit_candidate/credit.py','exact protected credit helper')
    return m

class BudgetBridge:
    """Adapt actual donor teacher slot to frozen V18 no-carry reference.
    Only actual measured ordinary stock calibration may supply Reference rows.
    """
    def __init__(self,ref):self.ledger=TemporalDoseLedger(ref);self.scope=None;self.last=None
    def offer(self,c):
        require(self.scope is not None and self.scope._pre is not None and c['lesson_id']==self.scope._pre['slot'].lesson and c['position']==self.scope._pre['slot'].position and c['role']==self.scope._pre['slot'].phase,'same actual ordinary phase slot')
        return self.ledger.offer(self.scope._pre['slot'])
    def settle(self,z,actual):
        s=self.scope;require(s is not None and s._pre is not None and s._actual is not None and z['lesson_id']==s._pre['slot'].lesson and z['position']==s._pre['slot'].position and z['role']==s._pre['slot'].phase,'exact ordinary native result and temporal slot')
        r=s._actual;require(r['actual_applied']==float(actual)and r['W_before']==z['w_before']and r['W_after']==z['w_after'],'actual writer and donor result identical')
        ticks=s._pre['ticks'];a=Actual(s._pre['slot'],bool(z['scored']),float(actual),ticks[0]-1,ticks[-1],z['w_before'],z['w_after'],int(z['scored']),r['receipt_sha'])
        self.last=self.ledger.settle(a);return dict(self.last,reference_slot=a.slot.index,allowed_step=self.last['target'],role=a.slot.phase)
    def summary(self):return self.ledger.summary()

# Exact source substitutions are narrow and mechanically checked. For stock
# calibration the donor's original path is untouched except raw observation.
OLD='''  if self.budget is not None:
   cap=self.budget.offer(c)
   uncapped=float(y.double().norm()*e.double().norm())*gain
   dose_scale=min(1.,max(0.,cap-2e-6)/uncapped) if uncapped>0 else 1.
   y=y*dose_scale
'''
NEW='''  if self.budget is not None:
   cap=self.budget.offer(c)
   self._v18_match=_v18_match(W,y,e,gain,cap)
   dose_scale=self._v18_match['scale']
   y=y if dose_scale==1. else y*dose_scale
'''

def observed_scope_class(donor):
    original=textwrap.dedent(inspect.getsource(donor.LiveScope.update))
    # inspect dedent removes one leading class indentation from both blocks.
    old=textwrap.dedent(OLD);new=textwrap.dedent(NEW)
    # The donor uses one-space class indent; dedent whole method leaves one
    # leading space on function body and one further on the if body.
    old='\n'.join(' '+x if x else x for x in old.split('\n'));new='\n'.join(' '+x if x else x for x in new.split('\n'))
    require(original.count(old)==1,'exact unique donor dose block')
    edited=original.replace(old,new,1);require(edited.replace(new,old,1)==original,'only actual dose scale block changed')
    original_sha=sha(original.encode());edited_sha=sha(edited.encode())
    def actual_native_update(W,y,e,gain,**kw):
        # Called at most once inside exact private donor-update clone, its caller
        # is the exact current native _learn_token clone. No arbitrary writer API.
        f=sys._getframe(1);s=f.f_locals['self'];n=f.f_back
        require(type(s)is Observed and f.f_code is Observed.update.__code__ and f.f_globals is Observed.update.__globals__ and n.f_code is s.bound.__func__.__code__ and n.f_globals is s._ns,'exact nested native writer callsite')
        require(s._pre is not None and s._actual is None and s.current['result']is False and s.current['out']is s._pre['out'],'live actual ordinary teacher receipt')
        src=s._pre;native=n.f_locals;original_error=native['device_error'];read=native['read'];scores=native['logits']
        require(W is s.loop.w_projector and h(W)==src['W_before']and h(read)==src['read']['raw_sha']and h(scores)==src['scores']['raw_sha']and h(original_error)==src['ordinary_error']['raw_sha'],'actual owner W/native prewrite read/score/error match')
        if s.budget is None:cert=exact_sgd_expected(W,y,e,gain)
        else:
            require(s._v18_match is not None,'V18 exact represented dose certificate');cert=s._v18_match['certificate'];require(cert['before']==h(W)and cert['write_read_sha']==h(y)and cert['error_sha']==h(e),'actual V18 consumed read/error/W certificate')
        old=h(W);raw,applied=_update_projector(W,y,e,gain,**kw);after=h(W)
        require(cert['before']==old and cert['expected_after']==after and abs(cert['rounded_norm']-float(applied))<=2e-6,'actual native W exact rounded write')
        s._actual=dict(stage='v17_native_prewrite',lesson=src['slot'].lesson,source_sha=src['source_sha'],source_instance_sha=src['slot'].source_sha,position=src['slot'].position,phase=src['slot'].phase,source_cue_receipt=src['cue_sha'],physical_teacher_receipt=src['physical_sha'],ticks=src['ticks'],prefix=src['prefix'],teacher_target=src['target'],
            W_before=old,W_after=after,update_before=src['update_before'],read=src['read'],scores=src['scores'],ordinary_error=src['ordinary_error'],actual_writer_read=receipt(y),actual_writer_error=receipt(e),ordinary_gain=float(gain),actual_requested=float(raw),actual_applied=float(applied),rounded_certificate=cert,v18_match=s._v18_match,scored=True,output_authority=False)
        return raw,applied
    ns=dict(donor.LiveScope.update.__globals__,native_update=actual_native_update,_v18_match=match_slot);exec(compile(edited,'<V17 native exact donor update plus V18>', 'exec'),ns)
    class Observed(donor.LiveScope):
        update=ns['update']
        def __init__(self,loop,Q,arm,emit,source_receipt,slot_lookup,**kw):
            super().__init__(loop,Q,arm,emit,**kw);self.source_receipt=source_receipt;self.slot_lookup=slot_lookup;self._pre=None;self._actual=None;self._v18_match=None;self._lease=None;self.actual_records=[]
            if self.budget is not None:require(type(self.budget)is BudgetBridge,'V17 exact V18 temporal bridge');self.budget.scope=self
        def __enter__(self):self._lease=(os.getpid(),threading.get_ident(),current_task());return super().__enter__()
        def __exit__(self,*args):
            try:return super().__exit__(*args)
            finally:self._lease=None
        @contextlib.contextmanager
        def teacher(self,out,target,position,lesson_id,mod):
            require(self._lease==(os.getpid(),threading.get_ident(),current_task())and self._pre is None and self._actual is None,'exact active ordinary teacher owner/task')
            p=_PREDICTIONS.get(self.loop);require(p is not None and p[0]is out and p[3]==_credit_stamp(self.loop,out,p[2]),'actual same-owner prediction credit')
            s=self.source_receipt(lesson_id,position,out);slot=self.slot_lookup(lesson_id,position);prefix=tuple(s['prefix']);phase='STOP'if target==50256 else'ONSET'if position==0 else'CONTINUE'
            require(slot.source_sha==s.get('source_instance_sha',s['source_sha'])and slot.phase==phase and slot.teacher_sha==sha(canon((prefix,target)))and len(prefix)==position and bool(out.language_onset)==(position==0),'actual source/ordinary prefix and phase witness; no external inference phase')
            scores=p[2].detach();read=self.loop.decoder_input(self.loop.last_features).detach();e=-torch.softmax(scores,dim=0);e[self.loop.token_to_col[target]]+=1.;ticks=tuple(f.tick_id for f in out.zone_event_frames)
            require(ticks==tuple(s['ticks'])and bool(self.loop.last_spike_nonzero)==bool(s['eventful']),'actual source physical/native phase witness')
            self._pre=dict(out=out,slot=slot,source_sha=s['source_sha'],source_instance_sha=s.get('source_instance_sha',s['source_sha']),cue_sha=s['cue_sha'],physical_sha=s['physical_sha'],prefix=prefix,target=target,ticks=ticks,read=receipt(read),scores=receipt(scores),ordinary_error=receipt(e),W_before=h(self.loop.w_projector),update_before=self.loop.total_updates,eventful=bool(self.loop.last_spike_nonzero));self._v18_match=None
            try:
                with super().teacher(out,target,position,lesson_id,mod):yield self
            finally:self._pre=None;self._actual=None;self._v18_match=None
        def result(self,r):
            p=self._pre;require(p is not None,'actual ordinary phase before native result')
            scored=r.get('loss_status')=='scored';require(scored==p['eventful']and self.loop.total_updates-p['update_before']==int(scored),'actual event/count result')
            if scored:
                require(self._actual is not None and h(self.loop.last_token_error)==p['ordinary_error']['raw_sha'],'actual native ordinary error remains upstream exact')
                self._actual['old_margin_after']=None if self.credit is None else self.credit.get('old_reference_margin_after');self._actual['donor_phase_error']=None if self.credit is None else self.credit.get('phase_error');self._actual['donor_direction']=None if self.credit is None else {k:self.credit[k]for k in ('alpha','compensation','dose_scale','protected_component_norm') if k in self.credit}
            else:
                require(self._actual is None and h(self.loop.w_projector)==p['W_before'],'eventless no actual native writer')
                self._actual=dict(stage='v17_native_prewrite',lesson=p['slot'].lesson,source_sha=p['source_sha'],source_instance_sha=p['slot'].source_sha,position=p['slot'].position,phase=p['slot'].phase,source_cue_receipt=p['cue_sha'],physical_teacher_receipt=p['physical_sha'],ticks=p['ticks'],prefix=p['prefix'],teacher_target=p['target'],W_before=p['W_before'],W_after=p['W_before'],update_before=p['update_before'],read=None,scores=None,ordinary_error=None,actual_writer_read=None,actual_writer_error=None,actual_requested=0.,actual_applied=0.,rounded_certificate=None,v18_match=None,scored=False,output_authority=False)
            self._actual['update_after']=self.loop.total_updates;self._actual['receipt_sha']=sha(canon(self._actual));super().result(r);z=dict(self._actual,actual_dose=None if self.budget is None else self.budget.last);self.actual_records.append(z);self.emit(z)
    Observed.original_update_sha=original_sha;Observed.edited_update_sha=edited_sha;return Observed
