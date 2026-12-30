"""V16 owner-scoped phase/dose fixture only. No native owner activation.
Ordinary actual teacher prediction -> native SLL local writer, not inference.
"""
from __future__ import annotations
import hashlib,inspect,json,math,os,sys,threading,types,textwrap
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from types import MappingProxyType
import torch
from typed_geometry import require,sha,canon
from acquisition_v12 import h,exact_sgd_expected,SOURCE_SHA
from unified_kernel_v14 import current_task
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_update_projector,_PREDICTIONS,_credit_stamp,require_quiescent_prediction_credit
from ziwago.organism.trainer_handoff import runtime_source_sha256
from position_writer_guard import RUNTIME
EOS=50256
MODES=('stock','dose','phase','sham')
PHASES=('ONSET','CONTINUE','STOP')
FRACTION=.65
ABS_TOL=2e-6 # component-sized FP32 fixture; actual prospective donor tolerance separate

@dataclass(frozen=True)
class SourceSeal:
    source_id:str;revision:int;raw:bytes;split:str;ids:tuple;pieces:tuple
    def __post_init__(self):
        require(type(self.source_id)is str and self.source_id and type(self.revision)is int and self.revision>=0 and type(self.raw)is bytes and self.raw and self.split in ('train','fit','cal'),'train-only source seal')
        require(type(self.ids)is tuple and 0<len(self.ids)<=512 and all(type(t)is int and 0<=t<EOS for t in self.ids)and type(self.pieces)is tuple and len(self.pieces)==len(self.ids)and all(type(p)is bytes and p for p in self.pieces)and b''.join(self.pieces)==b' '+self.raw,'exact source BPE occurrence witness')
        seen={}
        for t,p in zip(self.ids,self.pieces):require(t not in seen or seen[t]==p,'same BPE ID same bytes');seen[t]=p
    @property
    def digest(self):return sha(canon(dict(source=self.source_id,revision=self.revision,raw_sha=sha(self.raw),split=self.split,ids=self.ids,piece_hashes=tuple(sha(p)for p in self.pieces))))

@dataclass(frozen=True)
class Slot:
    lesson:str;source_sha:str;position:int;phase:str;teacher_sha:str
    def __post_init__(self):
        require(type(self.lesson)is str and self.lesson and type(self.position)is int and self.position>=0 and self.phase in PHASES and all(type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)for s in (self.source_sha,self.teacher_sha)),'actual ordered ordinary teacher slot')
    @property
    def digest(self):return sha(canon(self.__dict__))

@dataclass(frozen=True)
class Record:
    slot:Slot;ticks:tuple;eventful:bool;actual:float;w_before:str;w_after:str;update_before:int;update_after:int;mode:str;receipt_sha:str
    def __post_init__(self):
        require(type(self.slot)is Slot and type(self.ticks)is tuple and self.ticks and all(type(t)is int and t>=0 for t in self.ticks)and all(a<b for a,b in zip(self.ticks,self.ticks[1:])),'actual physical tick provenance')
        require(type(self.eventful)is bool and math.isfinite(self.actual)and self.actual>=0 and self.update_after-self.update_before==int(self.eventful),'native actual applied update count')
        require(self.mode in MODES and all(type(s)is str and len(s)==64 for s in (self.w_before,self.w_after,self.receipt_sha)),'actual native W digest lineage')
        if not self.eventful:require(self.actual==0 and self.w_before==self.w_after,'eventless must not update W')

_REF_SEAL=object()

class DoseReference:
    """Frozen ordinary stock calibration slots; no held/eval, no phase overrides."""
    def __init__(self,records,*,_seal=None):
        require(_seal is _REF_SEAL,'reference must come from completed verified stock scope')
        rows=tuple(records);require(2<=len(rows)<=4096 and all(type(r)is Record and r.mode=='stock'for r in rows)and len({r.slot.digest for r in rows})==len(rows),'unique bounded stock calibration receipts')
        require(all(a.ticks[-1]<b.ticks[0] and a.w_after==b.w_before and a.update_after==b.update_before for a,b in zip(rows,rows[1:])),'actual stock temporal/W/update lineage')
        # CONTINUE is a separate phase, never silently included in ONSET or STOP.
        roles=tuple(p for p in PHASES if any(r.slot.phase==p for r in rows));require('ONSET'in roles and 'STOP'in roles,'independent content and closure reference')
        self._rows=rows;self._reference=MappingProxyType({p:math.fsum(r.actual for r in rows if r.slot.phase==p)for p in roles});require(all(x>0 for x in self._reference.values()),'positive per-phase native reference')
        self._targets=MappingProxyType({p:FRACTION*v for p,v in self._reference.items()});self._sha=sha(canon(dict(rows=[r.receipt_sha for r in rows],reference=dict(self._reference),target=dict(self._targets))))
    @classmethod
    def from_scope(cls,s):
        require(type(s)is FixtureScope and s._used and s._lease is None and not s._failed and s._mode=='stock' and s._closed==set(s._sources),'completed ordinary stock fixture scope')
        require(len(s._rows)==len(s._receipts),'complete actual native calibration receipt set')
        for r,q in zip(s._rows,s._receipts):
            c=dict(q);h0=c.pop('receipt_sha');require(sha(canon(c))==h0==r.receipt_sha and c['slot']==r.slot.__dict__ and c['ticks']==r.ticks and c['eventful']==r.eventful and c['actual']==r.actual and c['w_before']==r.w_before and c['w_after']==r.w_after and c['update_before']==r.update_before and c['update_after']==r.update_after and c['mode']=='stock','actual stock calibration record provenance')
        return cls(s._rows,_seal=_REF_SEAL)
    @property
    def rows(self):return self._rows
    @property
    def targets(self):return self._targets
    @property
    def digest(self):return self._sha

class DoseLedger:
    def __init__(self,ref):
        require(type(ref)is DoseReference,'frozen actual stock reference');self.ref=ref;self._rows=[];self.actual=defaultdict(list);self.ticks=defaultdict(int);self.events=defaultdict(int)
    def offer(self,slot):
        require(len(self._rows)<len(self.ref.rows)and self.ref.rows[len(self._rows)].slot==slot,'exact next registered actual teacher slot')
        return max(0.,self.ref.targets[slot.phase]-math.fsum(self.actual[slot.phase]))
    def settle(self,r):
        cap=self.offer(r.slot);require(r.actual<=cap+ABS_TOL and r.mode!='stock','actual rounded phase budget ceiling')
        if self._rows:
            a=self._rows[-1];require(a.w_after==r.w_before and a.ticks[-1]<r.ticks[0] and a.update_after==r.update_before,'actual arm W/clock/update continuity')
        self._rows.append(r);self.actual[r.slot.phase].append(r.actual);self.ticks[r.slot.phase]+=len(r.ticks);self.events[r.slot.phase]+=int(r.eventful)
        require(math.fsum(self.actual[r.slot.phase])<=self.ref.targets[r.slot.phase]+ABS_TOL,'rounded cumulative cap')
    def summary(self):
        a={p:math.fsum(self.actual[p])for p in self.ref.targets};u={p:self.ref.targets[p]-v for p,v in a.items()};complete=len(self._rows)==len(self.ref.rows)
        return dict(reference_sha=self.ref.digest,complete=complete,positions=len(self._rows),actual=a,target=dict(self.ref.targets),underfill=u,qualified=complete and all(abs(v)<=ABS_TOL for v in u.values()),physical_ticks=dict(self.ticks),eventful=dict(self.events),actual_prefix_path=[dict(slot=r.slot.digest,phase=r.slot.phase,ticks=r.ticks,actual=r.actual)for r in self._rows],native_activation=False)

def phase_for(out,prefix,target):
    require(type(prefix)is tuple and all(type(t)is int and t!=EOS for t in prefix)and type(target)is int,'ordinary teacher history, never inference')
    onset=getattr(out,'language_onset',None);require(type(onset)is bool and onset==(len(prefix)==0)and not(onset and target==EOS),'actual native onset matches consumed prefix')
    return 'STOP'if target==EOS else 'ONSET'if onset else 'CONTINUE'

def error_directions(e,target_col,eos_col,phase,seed_material):
    """Native teacher-only local ONSET contrast and equally angular sparse sham.
    STOP/CONTINUE exactly unchanged. No logits/output hook. e is stock error.
    """
    require(type(e)is torch.Tensor and e.dtype==torch.float32 and e.device.type=='cpu'and e.ndim==1 and torch.isfinite(e).all()and float(e.double().norm())>0,'actual finite native teacher error')
    require(type(target_col)is int and type(eos_col)is int and all(0<=i<len(e)for i in (target_col,eos_col))and phase in PHASES,'actual native teacher column')
    if phase!='ONSET':return e,e,dict(angle=0.,actual_cosine=1.,sham_cosine=1.,native_norm=float(e.double().norm()),distractors=())
    require(target_col!=eos_col and len(e)>=6,'ordinary content teacher and four independent distractors')
    ed=e.double();n=ed.norm();pair=torch.zeros_like(ed);pair[target_col]=1.;pair[eos_col]=-1.;z=.5*ed+.5*(n/math.sqrt(2.))*pair;z=(z*(n/z.norm())).float();zd=z.double()
    require(float(ed[target_col]-ed[eos_col])>0,'actual stock teacher contrast')
    c=float(torch.clamp(ed@zd/(n*zd.norm()),-1,1));cols=[];i=0
    while len(cols)<4:
        k=int.from_bytes(hashlib.sha256(canon((seed_material,i))).digest()[:8],'big')%len(e);i+=1
        if k not in cols and k not in (target_col,eos_col):cols.append(k)
        require(i<=16384,'bounded distractor selection')
    K=torch.stack([ed[cols],torch.ones(4,dtype=torch.float64)]);_,s,Vh=torch.linalg.svd(K,full_matrices=True);rank=int((s>s[0]*1e-12).sum());Q=Vh[rank:].T
    u=Q@(Q.T@torch.tensor([1.,-1.,1.,-1.],dtype=torch.float64))
    if float(u.norm())<1e-10:u=Q[:,0]
    v=torch.zeros_like(ed);v[cols]=u/u.norm();sh=(n*(c*ed/n+math.sqrt(max(0.,1.-c*c))*v)).float();sd=sh.double();sc=float(torch.clamp(ed@sd/(n*sd.norm()),-1,1))
    require(abs(float(ed@v))<1e-9 and abs(float(v.sum()))<1e-9 and abs(float(zd.norm()/n)-1)<2e-6 and abs(float(sd.norm()/n)-1)<2e-6 and abs(c-sc)<2e-6,'matched norm/local angle, independent distractor tangent')
    return z,sh,dict(angle=math.acos(c),actual_cosine=c,sham_cosine=sc,native_norm=float(n),true_norm=float(zd.norm()),sham_norm=float(sd.norm()),distractors=tuple(cols),stock_contrast=float(ed[target_col]-ed[eos_col]),candidate_contrast=float(zd[target_col]-zd[eos_col]))

def verify_pins():
    h0=json.loads(Path(__file__).with_name('V16_SOURCE_PINS.json').read_text());root=Path(__file__).resolve().parents[3]
    require(all(sha((root/n).read_bytes())==v for n,v in h0.items()),'exact frozen native/component sources')
    return len(h0)

class FixtureScope:
    """Single disposable actual SLL method fixture; scope is not a security sandbox.
    Native active eligibility hard-closed. Actual teacher call and writer originate
    in the pinned loop.learn/_learn_token, not an externally invoked writer API.
    """
    def __init__(self,loop,mode,sources,*,reference=None,fixture=False):
        verify_pins();require(fixture is True and type(loop)is SpikingLanguageLoop and type(loop.moe_cortex).__name__=='_FakeMoE','V16 actual native activation hard-closed; fixture-only')
        require(mode in MODES and (reference is None)==(mode=='stock'),'explicit stock or calibrated fixture policy')
        self._loop=loop;self._mode=mode;self._sources=MappingProxyType(dict(sources));require(self._sources and all(type(s)is SourceSeal for s in self._sources.values()),'sealed train-only source inventory')
        self._ledger=None if reference is None else DoseLedger(reference);self._lease=None;self._used=False;self._current=None;self._bound=None;self._ns=None;self._failed=False
        self._prefix={};self._prepared=None;self._closed=set();self._last_tick=None;self._rows=[];self._receipts=[]
    @property
    def records(self):return tuple(self._rows)
    @property
    def receipts(self):return tuple(self._receipts)
    def summary(self):return dict(native_activation=False,mode=self._mode,ledger=None if self._ledger is None else self._ledger.summary(),invalid_fixture=self._failed,phase_counts={p:sum(r.slot.phase==p for r in self._rows)for p in PHASES})
    def _own(self):require(self._lease==(os.getpid(),threading.get_ident(),current_task())and not self._failed,'exact active owner/task/thread or invalid disposable fixture')
    def __enter__(self):
        require(not self._used and self._lease is None and '_learn_token'not in vars(self._loop)and self._loop._learn_token.__func__ is SpikingLanguageLoop._learn_token,'one exact native fixture writer scope')
        require_quiescent_prediction_credit(self._loop,'V16 fixture scope')
        require(runtime_source_sha256()==RUNTIME,'exact native runtime');original=SpikingLanguageLoop._learn_token;src=textwrap.dedent(inspect.getsource(original));require(sha(src.encode())==SOURCE_SHA and src.count('_update_projector(')==1,'exact native source and single rank-one callsite')
        self._used=True;self._lease=(os.getpid(),threading.get_ident(),current_task());self._original=original
        if self._mode!='stock':
            ns=dict(original.__globals__);require(ns['_update_projector']is _update_projector,'exact native writer binding');ns['_update_projector']=self._writer
            exec(compile(src,'<exact V16 fixture local teacher>','exec'),ns);self._ns=ns;self._bound=types.MethodType(ns[original.__name__],self._loop);self._loop._learn_token=self._bound
        return self
    def __exit__(self,etype,exc,tb):
        require(self._lease==(os.getpid(),threading.get_ident(),current_task()),'foreign fixture lease exit')
        try:
            if self._bound is not None:
                require(vars(self._loop).get('_learn_token')is self._bound,'changed fixture writer binding');delattr(self._loop,'_learn_token');self._ns['_update_projector']=_update_projector
            else:require('_learn_token'not in vars(self._loop)and self._loop._learn_token.__func__ is self._original,'original stock writer untouched')
        finally:self._lease=None;self._current=None
        # Any failed active fixture is disposable, not a rollback guarantee.
        return False
    def prepared(self,lesson,source):
        self._own();require(self._current is None and self._sources.get(lesson)is source and lesson not in self._closed and (self._prepared is None or self._prepared[0]in self._closed),'exact newly prepared train lesson')
        self._prepared=(lesson,source);self._prefix[lesson]=()
    def learn(self,out,target,prefix,lesson,*,mod=1.):
        self._own();loop=self._loop;require(self._current is None and self._prepared is not None and self._prepared[0]==lesson and lesson not in self._closed and prefix==self._prefix.get(lesson),'actual ordinary consumed teacher chronology')
        phase=phase_for(out,prefix,target);source=self._prepared[1];require(source is self._sources[lesson],'exact sealed source')
        p=_PREDICTIONS.get(loop);require(p is not None and p[0]is out and p[3]==_credit_stamp(loop,out,p[2])and not getattr(out,'_credit_used',False),'live actual prediction credit from this owner')
        frames=tuple(out.zone_event_frames);ticks=tuple(f.tick_id for f in frames);require(ticks and all(type(t)is int for t in ticks)and all(a<b for a,b in zip(ticks,ticks[1:]))and (self._last_tick is None or self._last_tick<ticks[0]),'actual strictly increasing physical teacher clock')
        require(type(target)is int and target in loop.token_to_col and EOS in loop.token_to_col and type(mod)in (float,int)and math.isfinite(mod)and 0<mod<=2.5 and loop.projector_optimizer=='sgd'and loop.projector_weight_decay==0.,'supported actual native ordinary teacher SGD')
        require(loop.learning_enabled and loop.mode=='normal' and loop.projector_updates_enabled and loop.representation_updates_enabled,'actual enabled ordinary teacher')
        slot=Slot(lesson,source.digest,len(prefix),phase,sha(canon((prefix,target))))
        cap=None if self._ledger is None else self._ledger.offer(slot)
        scores=p[2].detach();read=loop.decoder_input(loop.last_features).detach();err=-torch.softmax(scores,dim=0);err[loop.token_to_col[target]]+=1.;eventful=bool(loop.last_spike_nonzero);before=h(loop.w_projector);up=loop.total_updates;gain=float(loop.learning_rate)*float(mod)
        require(scores.dtype==read.dtype==err.dtype==torch.float32 and torch.isfinite(read).all()and torch.isfinite(err).all()and 0<gain<=.25,'actual read/error/gain')
        self._current=dict(slot=slot,source=source,out=out,target=target,read=read,scores=scores,error=err,mod=float(mod),gain=gain,eventful=eventful,before=before,up=up,cap=cap,writer=None)
        expected=exact_sgd_expected(loop.w_projector,read,err,gain)if eventful and self._mode=='stock'else None
        try:
            native=loop.learn(out,target,loop.token_ids,task_modulation=mod);c=self._current
            require(loop not in _PREDICTIONS and getattr(out,'_credit_used',False),'actual native credit consumed once')
            scored=native.get('loss_status')=='scored';require(scored==eventful and bool(native.get('updated'))==scored and loop.total_updates-up==int(scored),'actual event/count parity')
            after=h(loop.w_projector);actual=float(native.get('readout_applied_delta_norm',0.));cert=expected if self._mode=='stock'else None if c['writer']is None else c['writer']['certificate']
            if scored:
                require(cert is not None and cert['before']==before and cert['expected_after']==after and abs(cert['rounded_norm']-actual)<=ABS_TOL and h(loop.last_token_error)==h(err),'actual rounded native W receipt, ordinary error unchanged upstream')
                if self._mode!='stock':require(c['writer']is not None,'actual native writer call receipt')
            else:require(c['writer']is None and before==after and actual==0,'eventless ordinary W unchanged, no candidate writer')
            receipt=dict(slot=slot.__dict__,ticks=ticks,eventful=eventful,mode=self._mode,native_activation=False,actual=actual,w_before=before,w_after=after,update_before=up,update_after=loop.total_updates,phase=phase,teacher_read_sha=h(read),score_sha=h(scores),error_sha=h(err),certificate=cert,writer=c['writer'],physical_source_is_fixture=True,temporal_native=float(native.get('temporal_encoder_applied_delta_norm',0.)),mesh_native=float(native.get('mesh_update_norm',0.)),projection_native=float(native.get('mesh_vector_encoder_applied_delta_norm',0.)))
            receipt['receipt_sha']=sha(canon(receipt));r=Record(slot,ticks,eventful,actual,before,after,up,loop.total_updates,self._mode,receipt['receipt_sha'])
            if self._ledger:self._ledger.settle(r)
            self._rows.append(r);self._receipts.append(receipt);self._last_tick=ticks[-1]
            if phase=='STOP':self._closed.add(lesson)
            else:self._prefix[lesson]=prefix+(target,)
            return native
        except BaseException:self._failed=True;raise
        finally:self._current=None
    def _writer(self,W,read,e,gain,**kw):
        self._own();c=self._current;loop=self._loop;require(c is not None and c['eventful']and c['writer']is None and self._mode!='stock'and vars(loop).get('_learn_token')is self._bound,'live eventful native writer only')
        frame=sys._getframe(1);local=frame.f_locals
        require(frame.f_code is self._bound.__func__.__code__ and frame.f_globals is self._ns and local.get('self')is loop and local.get('cortical_out')is c['out']and local.get('target_token')==c['target']and local.get('read')is read and local.get('device_error')is e,'exact native cloned callsite, no external writer')
        require(W is loop.w_projector and h(W)==c['before']and torch.equal(read,c['read'])and torch.equal(e,c['error'])and gain==c['gain']and kw.get('optimizer')=='sgd'and kw.get('weight_decay')==0.,'unchanged actual native input before rank-one write')
        phase=c['slot'].phase;z=e;diag=dict(angle=0.)
        if self._mode in ('phase','sham'):
            real,sham,diag=error_directions(e,loop.token_to_col[c['target']],loop.token_to_col[EOS],phase,c['slot'].digest);z=real if self._mode=='phase'else sham
        uncapped=float(read.double().norm()*z.double().norm())*gain
        scale=min(1.,max(0.,c['cap']-1e-7)/uncapped)if uncapped>0 else 1.
        y=read if scale==1. else read*scale
        require(float(y.double().norm())<=float(read.double().norm())*(1+1e-6),'never amplify native local read')
        cert=exact_sgd_expected(W,y,z,gain);require(cert['rounded_norm']<=c['cap']+ABS_TOL,'prospective actual rounded phase budget')
        raw,applied=_update_projector(W,y,z,gain,**kw)
        require(h(W)==cert['expected_after']and abs(applied-cert['rounded_norm'])<=ABS_TOL,'native actual exact rounded update')
        c['writer']=dict(certificate=cert,stock_error_sha=h(e),write_error_sha=h(z),write_read_sha=h(y),original_read_sha=h(read),scale=scale,cap=c['cap'],raw_requested=float(raw),actual=float(applied),phase=phase,shape=list(W.shape),sham=diag)
        return raw,applied
