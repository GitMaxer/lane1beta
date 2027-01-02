"""NKB-4: scoped, phase-resolved local SLL readout trust region.

Uses the actual native rank-one writer, not a second decoder, external target
solver or persistent memory. Protected coordinates are own eventful free
predictions observed before learning. Fixed-coordinate margins are NOT a
promise that a future recurrent trajectory will reach the same coordinates.
"""
from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
import math,time
import torch
from ziwago.cortex import spiking_language as sl
from ziwago.memory import native_knowledge_port as port
from ziwago.memory.native_knowledge_core import ROLES

_LOCK=RLock()
_ACTIVE=ContextVar('native_phase_credit',default=None)
PHASES=('onset','continuation','closure')
MODES=('stock','phase_guard','scalar_control','phase_sham')


def _phase(position, onset, terminal):
    if type(position) is not int or position<0 or type(onset) is not bool or onset!=(position==0):
        raise ValueError('inconsistent native phase boundary')
    return 'closure' if terminal else ('onset' if onset else 'continuation')


def physical_frames(out):
    """Native source-tagged frame evidence, not a guessed semantic source."""
    frames=tuple(getattr(out,'zone_event_frames',()))
    if not frames:raise ValueError('phase credit needs physical frames')
    ticks=tuple(int(f.tick_id) for f in frames)
    if any(b<=a for a,b in zip(ticks,ticks[1:])):raise ValueError('nonmonotonic physical clock')
    evidence={}
    for f in frames:
        chem=f.chemistry
        if chem is None or int(chem.tick_id)!=int(f.tick_id):raise ValueError('unbound frame chemistry')
        tags=f.mesh_final_source
        if tags is None or str(chem.phase)!='awake':continue
        for z in f.active_zone_ids:
            z=int(z);evidence[(int(f.tick_id),z)]=(int((tags==z).sum()),int(tags.numel()))
    return ticks,evidence


@dataclass(frozen=True)
class RoleCredit:
    delivered: tuple
    eligible: tuple
    slots: int
    tagged: int


def role_credit(window,ticks,frames):
    """Credit only delivered role slots with actual same-tick source tags."""
    if not window.get('role_addressed') or window['ticks']<=0 or not ticks:
        raise ValueError('role-addressed physical window required')
    if min(ticks)<=window['start'] or max(ticks)>window['start']+window['ticks']:
        raise ValueError('foreign or stale role window')
    delivered=[0.]*len(ROLES);eligible=[0.]*len(ROLES);seen=set();tagged=0
    for r in window['deliveries']:
        k=(int(r['tick']),int(r['zone']));role=r['kind'];dose=float(r.get('actual_delta_norm',r['dose']))
        if k in seen:raise ValueError('duplicate local role delivery')
        seen.add(k)
        if not math.isfinite(dose) or dose<0:raise ValueError('invalid physical dose')
        if dose<=1e-10:continue
        if role not in ROLES or k[0] not in ticks or r['afferent']==r['base']:
            raise ValueError('unqualified positive role dose')
        i=ROLES.index(role);delivered[i]+=dose
        n,total=frames.get(k,(0,0))
        if n>0 and total>=n:
            eligible[i]+=dose*n/total;tagged+=1
    return RoleCredit(tuple(delivered),tuple(eligible),len(seen),tagged)


@dataclass(frozen=True,eq=False)
class SelfAnchor:
    coordinate: torch.Tensor
    winner: int
    margin: float
    phase: str
    role_mass: tuple


@dataclass(frozen=True,eq=False)
class NativeObservation:
    x: torch.Tensor
    winner: int
    margin: float
    eventful: bool
    onset: bool
    ticks: tuple
    frames: dict


@contextmanager
def observe_self(owner):
    """Observe the live native predictor only. No expected token is accepted."""
    loop=owner.spiking_language_loop;L=type(loop);original=L.predict;rows=[]
    def predict(self,out,ids,*a,**kw):
        scores=original(self,out,ids,*a,**kw)
        if self is loop:
            if list(ids)!=self.token_ids or len(ids)!=self.w_projector.shape[1]:
                raise ValueError('self observation requires full registered vocabulary')
            x=self.decoder_input(self.last_features.detach().clone()).detach().clone()
            raw=x.to(self.w_projector)@self.w_projector
            if not torch.equal(raw.to(scores),scores) or not torch.isfinite(raw).all():
                raise ValueError('self observation is not native readout')
            top=torch.topk(raw,2);ticks,frames=physical_frames(out)
            rows.append(NativeObservation(x,int(top.indices[0]),float(top.values[0]-top.values[1]),
                                          bool(self.last_spike_nonzero),bool(out.language_onset),ticks,frames))
        return scores
    with _LOCK:
        had='predict' in L.__dict__;old=L.__dict__.get('predict')
        setattr(L,'predict',predict)
        try:yield rows
        finally:
            if had:setattr(L,'predict',old)
            else:delattr(L,'predict')


def self_anchors(owner,observations,windows,selected,*,min_margin=1e-4,min_content=2):
    """Qualify only self-selected, eventful, complete native sequences.

    'selected' is the actual native decision sequence, never a teacher label.
    Initial EOS or a missing physical witness cannot create an anchor.
    Self consistency does not establish semantic truth.
    """
    loop=owner.spiking_language_loop
    if not (len(observations)==len(windows)==len(selected)) or len(selected)<min_content+1:
        return ()
    eos=owner.eos_token_id
    if selected[-1]!=eos or eos in selected[:-1]:return ()
    out=[]
    for pos,(o,w,tid) in enumerate(zip(observations,windows,selected)):
        if (w['position']!=pos or not o.eventful or loop.token_ids[o.winner]!=tid or o.margin<min_margin):return ()
        x=o.x.detach().clone();raw=x.to(loop.w_projector)@loop.w_projector
        if int(raw.argmax())!=o.winner or not torch.isfinite(raw).all():raise ValueError('self anchor no longer matches owner')
        top=torch.topk(raw,2);m=float(top.values[0]-top.values[1])
        if abs(m-o.margin)>1e-6:raise ValueError('changed self observation')
        credit=role_credit(w,o.ticks,o.frames)
        out.append(SelfAnchor(x,o.winner,m,_phase(pos,o.onset,tid==eos),credit.eligible))
    return tuple(out)


class EndogenousMargins:
    """Ephemeral small anchor set with a rank-revealing protected subspace.

    All full-vocabulary competitor inequalities are enforced for the local
    rank-one update. The original task error and native gain stay unchanged.
    """
    def __init__(self,owner,anchors,*,capacity=12,tolerance=2e-6):
        if not 1<=len(anchors)<=capacity or capacity>32:raise ValueError('bounded nonempty phase anchor set required')
        self.owner=owner;self.loop=owner.spiking_language_loop;W=self.loop.w_projector
        self.anchors=tuple(SelfAnchor(a.coordinate.detach().clone(),a.winner,a.margin,a.phase,a.role_mass) for a in anchors)
        self.tolerance=float(tolerance)
        if not math.isfinite(self.tolerance) or self.tolerance<=0:raise ValueError('invalid tolerance')
        for a in self.anchors:
            if (a.coordinate.shape!=(W.shape[0],) or not torch.isfinite(a.coordinate).all() or a.phase not in PHASES
                or not 0<=a.winner<W.shape[1] or not math.isfinite(a.margin) or a.margin<=0
                or len(a.role_mass)!=len(ROLES) or min(a.role_mass)<0 or not all(map(math.isfinite,a.role_mass))):
                raise ValueError('invalid self observation')
            raw=a.coordinate.to(W)@W;top=torch.topk(raw,2)
            if int(top.indices[0])!=a.winner or abs(float(top.values[0]-top.values[1])-a.margin)>self.tolerance:
                raise ValueError('anchor is not this native parent')
        self.X=torch.stack([a.coordinate.to(device=W.device,dtype=torch.float64) for a in self.anchors])
        _,s,v=torch.linalg.svd(self.X,full_matrices=False)
        rank=int((s>s[0]*1e-8).sum());self.basis=v[:rank].T.contiguous()
        if not rank:raise ValueError('empty anchor geometry')
        self.vocab=tuple(self.loop.token_ids)

    @staticmethod
    def _overlap(a,b):
        n=math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
        return min(1.,sum(x*y for x,y in zip(a,b))/n) if n>0 else 0.

    def _weights(self,W):
        if W is not self.loop.w_projector or tuple(self.loop.token_ids)!=self.vocab:
            raise ValueError('foreign projector or changed vocabulary')

    def current_margins(self,W):
        self._weights(W);m=[]
        for a in self.anchors:
            raw=a.coordinate.to(W)@W;own=float(raw[a.winner]);raw[a.winner]=-torch.inf
            m.append(own-float(raw.max()))
        return m

    @torch.no_grad()
    def direction(self,W,x,e,gain,phase,role,*,sham=False):
        self._weights(W)
        if phase not in PHASES or x.shape!=(W.shape[0],) or e.shape!=(W.shape[1],) or gain<0 or not math.isfinite(gain):
            raise ValueError('invalid local rank-one writer')
        if not torch.isfinite(x).all() or not torch.isfinite(e).all():raise ValueError('nonfinite native credit')
        phase_used=PHASES[(PHASES.index(phase)+1)%len(PHASES)] if sham else phase
        xx=x.to(device=W.device,dtype=torch.float64);p=self.basis@(self.basis.T@xx);free=xx-p
        # All inequalities include the untouched current native winner,
        # every competing vocabulary column, and cross-phase anchors.
        alpha=1.;floors=[];ratios=[];before=[]
        ed=e.to(device=W.device,dtype=torch.float64)
        for i,a in enumerate(self.anchors):
            raw=(a.coordinate.to(W)@W).double();diff=raw[a.winner]-raw
            diff[a.winner]=torch.inf;cur=float(diff.min());before.append(cur)
            same=a.phase==phase_used
            ratio=.80+.15*same+.04*same*self._overlap(a.role_mass,role.eligible)
            # Never demand recovery by modifying old targets; if a margin has
            # already fallen below its baseline floor, prevent further loss.
            floor=min(cur,a.margin*ratio)-self.tolerance;floors.append(floor);ratios.append(ratio)
            de=ed[a.winner]-ed
            constant=diff+float(torch.dot(self.X[i],free))*gain*de
            slope=float(torch.dot(self.X[i],p))*gain*de
            if bool((constant<floor).any()):raise RuntimeError('nullspace numerical error exceeds margin tolerance')
            mask=slope<0
            if bool(mask.any()):alpha=min(alpha,float(((constant[mask]-floor)/(-slope[mask])).min()))
        alpha=max(0.,min(1.,alpha));alpha=alpha*(1-1e-5) if alpha<1 else alpha
        safe=(free+alpha*p).to(x)
        return safe,dict(alpha=alpha,phase=phase,phase_used=phase_used,ratios=ratios,floors=floors,
                         before=before,input_norm=float(x.norm()),direction_norm=float(safe.norm()),
                         residual_norm=float(free.norm()),rank=self.basis.shape[1])


@contextmanager
def phase_plasticity(owner,guard,mode,*,norm_targets=None):
    """Opt-in scope. The native learner still validates/consumes its receipt.

    Split arms prevent SLL representation and mesh-synapse credit from sharing
    the guarded readout write. Dendrite/hippocampus/native cortical plasticity
    remain active. Scalar control matches prior guard's requested update norm
    when feasible; phase sham rotates only the protection phase.
    """
    if mode not in MODES or guard.owner is not owner or (mode=='scalar_control')!=(norm_targets is not None):
        raise ValueError('invalid owner or phase mode')
    loop=owner.spiking_language_loop;L=type(loop);orig_learn=L.learn;orig_update=sl._update_projector;records=[]
    def learn(self,out,target,ids=None,task_modulation=1.,modulators=None):
        if self is not loop:return orig_learn(self,out,target,ids,task_modulation,modulators)
        s=port._SESSION.get()
        if s is None or s.owner is not owner or not s.windows:raise ValueError('phase writer requires native role session')
        w=s.windows[-1];ticks,frames=physical_frames(out)
        phase=_phase(w['position'],out.language_onset,int(target)==owner.eos_token_id)
        role=role_credit(w,ticks,frames)
        row=dict(position=w['position'],phase=phase,physical_ticks=len(ticks),role_delivered=role.delivered,
                 role_eligible=role.eligible,role_slots=role.slots,role_tagged=role.tagged,update=None)
        def writer(W,x,e,gain,**kw):
            if W is not loop.w_projector:return orig_update(W,x,e,gain,**kw)
            if row['update'] is not None:raise RuntimeError('multiple native writer calls for one phase')
            if kw.get('optimizer','sgd')!='sgd' or kw.get('weight_decay',0.)!=0:
                raise ValueError('phase protection qualifies only native SGD without decay')
            started=time.perf_counter();before=guard.current_margins(W);z=x;detail={}
            if mode in ('phase_guard','phase_sham'):
                z,detail=guard.direction(W,x,e,gain,phase,role,sham=mode=='phase_sham')
            requested=float(x.norm())*float(e.norm())*gain
            if mode=='scalar_control':
                target_norm=float(norm_targets.get(w['position'],0.))
                if not math.isfinite(target_norm) or target_norm<0:raise ValueError('invalid scalar control norm')
                factor=min(1.,target_norm/requested) if requested>0 else 0.
                z=x*factor;detail=dict(scalar=factor,target_norm=target_norm)
            def teacher_margin():
                scores=x.to(W)@W;col=loop.token_to_col[int(target)];own=float(scores[col]);scores[col]=-torch.inf
                return own-float(scores.max())
            tm_before=teacher_margin();writer_start=time.perf_counter()
            raw,actual=orig_update(W,z,e,gain,**kw)
            native_writer_seconds=time.perf_counter()-writer_start;tm_after=teacher_margin()
            after=guard.current_margins(W);floors=detail.get('floors',[])
            detail.update(raw_requested_norm=requested,requested_norm=raw,actual_norm=actual,
                          before=before,after=after,teacher_margin_before=tm_before,teacher_margin_after=tm_after,floor_violations=sum(v<f-guard.tolerance for v,f in zip(after,floors)),
                          positive_after=sum(v>0 for v in after),native_writer_seconds=native_writer_seconds,
                          guard_and_audit_seconds=max(0.,time.perf_counter()-started-native_writer_seconds))
            row['update']=detail
            return raw,actual
        previous=(self.representation_updates_enabled,self.mesh_synapse_updates_enabled)
        if mode!='stock':self.representation_updates_enabled=False;self.mesh_synapse_updates_enabled=False
        try:
            sl._update_projector=writer
            result=orig_learn(self,out,target,ids,task_modulation,modulators)
        finally:
            sl._update_projector=orig_update
            self.representation_updates_enabled,self.mesh_synapse_updates_enabled=previous
        row.update(native_updated=bool(result.get('updated',False)),
                   native_repr=float(result.get('mesh_vector_encoder_applied_delta_norm',0.)),
                   native_temporal=float(result.get('temporal_encoder_applied_delta_norm',0.)),
                   native_mesh=float(result.get('mesh_update_norm',0.)))
        records.append(row)
        return result
    with _LOCK:
        if _ACTIVE.get() is not None:raise RuntimeError('nested phase scope')
        tok=_ACTIVE.set(owner);had='learn' in L.__dict__;old=L.__dict__.get('learn');setattr(L,'learn',learn)
        try:yield records
        finally:
            if had:setattr(L,'learn',old)
            else:delattr(L,'learn')
            sl._update_projector=orig_update;_ACTIVE.reset(tok)
