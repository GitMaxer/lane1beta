"""Recurrent FIT-only historical/current margin recovery, no synthetic rows.
All prior successful source-owned trajectories and current actual eventful
rows are constrained by full-vocab margins. Wrong-prefix EOS is never taught.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
if __package__:
 from .margin_solver import solve
else:
 from margin_solver import solve


def _hash(s):
 return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)


@dataclass(frozen=True)
class Observation:
    source:str
    wording:str
    source_pin:str
    session:str
    position:int
    expected_target:int
    actual_selected:int|None
    eventful:bool
    natural_eos:bool
    dtype:str
    width:int
    payload:bytes
    read_sha:str

    @classmethod
    def capture(cls,source,wording,source_pin,session,position,expected_target,actual_selected,eventful,natural_eos,row):
        x=np.asarray(row)
        if x.ndim!=1 or x.dtype not in (np.float32,np.float64) or not np.isfinite(x).all():raise ValueError('actual finite decoder_input row')
        b=x.tobytes();return cls(source,wording,source_pin,session,position,expected_target,actual_selected,eventful,natural_eos,x.dtype.str,len(x),b,sha256(b).hexdigest())

    def array(self):
        if self.dtype not in (np.dtype('float32').str,np.dtype('float64').str) or type(self.width) is not int or self.width<1 or type(self.payload) is not bytes or sha256(self.payload).hexdigest()!=self.read_sha:raise ValueError('invalid actual row receipt')
        a=np.frombuffer(self.payload,dtype=self.dtype)
        if len(a)!=self.width or not np.isfinite(a).all():raise ValueError('malformed actual row bytes')
        return a


@dataclass(frozen=True)
class Expected:
    source:str
    wording:str
    source_pin:str
    teacher_token:int
    prior:bool


@dataclass(frozen=True)
class Panel:
    status:str
    reason:str
    rows:tuple[Observation,...]
    historical:tuple[Observation,...]
    current:tuple[Observation,...]
    missing_current_first:tuple
    missing_current_eos:tuple
    ignored_wrong_prefix:tuple


def _key(r):return r.source,r.wording

def prepare(expected,historical,current,*,eos_id,width):
    """One-content-token dialogue FIT contract; exact source pins mandatory.

    Historical must be prior actually correct nonempty + natural EOS chain.
    Multiple prior successful `historical:<id>` and current `current:<id>`
    sessions retain every actual row; no silent oldest-row eviction.
    Current first row required for every declared wording and each supplied
    current session (`current:<id>`); if any absent or
    eventless, refuse whole repair. Current terminal row used only if actual
    intended content was selected immediately before it. It may currently
    miss EOS (the intended EOS is a valid earned target); wrong-prefix EOS or
    eventless next rows are excluded and explicitly reported as pending.
    """
    expected=tuple(expected);historical=tuple(historical);current=tuple(current)
    if not expected or any(type(e) is not Expected for e in expected) or len({_key(e) for e in expected})!=len(expected):raise ValueError('distinct explicit FIT wording manifest')
    exp={_key(e):e for e in expected}
    for e in expected:
        if not isinstance(e.source,str) or not e.source or not isinstance(e.wording,str) or not e.wording or not _hash(e.source_pin) or type(e.teacher_token) is not int or e.teacher_token<0 or e.teacher_token==eos_id or type(e.prior) is not bool:raise ValueError('explicit current source/teacher receipt')
    # Same source's distinct wording must use same current source proof and
    # teacher; current/source revision requires a different explicit workflow.
    for e in expected:
        if any(o.source==e.source and (o.source_pin,o.teacher_token,o.prior)!=(e.source_pin,e.teacher_token,e.prior) for o in expected):raise ValueError('inconsistent source manifest')
    def checked(rows,session):
        d={}
        for r in rows:
            if type(r) is not Observation or not isinstance(r.session,str) or not (r.session==session or r.session.startswith(session+':') and len(r.session)>len(session)+1) or len(r.session)>256 or _key(r) not in exp or type(r.position) is not int or r.position not in (0,1) or type(r.eventful) is not bool or type(r.natural_eos) is not bool:raise ValueError('actual FIT-only observation receipt')
            e=exp[_key(r)];target=e.teacher_token if r.position==0 else eos_id
            if r.source_pin!=e.source_pin or r.expected_target!=target or r.width!=width or (session=='historical' and not e.prior):raise ValueError('source revision, teacher or row geometry mismatch')
            if (r.actual_selected is not None and (type(r.actual_selected) is not int or r.actual_selected<0)) or (r.position==0 and r.natural_eos):raise ValueError('invalid selected token metadata')
            r.array();k=(_key(r),r.session,r.position)
            if k in d:raise ValueError('duplicate FIT row')
            d[k]=r
        return d
    h=checked(historical,'historical');c=checked(current,'current')
    hist_valid=[];curr_valid=[];missing_first=[];missing_eos=[];ignored=[]
    def done(status,reason):return Panel(status,reason,tuple(hist_valid+curr_valid),tuple(hist_valid),tuple(curr_valid),tuple(missing_first),tuple(missing_eos),tuple(ignored))
    for e in expected:
        if not e.prior:continue
        sessions=sorted({session for key,session,pos in h if key==_key(e)})
        if not sessions:return done('refused','missing_or_unqualified_historical_chain')
        for session in sessions:
            a=h.get((_key(e),session,0));b=h.get((_key(e),session,1))
            if a is None or b is None or not a.eventful or not b.eventful or a.actual_selected!=e.teacher_token or b.actual_selected!=eos_id or not b.natural_eos:return done('refused','missing_or_unqualified_historical_chain')
            hist_valid.extend((a,b))
    for e in expected:
        sessions=sorted({session for key,session,pos in c if key==_key(e)})
        if not sessions:missing_first.append(_key(e));continue
        earned=False
        for session in sessions:
            a=c.get((_key(e),session,0));b=c.get((_key(e),session,1))
            if a is None or not a.eventful or a.actual_selected is None:
                missing_first.append(_key(e) if session=='current' else (*_key(e),session));continue
            curr_valid.append(a)
            if a.actual_selected!=e.teacher_token:
                if b is not None:ignored.append(_key(e) if session=='current' else (*_key(e),session))
            elif b is not None and b.eventful and b.actual_selected is not None:
                curr_valid.append(b);earned=True
        if not earned:missing_eos.append(_key(e))
    if missing_first:return done('refused','missing_eventful_current_first_observation')
    return done('content_recovery_pending_earned_eos' if missing_eos else 'joint_current_rows_available','margin_rows_only')


def fit_recovery(W,panel,*,eos_id,cap,margin=.02,guard=2e-6,exact_historical_control=False,**options):
    """Minimum norm simultaneous global margin solution from committed W.

    `exact_historical_control=False`: old historical/current claims constrain
    only positive full-vocab margins; no exact old logits anchor. Optional
    stricter control preserves historical logits, only if they already
    qualify at requested margin. Current old failed logits are never fixed.
    Returns a candidate only for detached FIT experiment, not final old/new
    retention; if EOS pending, run physical FIT and jointly re-solve from
    the *same committed W* with newly earned rows; never use held labels.
    """
    if type(panel) is not Panel or panel.status=='refused':return dict(status='refused',reason='panel_not_qualified',solve=None)
    w=np.asarray(W)
    if w.ndim!=2 or w.dtype not in (np.float32,np.float64):raise ValueError('actual projector')
    H=np.stack([r.array() for r in panel.historical]) if panel.historical else np.empty((0,w.shape[0]),dtype='f8')
    if exact_historical_control:
        y=np.array([r.expected_target for r in panel.historical]);base=np.concatenate([H.astype('f8')@w[:,i:i+4096].astype('f8') for i in range(0,w.shape[1],4096)],axis=1);other=base.copy();other[np.arange(len(y)),y]=-np.inf
        if len(y) and np.min(base[np.arange(len(y)),y]-other.max(1))<margin:return dict(status='refused',reason='historical_exact_baseline_unqualified',solve=None)
        rows=panel.current;old=H
    else:rows=panel.rows;old=np.empty((0,w.shape[0]),dtype='f8') # explicit vacuous exact-score anchor, not an observation
    X=np.stack([r.array() for r in rows]);y=[r.expected_target for r in rows];earned=[r.position==1 for r in rows]
    result=solve(w,old,X,y,eos_id=eos_id,eventful=[True]*len(rows),earned_eos=earned,margin=margin,guard=guard,cap=cap,scope='fit_only',**options)
    return dict(status=result.status if result.status!='fit_only_candidate' else panel.status,reason=result.reason,solve=result)
