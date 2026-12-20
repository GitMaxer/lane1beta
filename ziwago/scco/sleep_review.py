"""Bounded cold review scheduler for confirmed experience; no live host mutation.
The caller supplies actual committed host observations and archived real records.
A tick budget meters replay only (not head-fitting CPU time). A proposal never
changes the scout, host, or existing decoder. A new review requires new evidence.
"""
from dataclasses import dataclass,asdict
import hashlib,json,math,os,tempfile
from pathlib import Path
import numpy as np
from .availability import AvailabilityReplay,exposure_by_slot,qualified_choose
from .functional_credit import PredictionLedger
from .memory_checkpoint import canonical,fingerprint
from .shadow_bridge import local_actuation_from_host
from types import SimpleNamespace

@dataclass(frozen=True)
class ReviewPolicy:
    capacity:int=32
    max_ticks:int=8192
    replenish:int=4
    min_release:float=.65
    max_records:int=256
    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in (self.capacity,self.max_ticks,self.replenish,self.max_records)) or not math.isfinite(self.min_release) or not 0<=self.min_release<=1:raise ValueError('invalid review policy')

class SleepReview:
    def __init__(self,scout,policy=ReviewPolicy()):
        # Also validate frozen independent graph compatibility (no live hierarchy).
        AvailabilityReplay.from_scout(scout)
        self.identity=self._identity(scout);self.slots=sorted(c.slot for c in scout.banks[0]['contacts'][0].values());self.policy=policy
        if len(self.slots)>policy.capacity:raise ValueError('review capacity exceeded')
        self.pending=self.slots.copy();self.selected=[];self.last_tick=None;self.phase=None;self.release=0.;self.credit=policy.max_ticks;self.last_evidence=-1;self.attempts=0;self.charged=0
    @staticmethod
    def _identity(scout):return hashlib.sha256(canonical([fingerprint(scout),scout.graph_digest(),scout.start_tick])).hexdigest()
    def observe_host(self,tick,phase,release):
        if type(tick) is not int or tick<0 or (self.last_tick is not None and tick!=self.last_tick+1) or phase not in ('awake','nrem','rem') or not math.isfinite(release) or not 0<=release<=1:raise ValueError('invalid/discontinuous committed host observation')
        self.last_tick=tick;self.phase=phase;self.release=float(release)
        if phase=='nrem':self.credit=min(self.policy.max_ticks,self.credit+self.policy.replenish)
    def review(self,scout,spikes,zone_state,ticks,records,fit_end,classes,budget,*,last=False,l2=.1):
        if self._identity(scout)!=self.identity:raise ValueError('scout identity changed')
        if not self.pending:return {'status':'complete'}
        if self.phase!='nrem' or self.release<self.policy.min_release:return {'status':'physiology_blocked'}
        # No record can straddle the observed committed host clock. A repeat
        # over the same outcomes is forbidden even if the physiological gate changes.
        t=np.asarray(ticks);sp=np.asarray(spikes);ch=np.asarray(zone_state);r=tuple(records)
        if t.ndim!=1 or not np.issubdtype(t.dtype,np.integer) or not len(t) or t[0]!=scout.start_tick or np.any(np.diff(t)!=1) or len(t)!=len(sp) or len(t)!=len(ch) or t[-1]>self.last_tick or not 0<fit_end<len(r)<=self.policy.max_records:raise ValueError('invalid review evidence')
        if len(t)>self.policy.max_ticks:return {'status':'history_too_long'}
        prev=0
        for x in r:
            a,b,e,y=(x[k] for k in ('begin','prefix_end','end','target'))
            if any(type(z) is not int for z in (a,b,e,y)) or not prev<=a<b<e<=len(t) or not 0<=y<classes or b-a>256:raise ValueError('invalid committed record')
            prev=e
        if prev!=len(t):raise ValueError('replay must end at last confirmed outcome')
        watermark=int(t[prev-1])
        if watermark<=self.last_evidence:return {'status':'no_new_evidence'}
        if self.credit<len(t):return {'status':'budget_blocked'}
        # Charge before work. Failures do not refund attempted work and may be
        # retried only with new evidence. Source graph never changes.
        self.credit-=len(t);self.charged+=len(t);self.attempts+=1;self.last_evidence=watermark
        net=AvailabilityReplay.from_scout(scout)
        rows,op,q=map(np.stack,zip(*(net.observe(x[:,None,:],local_actuation_from_host(SimpleNamespace(tick_id=int(k),zone_state=c))) for x,c,k in zip(sp,ch,t))))
        ledger=PredictionLedger(rows.shape[1],classes,len(r))
        for i,x in enumerate(r):
            a,b,e=x['begin'],x['prefix_end'],x['end'];ledger.commit(i,int(t[b-1]),rows[b-1:b] if last else rows[a:b]);ledger.resolve(i,int(t[e-1]),x['target'])
        evidence=list(ledger.receipts);fit,val=evidence[:fit_end],evidence[fit_end:]
        fex,vex=(exposure_by_slot(rows,op,q,g,self.slots,last=last) for g in (r[:fit_end],r[fit_end:]))
        proposal=qualified_choose(fit,val,scout.base_width,self.slots,budget,classes,fex,vex,l2=l2)
        self.pending=list(proposal['deferred']);self.selected=list(proposal['selected'])
        return {'status':'reviewed','replay_ticks':len(t),'proposal':proposal,'remaining_credit':self.credit,'fit_exposure':{k:asdict(v) for k,v in fex.items()},'validation_exposure':{k:asdict(v) for k,v in vex.items()}}
    def state(self):
        return dict(schema=1,identity=self.identity,policy=asdict(self.policy),slots=self.slots.copy(),pending=self.pending.copy(),selected=self.selected.copy(),last_tick=self.last_tick,phase=self.phase,release=self.release,credit=self.credit,last_evidence=self.last_evidence,attempts=self.attempts,charged=self.charged)
    def save(self,path):
        p=self.state();data=canonical({'payload':p,'sha256':hashlib.sha256(canonical(p)).hexdigest()});path=Path(path);fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    @classmethod
    def load(cls,scout,path):
        with open(path,'rb') as f:data=f.read(65537)
        if len(data)>65536:raise ValueError('review file too large')
        d=json.loads(data);p=d['payload'];
        if d['sha256']!=hashlib.sha256(canonical(p)).hexdigest() or p['schema']!=1:raise ValueError('review checksum/schema')
        obj=cls(scout,ReviewPolicy(**p['policy']))
        if p['identity']!=obj.identity or p['slots']!=obj.slots or set(p)!=set(obj.state()):raise ValueError('review graph mismatch')
        for name in ('pending','selected'):
            a=p[name]
            if not isinstance(a,list) or any(type(x) is not int or x not in obj.slots for x in a) or len(set(a))!=len(a):raise ValueError('invalid queue slots')
        if set(p['pending'])&set(p['selected']):raise ValueError('overlapping status')
        for k,lo in [('credit',0),('last_evidence',-1),('attempts',0),('charged',0)]:
            if type(p[k]) is not int or p[k]<lo:raise ValueError('invalid counter')
        if p['credit']>obj.policy.max_ticks or p['charged']<p['attempts'] or (p['attempts']==0)!=(p['last_evidence']==-1):raise ValueError('invalid counters')
        tick=p['last_tick'];phase=p['phase'];release=p['release']
        if (tick is None and (phase is not None or p['last_evidence']!=-1)) or (tick is not None and (type(tick) is not int or tick<0 or phase not in ('awake','nrem','rem') or p['last_evidence']>tick)) or type(release) not in (int,float) or not math.isfinite(release) or not 0<=release<=1:raise ValueError('invalid host observation')
        for k in ('pending','selected','last_tick','phase','release','credit','last_evidence','attempts','charged'):setattr(obj,k,p[k])
        return obj
