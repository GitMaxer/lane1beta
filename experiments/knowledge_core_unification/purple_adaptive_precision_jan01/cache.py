"""Bounded geometry-only precision tier, source authority remains persistent gate.
No content retained in selector. Transition never changes layout or M.
"""
from collections import Counter
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter_ns
from sys import getsizeof
import numpy as np
from ..hkb.contract import require,encode
from ..purple_integer_residual_jan01.decoder import IntegerCache,Layout,Forward,Factor,digest,work_model
from ..purple_shared_basis_jan01.codec import layout_key
from ..purple_incremental_factor_jan01.factor import Bounds
from ..purple_native_gram_jan01.kernel import full_native
from ..purple_derived_gram_jan01.gram import gram_digest,direct_gram
from ..purple_geometry_ledger_jan01.ledger import GuardedPair,META_CHARGE
from ..purple_adaptive_lu_jan01.lu import RowCache
from ..purple_pooled_geometry_jan01.pool import CheapDemand,TOTAL,WORK,META,DEMAND
from ..purple_packed_factor_jan01.cache import Cache as Prior,Pool as PriorPool
from ..purple_packed_factor_jan01.factor import Packed
from ..purple_packed_factor_jan01.inverse import Checked
WINDOW=16
RANK_MIN=64
@dataclass(frozen=True,slots=True)
class Policy:
    mode:str
    up256:int=48
    up512:int=48
    def __post_init__(self):require(self.mode in ('pressure','downgrade','tier')and all(type(x)is int and 8<=x<=256 for x in (self.up256,self.up512)),'fixed validated precision tier')

def budget_estimate(ss,w,seed,k):
    n=sum(s.mask.bit_count()for s in ss);r=2*n
    l=len(ss)*w//8+6*n+len(encode([w,seed,tuple(s.key for s in ss),n,k]))+64
    # Encoded key strings exist as immutable Python objects in actual Layout.
    # Conservative selector metadata; exact independent ledger remains final.
    extra=2400+160*len(ss)+sum(getsizeof(s.key)for s in ss)
    return (k,r,w,l+extra+4*r*(r+1),l+extra+2*r*(r+1))
class Cache(Prior):
    def __init__(self,budget,pair_budget,work,policy):
        super().__init__(budget,pair_budget,work,64);require(pair_budget==0 and type(policy)is Policy,'explicit zero pair reserve adaptive experiment');self.policy_tier=policy;self.history=[];self.pressure='fit64';self.relax=0;self.streak_key='';self.streak=0;self.phase='idle';self.remaining=0;self.suppressed=False
    def reset_history(self):self.history.clear();self.pressure='fit64';self.relax=0;self.streak_key='';self.streak=0
    def begin_scope(self,phase):require(self.phase=='idle'and phase in('read','source'),'single controlled precision scope');self.phase=phase;self.remaining=1
    def end_scope(self):self.phase='idle';self.remaining=0
    def recent(self):
        unique={i[0]:i for i in self.history};freq=Counter(i[0]for i in self.history);hot={k:v for k,v in unique.items()if freq[k]>=2};return unique,hot,freq
    def observe(self,row):
        if self.phase!='read':return
        self.history.append(row);del self.history[:-WINDOW]
        k=row[0]
        if self.streak_key==k:self.streak+=1
        else:self.streak_key=k;self.streak=1
        u,hot,f=self.recent();cap=min(self.factor_budget,self.budget-META_CHARGE-8192);a=sum(v[3]for v in u.values());b=sum(v[4]for v in u.values());new='fit64'if a<=.94*cap else 'fit32'if b<=.94*cap else'overflow';order={'fit64':0,'fit32':1,'overflow':2}
        if order[new]>order[self.pressure]:self.pressure=new;self.relax=0;self.stats['pressure_escalations']+=1
        elif order[new]<order[self.pressure]:
            target=a if new=='fit64'else b
            self.relax=self.relax+1 if target<=.88*cap else 0
            if self.relax>=4:self.pressure=new;self.relax=0;self.stats['pressure_relaxations']+=1
        else:self.relax=0
        self.stats['pressure_'+self.pressure]+=1
    def decision(self,row):
        k,r,w,_,_=row
        if r<RANK_MIN:return 64,False
        if self.pressure=='fit32':return 32,False
        if self.pressure=='overflow':
            u,hot,f=self.recent();cap=min(self.factor_budget,self.budget-META_CHARGE-8192);hotfits=bool(hot)and sum(v[4]for v in hot.values())<=.94*cap
            if hotfits and k in hot:return 32,False
            if self.policy_tier.mode=='tier'and hotfits and self.phase=='read' and k not in hot and all(v in self.entries for v in hot):return 64,True
        return 64,False
    def transition_work(self,old,new=None):
        # Old/new are transient geometry only. Account whole extra Gram,
        # pack, current solver bound, and retained old/new candidates.
        l=old.layout;need=work_model(l)+32*l.r*l.r+65536+2*old.bytes();need+=0 if new is None else work_model(new.layout)+32*new.layout.r*new.layout.r+65536+2*new.bytes();need=max(need,self.manager.active_work+work_model(l)+32*l.r*l.r+65536+2*old.bytes());self.stats['transition_work_peak']=max(self.stats['transition_work_peak'],need);require(need<=self.work,'tier transition known workspace cap');return need
    def change(self,k,old,precision,new=None):
        require(self.remaining==1 and k in self.entries and self.entries[k] is old and type(old)is Packed and old.intact()and old.precision!=precision,'one pinned tier transition per scope');self.remaining=0;t=perf_counter_ns();self.stats['tier_transition_attempts']+=1;self.transition_work(old,new);l=old.layout
        # No source raw data. Independently exact current Gram equals old pin.
        if old.precision==64 and precision==32:
            G=direct_gram(l)if old.direct else full_native(l)[0];require(gram_digest(G,l)==old.gram_sha,'old exact Gram pin');f=Factor(l,old.lower,old.condition,old.direct,old.parent);b=Bounds(l.signature,old.parent,old.low,old.high,'full',digest([l.signature,old.parent.hex(),old.low,old.high,'full']));require(b.valid(f),'old original full factor pin');z=self.pack_current(f,b,G,32)
        else:
            f,b,G=self.full_current(l);require(gram_digest(G,l)==old.gram_sha,'same current geometry Gram');z=self.pack_current(f,b,G,64)
        require(z.precision==precision and z.gram_sha==old.gram_sha and z.layout.signature==k and z.intact()and z.parent==old.parent,'exact tier candidate proof')
        self.stats['tier_transition_ns']+=perf_counter_ns()-t
        return z
    def replace(self,k,old,z,oldest=False):
        # Only commit a single replacement when modeled and actual charge
        # including insertion growth fit. Never evict another page for upgrade.
        c=self.entries;cost=c._value(k,z);growth=2*(getsizeof(c)+getsizeof(c.charges))+2048;require(self.manager.charged()-c.charges[k]+cost+growth<=self.manager.total and self.bytes-old.bytes()+z.bytes()<=self.factor_budget,'tier replacement same actual cap')
        observed=self.observer;v=c.pop(k);self.bytes-=v.bytes();c[k]=z;self.bytes+=z.bytes();self.stats['peak_factor_bytes']=max(self.stats['peak_factor_bytes'],self.bytes)
        if oldest:c.move_to_end(k,last=False)
        if observed is not None:observed(z,'downgrade'if z.precision==32 else 'upgrade')
        self.stats['tier_downgrades'if z.precision==32 else'tier_upgrades']+=1
    def store(self,k,z):
        if self.policy_tier.mode!='pressure'and self.remaining and not self.suppressed and self.pressure in('fit32','overflow')and z.precision==32:
            c=self.entries;cost=c._value(k,z);growth=2*(getsizeof(c)+getsizeof(c.charges))+2048
            if self.bytes+z.bytes()>self.factor_budget or self.manager.charged()+cost+growth>self.manager.total:
                u,hot,f=self.recent();candidates=[(key,v)for key,v in c.items()if v.precision==64 and not v.direct and v.layout.r>=RANK_MIN and (key in hot or self.pressure=='fit32')]
                if candidates:
                    key,old=max(candidates,key=lambda kv:(len(kv[1].lower),-list(c).index(kv[0])))
                    try:candidate=self.change(key,old,32,z);self.replace(key,old,candidate,True)
                    except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):
                        self.stats['tier_transition_refused']+=1
                        if self.manager.retired:raise
        return super().store(k,z)
    def get(self,ss,w,seed):
        self.manager.guard();k=layout_key(ss,w,seed);row=budget_estimate(ss,w,seed,k);self.observe(row);precision,bypass=self.decision(row);z=self.entries.get(k)
        if z is not None:
            if type(z)is Packed and z.intact()and z.layout.signature==k:
                # Upgrade only after observed uninterrupted hot same geometry;
                # solve-cost bound frozen from independent development.
                if self.policy_tier.mode=='tier'and self.phase=='read'and self.remaining and self.pressure=='fit64'and z.precision==32 and not z.direct and self.streak>=(self.policy_tier.up256 if w==256 else self.policy_tier.up512):
                    try:candidate=self.change(k,z,64);self.replace(k,z,candidate);z=candidate
                    except (ValueError,TypeError,AttributeError,OSError,np.linalg.LinAlgError,OverflowError):
                        self.stats['tier_transition_refused']+=1
                        if self.manager.retired:raise
                z=self.entries.pop(k);self.entries[k]=z;self.stats['hits']+=1;self.stats['fp'+str(z.precision)+'_hits']+=1;return Forward(z.layout,self),Checked(z,self),z.condition
            self.entries.pop(k);self.bytes-=z.bytes();self.stats['invalid']+=1
        l=Layout.from_slots(ss,w,seed);t=perf_counter_ns();f,b,G=self.full_current(l);z=self.pack_current(f,b,G,precision);self.stats['builds']+=1;self.stats['factor_ns']+=perf_counter_ns()-t
        if self.observer is not None:self.observer(z,'bypass'if bypass else'build')
        if bypass:self.stats['tier_bypass']+=1
        else:self.store(k,z)
        return Forward(l,self),Checked(z,self),z.condition
    def replace_fp64(self,k,f,b,G):
        self.suppressed=True
        try:return super().replace_fp64(k,f,b,G)
        finally:self.suppressed=False
    def accounting(self):return super().accounting()|dict(pressure=self.pressure,history_entries=len(self.history),streak=self.streak,tier=self.policy_tier.mode,upgrade_threshold=[self.policy_tier.up256,self.policy_tier.up512])
class Pool(PriorPool):
    def __init__(self,gate,policy):
        original=gate.cache;require(type(original)is IntegerCache and original.budget==TOTAL and original.work==WORK and original.pairs.budget==0,'same actual geometry cap zero pair reserve');self.opened=True;self.thread=get_ident();self.retired=False;self.reason='';self.calls=0;self.maps=[];self.last_actual=0;self.total=TOTAL;self.stats=Counter();self.rows=RowCache(0);self.demand=CheapDemand();c=Cache(original.budget,0,original.work,policy);p=GuardedPair(0);c.pairs=p;c.manager=p.manager=self;c.entries=self.make(c,'factor');p.entries=self.make(p,'pair');self.rows.rows=self.make(self.rows,'row');self.demand.rows=self.make(self.demand,'demand');gate.cache=c;self.common=c;self.policy=();self.work=WORK;self.extra_meta=None;self.active_work=0;self.dreserve=DEMAND;self.row_max=TOTAL-META-DEMAND-(128<<10);self.rows.budget=self.row_max;self.balance();self.deep_audit();self.opened=False
