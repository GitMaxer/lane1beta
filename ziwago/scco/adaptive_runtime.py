"""I-02 bounded hierarchical SEM/TDR on the I-01 external-clock BSSC.
Experimental shadow only. No internal chemistry, no action selection, no host writes.
Slots are never recycled within a session. Growth is local recurrence of evidence,
not a claim of reward-qualified structural discovery. REC hook is standalone only.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass, asdict
import copy
import hashlib
import json
import math
import numpy as np
from .shadow_bridge import ShadowMesh, ShadowFrame
from .selection import SelectionStats

@dataclass(frozen=True)
class AdaptiveConfig:
    level1: int = 8
    level2: int = 4
    window1: int = 5
    window2: int = 16
    trace_limit: int = 32
    event_limit: int = 8
    candidate_limit: int = 128
    support: float = 2.2
    grow: bool = True
    tdr: bool = True
    hierarchy: bool = True
    selection: str = "legacy"
    sketch_bins: int = 1024
    min_lift: float = .04
    min_trials: int = 12
    sem_release_power: float = 1.0  # I-07: explicit, opt-in receptor qualification

def adaptive_identity(a):
    """Preserve fingerprints of historical configurations with default behavior."""
    d=asdict(a)
    if a.sem_release_power==1.0:d.pop("sem_release_power")
    return d

@dataclass
class Engram:
    slot: int
    pair: tuple
    weight: float = 2.1
    stability: float = 0.
    utility: float = 0.
    voltage: float = 0.
    refractory: int = 0
    uses: int = 0

class AdaptiveMesh(ShadowMesh):
    def __init__(self,cfg,edges,*,adaptive,stream_ids,pairs=(),recurrent=(),population_zones=None,start_tick=0):
        a=adaptive
        if not isinstance(a,AdaptiveConfig) or any(type(v) is not int or v<1 for v in (a.level1,a.level2,a.window1,a.window2,a.trace_limit,a.event_limit,a.candidate_limit)) or not math.isfinite(a.support) or a.support<=0:
            raise ValueError('invalid adaptive budget')
        if a.selection not in ("legacy","repeat","predictive") or type(a.sketch_bins) is not int or not 16<=a.sketch_bins<=65536 or not math.isfinite(a.min_lift) or not 0<=a.min_lift<=1 or type(a.min_trials) is not int or a.min_trials<1:
            raise ValueError("invalid selection settings")
        if type(a.sem_release_power) not in (int,float) or not math.isfinite(a.sem_release_power) or not .25<=a.sem_release_power<=1.:
            raise ValueError("invalid SEM receptor power")
        self.adaptive=a; self.base_width=cfg.populations-a.level1-a.level2
        if self.base_width<2: raise ValueError('need two base ports')
        edges,pairs,recurrent=tuple(edges),tuple(pairs),tuple(recurrent)
        if any(e.target>=self.base_width for e in edges+recurrent):
            raise ValueError('reserved SEM slots cannot receive fixed contacts')
        super().__init__(cfg,edges,stream_ids=stream_ids,pairs=pairs,recurrent=recurrent,population_zones=population_zones,start_tick=start_tick)
        self._graph_id=hashlib.sha256((self._graph_id+json.dumps(adaptive_identity(a),sort_keys=True)).encode()).hexdigest()
        self.banks=[dict(contacts=[{},{}],candidates=[OrderedDict(),OrderedDict()],traces=[deque(maxlen=a.trace_limit),deque(maxlen=a.trace_limit)],previous=(),credit={},pending=None,last_receipt=-1,updates=0,probes=0,growth=0,blocked=0,spikes=[0,0],selection=[SelectionStats.create(cfg.populations,a.sketch_bins) for _ in range(2)] if a.selection!='legacy' else [],validation=[{},{}],admissions=0,evictions=0) for _ in self.stream_ids]
        self.imported_memory=False

    def snapshot(self):
        s=super().snapshot();s['adaptive']=copy.deepcopy(self.banks);s['imported_memory']=self.imported_memory;return s

    def restore(self,state):
        # Private, trusted in-process snapshots only, not a checkpoint loader.
        banks=copy.deepcopy(state['adaptive'])
        if len(banks)!=len(self.banks):raise ValueError('adaptive stream count')
        super().restore(state);self.banks=banks;self.imported_memory=state.get("imported_memory",False)

    def _select(self,inputs,tick):
        # Deterministic rotating selection; bounded work even for dense host frames.
        if len(inputs)<=self.adaptive.event_limit:return inputs
        k=tick%len(inputs);return (inputs[k:]+inputs[:k])[:self.adaptive.event_limit]

    def _level(self,bank,level,inputs,tick,act,zones,learn):
        a=self.adaptive; win=(a.window1,a.window2)[level]; limit=(a.level1,a.level2)[level]
        start=self.base_width+(a.level1 if level else 0)
        tr=bank['traces'][level]; contacts=bank['contacts'][level]; cache=bank['candidates'][level]
        while tr and tick-tr[0][0]>win:tr.popleft()
        observed={}
        # BSSC uses unmodified host actuation; only SEM receptors transform release.
        # Past release is stored at event time, never recomputed from future chemistry.
        release_now=act.release if a.sem_release_power==1. else np.power(act.release,a.sem_release_power)
        inputs=self._select(tuple(inputs),tick)
        if a.tdr:
            for old,src,release in tr:
                for dst in inputs:
                    if src==dst or old>=tick:continue
                    bank['probes']+=1
                    q=release*float(release_now[zones[dst]])*math.exp(-(tick-old)/(2*win))
                    if q>=.18:observed[src,dst]=max(q,observed.get((src,dst),0.))
        out=[]
        for k,c in contacts.items():
            if c.refractory:
                c.refractory-=1;c.voltage=0.;continue
            zone=zones[c.slot];q=observed.get(k,0.)
            c.voltage=float(np.clip(.4*c.voltage+c.weight*q*act.coincidence[zone],0,4))
            if c.voltage>=act.threshold[zone]:
                out.append(c.slot);c.voltage=0.;c.refractory=1;c.uses+=1
                bank['credit'][c.slot]=(tick,q);bank['spikes'][level]+=1
        if learn and a.grow and a.selection!="legacy":
            self._selective_growth(bank,level,inputs,observed,tick,start,limit)
        elif learn and a.grow and len(contacts)<limit:
            for k,q in observed.items():
                if k in contacts:continue
                previous=cache.pop(k,None)
                support=q+(previous[0]*math.exp(-(tick-previous[1])/500) if previous else 0.)
                cache[k]=(support,tick)
                if support>=a.support:
                    contacts[k]=Engram(start+len(contacts),k);bank['growth']+=1;cache.pop(k)
                    if len(contacts)>=limit:
                        cache.clear();break
                while len(cache)>a.candidate_limit:cache.popitem(last=False)
        elif learn and a.grow and any(k not in contacts for k in observed):bank['blocked']+=1
        for s in inputs:tr.append((tick,s,float(release_now[zones[s]])))
        return tuple(sorted(out))

    def _selective_growth(self,bank,level,inputs,observed,tick,start,limit):
        a=self.adaptive; contacts=bank['contacts'][level];cache=bank['candidates'][level]
        if len(contacts)>=limit:
            if any(k not in contacts for k in observed):bank['blocked']+=1
            return
        stats=bank['selection'][level]
        # A prior source is exposed even if there is no qualified matching target.
        past={src for old,src,release in bank['traces'][level] if old<tick and release>=.18}
        stats.observe(past,inputs,observed)
        # One bounded union per tick; sketch admits recurring pairs even after eviction.
        eligible={k for k in observed if k not in contacts and stats.estimate(k)>=1.5}
        pool=set(cache)|eligible
        ranked=sorted(pool,key=lambda k:(-stats.priority(k,a.selection),-stats.estimate(k),k))[:a.candidate_limit]
        keep=set(ranked);bank['evictions']+=len(set(cache)-keep)
        bank['admissions']+=len(keep-set(cache))
        new=OrderedDict(); validation={}; prior=bank["validation"][level];current=set(inputs)
        for k in ranked:
            old=cache.get(k);q=observed.get(k,0.)
            if old is None and not q:continue
            # Only actual observations during residency count toward growth, never sketch mass.
            if q:
                support=q+(old[0]*math.exp(-(tick-old[1])/500) if old else 0.)
                value=(support,tick)
            else:value=old
            # Exact post-admission evidence; the approximate sketch never supplies hits.
            trials,hits,background,total=prior.get(k,(0,0,0,0))
            trials+=int(k[0] in past);hits+=int(bool(q));background+=int(k[1] in current);total+=1
            exact_lift=hits/(trials+4.)-background/(total+4.)
            confirmed=a.selection=='repeat' or (trials>=a.min_trials and hits>=5 and exact_lift>=a.min_lift)
            if q and value[0]>=a.support and confirmed:
                contacts[k]=Engram(start+len(contacts),k);bank['growth']+=1
                if len(contacts)>=limit:
                    new.clear();validation.clear();break
            else:
                new[k]=value
                if a.selection=="predictive":validation[k]=(trials,hits,background,total)
        bank['candidates'][level]=new;bank["validation"][level]=validation

    def step(self,spikes_by_zone,act,*,stream_ids,learn=True):
        state=self.snapshot()
        try:
            f=super().step(spikes_by_zone,act,stream_ids=stream_ids)
            result=f.activity.copy();rates=f.output_rate.copy()
            for i,(bank,compiler) in enumerate(zip(self.banks,self._streams)):
                zones=compiler.population_zones
                l2=self._level(bank,1,bank['previous'],f.tick_id,act,zones,learn) if self.adaptive.hierarchy else ()
                l1=self._level(bank,0,tuple(np.flatnonzero(result[i,:self.base_width]).tolist()),f.tick_id,act,zones,learn)
                bank['previous']=l1
                for slot in l1+l2:result[i,slot]=1
                # The combined binary fabric is the recurrent state for the next tick.
                compiler.last=result[i].copy()
                for z in range(self.cfg.zones):
                    mask=zones==z
                    if mask.any():rates[i,z]=result[i,mask].mean()
                bank['credit']={s:v for s,v in bank['credit'].items() if f.tick_id-v[0]<=32}
            result.setflags(write=False);rates.setflags(write=False)
            return ShadowFrame(f.tick_id,result,f.input_rate,rates)
        except BaseException:
            self.restore(state);raise

    def commit_action(self,stream_id,ident):
        """Standalone experimental REC boundary; caller supplies a committed action ID.
        No host action hook exists yet. One pending receipt per stream, bounded credit.
        """
        b=self.banks[self.stream_ids.index(stream_id)]
        if type(ident) is not int or ident<=b['last_receipt'] or b['pending'] is not None or self.next_tick<=self.start_tick:
            raise ValueError('invalid or duplicate committed action')
        b['pending']=(ident,self.next_tick-1,copy.deepcopy(b['credit']));b['last_receipt']=ident;b['credit'].clear()

    def outcome(self,stream_id,ident,reward):
        b=self.banks[self.stream_ids.index(stream_id)];p=b['pending']
        if p is None or p[0]!=ident or not math.isfinite(reward) or not -1<=reward<=1:raise ValueError('invalid or duplicate outcome')
        for contacts in b['contacts']:
            for c in contacts.values():
                if c.slot not in p[2]:continue
                t,q=p[2][c.slot];credit=q*math.exp(-.01*(self.next_tick-1-t))
                c.weight=float(np.clip(c.weight+.04*reward*credit/(1+3*c.stability),1.5,2.5))
                c.stability=float(np.clip(.995*c.stability+.02*max(reward,0)*credit,0,1))
                c.utility=.95*c.utility+.05*reward;b['updates']+=1
        b['pending']=None

    def graph(self):
        return [[dict(level=l,slot=c.slot,pair=list(k),weight=c.weight,stability=c.stability,utility=c.utility) for l,cs in enumerate(b['contacts']) for k,c in sorted(cs.items(),key=lambda x:x[1].slot)] for b in self.banks]

    def graph_digest(self):
        return hashlib.sha256(json.dumps(self.graph(),sort_keys=True,allow_nan=False).encode()).hexdigest()

    def report(self):
        return dict(base_width=self.base_width,reserved=[self.adaptive.level1,self.adaptive.level2],graph=self.graph(),graph_digest=self.graph_digest(),streams=[dict(contacts=[len(c) for c in b['contacts']],candidates=[len(c) for c in b['candidates']],traces=[len(t) for t in b['traces']],**{k:b[k] for k in ('growth','blocked','probes','spikes','updates','admissions','evictions')}) for b in self.banks])
