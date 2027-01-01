"""Detached exact snapshot materialization of shared source/fact evidence."""
from dataclasses import dataclass
from types import MappingProxyType
from collections import defaultdict
import os,threading,hashlib
import proposal as p
import panel as rp
from pilot_scope import Registry,LiteralOccurrence
from native_flat_scope import require
METHODS=(Registry.current,Registry.add,Registry.revoke,p.FactSlotRegistry._valid,p.FactSlotRegistry._qualify,p.FactSlotRegistry.observe)
def methods_ok():
    return METHODS==(Registry.current,Registry.add,Registry.revoke,p.FactSlotRegistry._valid,p.FactSlotRegistry._qualify,p.FactSlotRegistry.observe)
def identity():return (os.getpid(),threading.get_ident(),p.task())
def span(r):return(r.scope,r.source_id,r.revision,r.start,r.end)
def digest(b):return hashlib.sha256(b).hexdigest()

@dataclass(frozen=True,slots=True)
class OccurrenceWindow:
    registry:object;epoch:int;owner:tuple;maps:tuple;lengths:tuple;keys:object
    @classmethod
    def build(cls,reg):
        require(type(reg)is Registry and methods_ok(),'exact source registry type and pinned methods')
        owner=identity();epoch=reg.epoch;maps=(reg._occ,reg._source,reg._revoked);lengths=tuple(len(x)for x in maps);spans=defaultdict(set)
        for k,r in reg._occ.items():
            require(type(r)is LiteralOccurrence and k==r.occurrence_id,'canonical actual source occurrence')
            if k not in reg._revoked:spans[span(r)].add(r.key)
        out=cls(reg,epoch,owner,maps,lengths,MappingProxyType({k:frozenset(v)for k,v in spans.items()}));out.check();return out
    def check(self):
        r=self.registry
        require(identity()==self.owner and methods_ok()and r.epoch==self.epoch and all(a is b for a,b in zip(self.maps,(r._occ,r._source,r._revoked)))and tuple(len(x)for x in self.maps)==self.lengths,'stale or foreign source occurrence view')
    def current(self,r,*,exact_identity=False):
        self.check();reg=self.registry
        keep=(type(r)is LiteralOccurrence and (reg._occ.get(r.occurrence_id)is r if exact_identity else reg._occ.get(r.occurrence_id)==r)and r.occurrence_id not in reg._revoked and reg._source.get((r.scope,r.source_id))==(r.revision,r.raw_sha))
        ok=bool(keep and self.keys.get(span(r))==frozenset((r.key,)))
        self.check();return ok

def valid_fact(w,o):
    if type(o)is not p.FactObservation:return False
    g,r,c=o.receipts
    return (all(w.current(x,exact_identity=True)for x in o.receipts) and p._same_raw(o.receipts)and g.scope==rp.SCOPE
            and(g.role,r.role,c.role)==('giver','receiver','context')and(g.source_class,r.source_class,c.source_class)==('person','person','place')
            and g.identity!=r.identity and o.status in ('positive','negative','unknown')and type(o.annotation_id)is str and 0<len(o.annotation_id)<=256 and type(o.group)is str and 0<len(o.group)<=256)

def evidence(pos,neg):
    if len(pos)>1 or any(k in neg for k in pos):status='CONFLICT'
    elif not pos:status='UNKNOWN'
    else:
        rows=next(iter(pos.values()))
        independent=any(a.group!=b.group and a.giver.source_id!=b.giver.source_id and a.giver.raw_sha!=b.giver.raw_sha for i,a in enumerate(rows)for b in rows[i+1:])
        status='QUALIFIED'if independent else 'INSUFFICIENT'
    allrows=[o for rows in (*pos.values(),*neg.values())for o in rows]
    proof=tuple(sorted((o.annotation_id,o.group,o.giver.source_id,o.giver.revision,o.giver.raw_sha,o.status)for o in allrows))
    return status,digest(repr(proof).encode())

@dataclass(frozen=True,slots=True)
class FactEvidenceWindow:
    facts:object;fact_epoch:int;source:OccurrenceWindow;query:OccurrenceWindow;owner:tuple;obs:object;obs_len:int;slots:object
    @classmethod
    def build(cls,facts,query):
        require(type(facts)is p.FactSlotRegistry and methods_ok(),'pinned shared fact registry');facts._check();p._pins()
        f=OccurrenceWindow.build(facts.sources);q=OccurrenceWindow.build(query);epoch=facts.epoch;obs=facts._obs;groups={}
        for o in obs.values():
            if not valid_fact(f,o)or o.status=='unknown':continue
            g,r,c=o.receipts
            for src,dst in ((g,r),(r,g)):
                slot=(src.key,c.identity,'partner');pos,neg=groups.setdefault(slot,(defaultdict(list),defaultdict(list)))
                target=pos if o.status=='positive'else neg;target[dst.key].append(o)
        out=cls(facts,epoch,f,q,identity(),obs,len(obs),MappingProxyType({k:evidence(*v)for k,v in groups.items()}));out.check();return out
    def check(self):
        r=self.facts;r._check();require(identity()==self.owner and methods_ok()and r.epoch==self.fact_epoch and r._obs is self.obs and len(self.obs)==self.obs_len and r.sources is self.source.registry,'stale or foreign fact evidence window')
        self.source.check();self.query.check()
    def qualify(self,cue,context,operation):
        self.check()
        if not(self.query.current(cue,exact_identity=True)and self.query.current(context,exact_identity=True)and cue.scope==rp.SCOPE and cue.role in rp.ROLES and cue.source_class=='person' and context.role=='context' and context.source_class=='place' and p._same_raw((cue,context)))or operation!='partner':
            out=('NO_SOURCE',None,digest(b'no_source'))
        else:
            slot=(cue.key,context.identity,operation);status,h=self.slots.get(slot,('UNKNOWN',digest(repr(()).encode())));out=(status,slot,h)
        self.check();return out
