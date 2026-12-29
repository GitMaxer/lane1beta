"""Source-pinned detached exact slot candidate index; no answer output."""
import contextlib,hashlib,inspect,textwrap,types
from collections import defaultdict
from pathlib import Path
import relational_fact_proposal as lp
SHA='93b2a5d20a6b7cdb1ab20f32d176bec59403c6286def39618bb8555b52017848'
ORIGINAL=lp.FactSlotRegistry._qualify
def req(v,m):
    if not v:raise ValueError(m)
class SlotIndex:
    def __init__(self,registry):
        req(type(registry)is lp.FactSlotRegistry and hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest()==SHA and lp.FactSlotRegistry._qualify is ORIGINAL,'exact common qualifier')
        registry._check();self.registry=registry;self._snapshot=None;self._buckets={};self.rebuilds=0;self.probes=0;self.examined=0;self._active=False
        source=textwrap.dedent(inspect.getsource(ORIGINAL))
        needle='for o in self._obs.values():'
        req(source.count(needle)==1,'exact qualifier seam')
        src=source.replace(needle,'for o in _slot_candidates(self,cue,context):')
        ns=dict(vars(lp),_slot_candidates=self._candidates)
        exec(compile(src,'<exact fact qualifier with structural candidate index>','exec'),ns)
        self._query=types.MethodType(ns['_qualify'],registry);self.source_pin=hashlib.sha256(src.encode()).hexdigest()
    def _candidates(self,registry,cue,context):
        req(registry is self.registry,'foreign qualifier')
        registry._check()
        req(type(registry._obs)is dict and len(registry._obs)<=registry.cap,'bounded actual observation inventory')
        snap=[]
        for annotation,o in registry._obs.items():
            req(type(o)is lp.FactObservation and annotation==o.annotation_id and all(type(r)is lp.LiteralOccurrence for r in o.receipts),'exact stored observation and receipts')
            g,r,c=o.receipts
            snap.append((annotation,o,c.scope,c.identity,g.key,r.key))
        snap=tuple(snap)
        if snap!=self._snapshot:
            buckets=defaultdict(list)
            for _,o,scope,place,g,r in snap:
                buckets[scope,place,g].append(o);buckets[scope,place,r].append(o)
            self._buckets={k:tuple(v)for k,v in buckets.items()};self._snapshot=snap;self.rebuilds+=1
        rows=self._buckets.get((cue.scope,context.identity,cue.key),())
        self.probes+=1;self.examined+=len(rows)
        return rows
    def qualify(self,query_sources,cue,context,operation):
        return self._query(query_sources,cue,context,operation)
    @contextlib.contextmanager
    def active(self):
        r=self.registry;r._check();req(not self._active and '_qualify' not in vars(r),'single exact disposable candidate')
        self._active=True;r._qualify=self._query
        try:yield r
        finally:
            req(vars(r).get('_qualify')is self._query,'candidate scope changed')
            del r._qualify;self._active=False
