"""One-call exact literal source span proof accelerator. No semantic lookup."""
import hashlib,inspect,textwrap,types
from collections import defaultdict
from pathlib import Path
import relational_fact_proposal as lp
from slot_index import SlotIndex,ORIGINAL,SHA
def req(v,m):
    if not v:raise ValueError(m)
def span(r):return r.scope,r.source_id,r.revision,r.start,r.end
def inventory(reg):
    req(type(reg._occ)is dict and type(reg._source)is dict and type(reg._revoked)is set and len(reg._occ)<=reg.cap,'exact bounded source registry')
    out=[]
    for k,r in reg._occ.items():
        req(type(r)is lp.LiteralOccurrence and r.occurrence_id==k,'exact stored literal occurrence')
        out.append((k,id(r),span(r),r.key))
    return tuple(out)
class SpanProof:
    def __init__(self,registry):
        req(type(registry)is lp.Registry,'exact source registry')
        self.reg=registry;self.mark=(registry.epoch,inventory(registry),tuple(registry._source.items()),frozenset(registry._revoked))
        keys=defaultdict(set)
        for k,r in registry._occ.items():
            if k not in registry._revoked:keys[span(r)].add(r.key)
        self.keys={k:frozenset(v)for k,v in keys.items()}
    def current(self,r):
        reg=self.reg
        # Same exact lp.current admission, including identity rather than dataclass equality.
        if type(r)is not lp.LiteralOccurrence or reg._occ.get(r.occurrence_id)is not r or r.occurrence_id in reg._revoked or reg._source.get((r.scope,r.source_id))!=(r.revision,r.raw_sha):return False
        return self.keys.get(span(r),frozenset())==frozenset((r.key,))
    def check(self):
        r=self.reg;req(self.mark==(r.epoch,inventory(r),tuple(r._source.items()),frozenset(r._revoked)),'source snapshot changed during synchronous proof')
def compile_valid():
    src=textwrap.dedent(inspect.getsource(lp.FactSlotRegistry._valid))
    replacements=(('def _valid(self,o):','def _valid(self,o,proof):'),('all(current(self.sources,x)for x in o.receipts)','all(proof.current(x)for x in o.receipts)'))
    for a,b in replacements:req(src.count(a)==1,'exact current proof seam');src=src.replace(a,b)
    ns=dict(vars(lp));exec(compile(src,'<exact fact validity with source span snapshot>','exec'),ns)
    return ns['_valid']
_VALID=compile_valid()
class SpanSlotIndex(SlotIndex):
    def __init__(self,registry):
        super().__init__(registry);req(hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest()==SHA,'exact qualifier source')
        src=textwrap.dedent(inspect.getsource(ORIGINAL))
        replacements=(
            ('for o in self._obs.values():\n        if not self._valid(o):continue','rows=_slot_candidates(self,cue,context)\n    proof=_span_proof(self.sources) if len(rows)>=8 else None\n    for o in rows:\n        if not (self._valid(o) if proof is None else _valid_proof(self,o,proof)):continue'),
            ('# A rival positive witness is conflict even if it is only one group.','if proof is not None:proof.check()\n    # A rival positive witness is conflict even if it is only one group.'))
        for a,b in replacements:req(src.count(a)==1,'exact slot/span qualifier seam');src=src.replace(a,b)
        ns=dict(vars(lp),_slot_candidates=self._candidates,_span_proof=SpanProof,_valid_proof=_VALID)
        exec(compile(src,'<exact fact qualifier with local source span proof>', 'exec'),ns)
        self._query=types.MethodType(ns['_qualify'],registry);self.source_pin=hashlib.sha256(src.encode()).hexdigest()
