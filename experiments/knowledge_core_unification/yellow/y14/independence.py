"""Exact bounded three-coordinate independent-pair predicate on actual rows."""
import inspect,textwrap,types,hashlib
from collections import defaultdict
from pathlib import Path
import relational_fact_proposal as lp
from slot_index import ORIGINAL,SHA
from span_proof import SpanSlotIndex,SpanProof,_VALID
def req(v,m):
    if not v:raise ValueError(m)
def independent_triples(triples):
    req(type(triples)in (list,tuple)and len(triples)<=2048 and all(type(r)is tuple and len(r)==3 and all(type(v)is str for v in r)for r in triples),'bounded source triples')
    if len(triples)<2:return False
    group=defaultdict(int);source=defaultdict(int);raw=defaultdict(int)
    for i,(g,s,h)in enumerate(triples):
        bit=1<<i;group[g]|=bit;source[s]|=bit;raw[h]|=bit
    all_mask=(1<<len(triples))-1
    return any((group[g]|source[s]|raw[h])!=all_mask for g,s,h in triples)
def independent(rows):
    req(type(rows)is list and all(type(o)is lp.FactObservation for o in rows),'actual qualified positive evidence')
    return independent_triples(tuple((o.group,o.giver.source_id,o.giver.raw_sha)for o in rows))
class EvidenceIndex(SpanSlotIndex):
    def __init__(self,registry):
        super().__init__(registry);req(hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest()==SHA,'exact qualifier source')
        src=textwrap.dedent(inspect.getsource(ORIGINAL))
        replacements=(
            ('for o in self._obs.values():\n        if not self._valid(o):continue','rows=_slot_candidates(self,cue,context)\n    proof=_span_proof(self.sources) if len(rows)>=8 else None\n    for o in rows:\n        if not (self._valid(o) if proof is None else _valid_proof(self,o,proof)):continue'),
            ('# A rival positive witness is conflict even if it is only one group.','if proof is not None:proof.check()\n    # A rival positive witness is conflict even if it is only one group.'),
            ('independent=any(a.group!=b.group and a.giver.source_id!=b.giver.source_id and a.giver.raw_sha!=b.giver.raw_sha for i,a in enumerate(rows)for b in rows[i+1:])','independent=_independent(rows)'))
        for a,b in replacements:req(src.count(a)==1,'exact independence qualifier seam');src=src.replace(a,b)
        ns=dict(vars(lp),_slot_candidates=self._candidates,_span_proof=SpanProof,_valid_proof=_VALID,_independent=independent)
        exec(compile(src,'<exact fact qualifier with bounded independent witness bitset>','exec'),ns)
        self._query=types.MethodType(ns['_qualify'],registry);self.source_pin=hashlib.sha256(src.encode()).hexdigest()
