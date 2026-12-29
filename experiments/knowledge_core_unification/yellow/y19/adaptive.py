"""Conservative detached dispatch to stock or exact optimized fact reads."""
import contextlib,hashlib,inspect,textwrap
from pathlib import Path
import relational_fact_proposal as lp
import trace_bank as tb
from slot_index import ORIGINAL,SHA
from independence import EvidenceIndex
from replay_basis import basis,memo_current,TRACE_SHA
SLOT_THRESHOLD=64
TRACE_THRESHOLD=16
def req(v,m):
    if not v:raise ValueError(m)
class AdaptiveQualifier:
    def __init__(self,registry):
        req(type(registry)is lp.FactSlotRegistry and hashlib.sha256(Path(lp.__file__).read_bytes()).hexdigest()==SHA and lp.FactSlotRegistry._qualify is ORIGINAL,'exact current native fact registry')
        registry._check();self.registry=registry;self.index=None;self.stock=0;self.optimized=0;self.active=False
    def qualify(self,q,c,x,op):
        r=self.registry;r._check()
        if len(r._obs)<SLOT_THRESHOLD:
            self.stock+=1;return ORIGINAL(r,q,c,x,op)
        if self.index is None:self.index=EvidenceIndex(r)
        self.optimized+=1;return self.index.qualify(q,c,x,op)
    @contextlib.contextmanager
    def scope(self):
        r=self.registry;r._check();req(not self.active and '_qualify'not in vars(r),'single exact adaptive scope')
        method=self.qualify;self.active=True;r._qualify=method
        try:yield r
        finally:
            req(vars(r).get('_qualify')is method,'adaptive scope changed')
            del r._qualify;self.active=False
def compile_read():
    req(hashlib.sha256(Path(tb.__file__).read_bytes()).hexdigest()==TRACE_SHA,'exact common trace bank source')
    src=textwrap.dedent(inspect.getsource(tb.FactReadScope.apical_context))
    old='current=[e for e in b._facts.get((row,cue.fact),())if b._annotation(e.cue,e.annotation_id,row)]'
    new='events=b._facts.get((row,cue.fact),())\n current=_memo_current(b,row,cue) if len(events)>=_threshold else [e for e in events if b._annotation(e.cue,e.annotation_id,row)]'
    replay='for e in current:_REGISTER(ref,0,list(e.payload))'
    candidate='if len(current)>=_threshold:\n  for payload in _basis(current,owner.max_pos):_REGISTER(ref,0,list(payload))\n else:\n  for e in current:_REGISTER(ref,0,list(e.payload))'
    for a,z in ((old,new),(replay,candidate)):
        req(src.count(a)==1,'exact adaptive reader seam');src=src.replace(a,z)
    env=dict(vars(tb),_memo_current=memo_current,_basis=basis,_threshold=TRACE_THRESHOLD)
    exec(compile(src,'<exact fact reader with conservative adaptive dispatch>','exec'),env)
    return env['apical_context'],hashlib.sha256(src.encode()).hexdigest()
class AdaptiveReadScope(tb.FactReadScope):
    apical_context,_candidate_sha=compile_read()
