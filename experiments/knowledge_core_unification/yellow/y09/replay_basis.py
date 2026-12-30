"""Experimental ordered replay basis; exact native calls on observed events only."""
import hashlib,inspect,textwrap
from pathlib import Path
import trace_bank as tb
TRACE_SHA='d53b5273e0f1f04387ae38b7ed6d999576f60d23055aab6f577f96c0bc426211'
def req(v,m):
    if not v:raise ValueError(m)
def payload_basis(payloads,max_pos):
    req(type(max_pos)is int and 1<=max_pos<=512 and type(payloads)in (tuple,list) and 1<=len(payloads)<=4096,'bounded represented payload inventory')
    first=None;conflict=None
    for p in payloads:
        # Capture uses exactly immutable tuple of actual checked native int32 IDs.
        # Check ALL current events, including after ambiguity, as original does.
        req(type(p)is tuple and len(p)<=max_pos and all(type(t)is int and 0<=t<=2**31-1 for t in p),'invalid captured represented token IDs')
        if first is None:
            if p:first=p
        elif conflict is None and p!=first:conflict=p
    if first is None:return ((),)
    if conflict is None:return (first,)
    return (first,conflict)

def basis(current,max_pos):
    req(type(current)is list and all(type(e)is tb.TraceEvent for e in current),'exact captured trace event inventory')
    return payload_basis(tuple(e.payload for e in current),max_pos)

def compile_reader():
    req(hashlib.sha256(Path(tb.__file__).read_bytes()).hexdigest()==TRACE_SHA,'exact common trace bank source')
    src=textwrap.dedent(inspect.getsource(tb.FactReadScope.apical_context))
    needle='for e in current:_REGISTER(ref,0,list(e.payload))'
    req(src.count(needle)==1,'exact native replay seam')
    candidate=src.replace(needle,'for payload in _basis(current,owner.max_pos):_REGISTER(ref,0,list(payload))')
    env=dict(vars(tb),_basis=basis)
    exec(compile(candidate,'<exact fact reader with minimal ordered replay>', 'exec'),env)
    return env['apical_context'],hashlib.sha256(candidate.encode()).hexdigest()
class BasisReadScope(tb.FactReadScope):
    apical_context,_candidate_sha=compile_reader()

def memo_current(bank,row,cue):
    """Single synchronous read invocation only: exact receipt identity + annotation.
    No stored cache, source revocation re-evaluated on every call.
    """
    req(type(bank)is tb.FactTraceBank and type(bank.index)is tb.EdgeIndex and type(cue)is tb.Cue and type(row)is int,'exact common bank, edge and cue')
    req(getattr(bank._annotation,'__func__',None)is tb.FactTraceBank._annotation,'exact native annotation gate')
    states={};current=[]
    for e in bank._facts.get((row,cue.fact),()):
        req(type(e)is tb.TraceEvent and e.row==row,'actual captured row')
        key=(e.cue,e.annotation_id,row)
        if key not in states:states[key]=bank._annotation(e.cue,e.annotation_id,row)
        if states[key]:current.append(e)
    return current

def compile_memo_reader():
    req(hashlib.sha256(Path(tb.__file__).read_bytes()).hexdigest()==TRACE_SHA,'exact common trace bank source')
    src=textwrap.dedent(inspect.getsource(tb.FactReadScope.apical_context))
    replacements=(
        ('current=[e for e in b._facts.get((row,cue.fact),())if b._annotation(e.cue,e.annotation_id,row)]','current=_memo_current(b,row,cue)'),
        ('for e in current:_REGISTER(ref,0,list(e.payload))','for payload in _basis(current,owner.max_pos):_REGISTER(ref,0,list(payload))'))
    for old,new in replacements:
        req(src.count(old)==1,'exact native current event/replay seam');src=src.replace(old,new)
    env=dict(vars(tb),_basis=basis,_memo_current=memo_current)
    exec(compile(src,'<exact fact reader with local current annotation memo and ordered replay>', 'exec'),env)
    return env['apical_context'],hashlib.sha256(src.encode()).hexdigest()
class MemoBasisReadScope(tb.FactReadScope):
    apical_context,_candidate_sha=compile_memo_reader()
