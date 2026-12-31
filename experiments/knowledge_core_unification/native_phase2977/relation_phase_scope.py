"""Detached phase-scoped relation token policy for a short native pilot.

Uses the exact common token scope, Yellow Y08 observer-only recovery repair,
and two explicit position predicates. No target, new native writer or W edit.
"""
import contextlib,hashlib,inspect,textwrap
from pathlib import Path
import relation_token as rt
from tools.probes import native_full_vocab_retention as nr

TOKEN_SHA="3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5"
OBSERVER_SHA="794ea6171db19524d6a2fb58da8e895b14ac359cdfe5187d47c72573759f9d7a"
ORIGINAL=rt.NativeTokenScope.scope
TRANSPORT=("all","onset")
FACT=("all","continuation")

def req(x,m):
    if not x:raise RuntimeError(m)

def phase_policy(mode,pos,prefix,transport="all",fact="all"):
    """Actual index and already committed prefix only; no target argument."""
    req(type(mode)is str and mode in rt.MODES and type(pos)is int and pos>=0 and
        type(prefix)in(tuple,list)and len(prefix)==pos and all(type(t)is int and 0<=t<50257 for t in prefix) and
        type(transport)is str and transport in TRANSPORT and type(fact)is str and fact in FACT,"phase law")
    return (mode!="off"and(transport=="all"or pos==0),
            mode=="fact"and(fact=="all"or pos>0))

def compile_scope(transport="all",fact="all"):
    phase_policy("context",0,(),transport,fact)
    req(hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest()==TOKEN_SHA and
        hashlib.sha256(Path(nr.__file__).read_bytes()).hexdigest()==OBSERVER_SHA and
        rt.NativeTokenScope.scope is ORIGINAL,"exact common token and native observer")
    source=textwrap.dedent(inspect.getsource(ORIGINAL)).removeprefix("@contextlib.contextmanager\n")
    # Exact three observer-only substitutions from Yellow Y08 recovery_bridge.
    pairs=[('with native_transport.temporary(core,"_transmit_temporal_vector",transmit):',
            'with _window_observer(core) as actual_windows,native_transport.temporary(core,"_transmit_temporal_vector",transmit):'),
           ('req(frames and [z.tick_id for z in frames]==list(range(f.clock+1,end+1)),"actual token physical frames/clock")',
            'decoder_ticks,physical_ticks=_verify_windows(core,out,actual_windows,f.clock,end,kw.get("mesh_recovery_extra_windows",0))'),
           ('physical_frame_ticks=[z.tick_id for z in frames],actual_presented=',
            'physical_frame_ticks=physical_ticks,decoder_frame_ticks=decoder_ticks,window_receipts=actual_windows,actual_presented=')]
    # Same original data, physical dynamics and writer. Two position gates only.
    pairs.extend([('elif self.mode!="fact" or f.proposal is None:',
                   'elif f.proposal is None or not _phase(self.mode,f.pos,f.prefix,_transport,_fact)[1]:'),
                  ('ctx=no_trace("context_only_or_unqualified_source")',
                   'ctx=no_trace("phase_fact_withheld_or_unqualified_source")'),
                  ('if p is not None and self.mode!="off":',
                   'if p is not None and _phase(self.mode,f.pos,f.prefix,_transport,_fact)[0]:'),
                  ('stage="relation_apical",mode=self.mode,','stage="relation_apical",mode=self.mode,phase_transport=_transport,phase_fact=_fact,'),
                  ('stage="relation_token_transport",mode=self.mode,','stage="relation_token_transport",mode=self.mode,phase_transport=_transport,phase_fact=_fact,')])
    for a,b in pairs:
        req(source.count(a)==1,"exact phase/observer seam")
        source=source.replace(a,b)
    ns=dict(vars(rt),_window_observer=nr.observe_windows,_verify_windows=nr.verify_window_receipt,
            _phase=phase_policy,_transport=transport,_fact=fact)
    exec(compile(source,"<exact common token scope plus recovery and phase predicates>","exec"),ns)
    pin=hashlib.sha256((transport+"|"+fact+"|"+source).encode()).hexdigest()
    return contextlib.contextmanager(ns["scope"]),pin

@contextlib.contextmanager
def scope(transport="all",fact="all"):
    candidate,pin=compile_scope(transport,fact)
    rt.NativeTokenScope.scope=candidate
    try:yield pin
    finally:
        req(rt.NativeTokenScope.scope is candidate,"phase scope changed")
        rt.NativeTokenScope.scope=ORIGINAL
