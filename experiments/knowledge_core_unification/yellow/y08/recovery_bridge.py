"""Source-pinned repair of observer-only recovery window receipts.

Stock Flat full=False returns decoder-visible suffix, not all physical
frames. Observe every real Integrated.present and validate using exact
native_full_vocab_retention.verify_window_receipt. Do not change physiology,
actual frames, apical/transport/proposal logic, scoring, or recovery dose.
"""
import contextlib,hashlib,inspect,textwrap
from pathlib import Path
import relation_token as rt
from tools.probes import native_full_vocab_retention as nr
TOKEN_SHA='3512f2491d8f5c47bf6d6c4b6efb7275f3d7663339cc5b0578d2ce97087d0ce5'
OBSERVER_SHA='794ea6171db19524d6a2fb58da8e895b14ac359cdfe5187d47c72573759f9d7a'
ORIGINAL=rt.NativeTokenScope.scope
def req(v,m):
    if not v:raise RuntimeError(m)
def compile_scope():
    req(hashlib.sha256(Path(rt.__file__).read_bytes()).hexdigest()==TOKEN_SHA and hashlib.sha256(Path(nr.__file__).read_bytes()).hexdigest()==OBSERVER_SHA and rt.NativeTokenScope.scope is ORIGINAL,'exact common token and native observer')
    source=textwrap.dedent(inspect.getsource(ORIGINAL)).removeprefix('@contextlib.contextmanager\n')
    old='with native_transport.temporary(core,"_transmit_temporal_vector",transmit):'
    source_new='with _window_observer(core) as actual_windows,native_transport.temporary(core,"_transmit_temporal_vector",transmit):'
    frames='req(frames and [z.tick_id for z in frames]==list(range(f.clock+1,end+1)),"actual token physical frames/clock")'
    replacement='decoder_ticks,physical_ticks=_verify_windows(core,out,actual_windows,f.clock,end,kw.get("mesh_recovery_extra_windows",0))'
    event='physical_frame_ticks=[z.tick_id for z in frames],actual_presented='
    expanded='physical_frame_ticks=physical_ticks,decoder_frame_ticks=decoder_ticks,window_receipts=actual_windows,actual_presented='
    for a,b in ((old,source_new),(frames,replacement),(event,expanded)):
        req(source.count(a)==1,'exact observer seam');source=source.replace(a,b)
    ns=dict(vars(rt),_window_observer=nr.observe_windows,_verify_windows=nr.verify_window_receipt)
    exec(compile(source,'<exact common token scope plus actual native recovery observer>','exec'),ns)
    return contextlib.contextmanager(ns['scope']),hashlib.sha256(source.encode()).hexdigest()
@contextlib.contextmanager
def scope():
    candidate,pin=compile_scope()
    rt.NativeTokenScope.scope=candidate
    try:yield pin
    finally:
        req(rt.NativeTokenScope.scope is candidate,'observer scope changed')
        rt.NativeTokenScope.scope=ORIGINAL
