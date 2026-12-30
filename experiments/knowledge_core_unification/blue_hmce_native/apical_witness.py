"""Passive actual native apical resolver/returned trace provenance witness.

No apical intervention. Capture actual source query and stock telemetry,
resolver row if invoked and actual returned trace receipt (cache or fresh).
Stored trace tokens are existing training memory; only ephemeral hashes are
recorded here. Do not equate altered source cue with wrong native authority.
"""
import contextlib,functools,hashlib,json
from acquired_position_runner import hook
from fresh_source_alias_capture import tensor

def require(v,m):
    if not v:raise RuntimeError(m)
@contextlib.contextmanager
def scope(core):
    ro=core.dendritic_plateau_readout;old=core._language_apical_context;old_res=ro.resolve_episode_pole;rows=[];active=None
    @functools.wraps(old_res)
    def resolver(q,*a,**kw):
        nonlocal active
        z=old_res(q,*a,**kw)
        if active is not None:
            require(len(z)==2,'actual native resolver contract');active.append(dict(query=tensor(q),row=int(z[0])if z[0]is not None else None,resonance=float(z[1])))
        return z
    @functools.wraps(old)
    def read(q,*a,**kw):
        nonlocal active
        require(active is None,'nested apical context');active=[]
        try:
            out=old(q,*a,**kw)
            if out is None:d=dict(status='disabled_or_absent',pole_idx=None,resonance=None,trace_status=None,trace_len=0,trace_sha=None)
            else:
                trace=out['trace'];blob=json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                d=dict(status='actual_returned_apical_context',pole_idx=int(out['pole_idx'])if out['pole_idx']is not None else None,resonance=float(out['resonance']),trace_status=out['trace_status'],trace_len=len(trace),trace_sha=hashlib.sha256(blob).hexdigest())
                if active:
                    require(len(active)==1 and active[0]['row']==d['pole_idx']and abs(active[0]['resonance']-d['resonance'])<1e-8,'actual resolver/returned apical context join')
            rows.append(dict(tick=int(core.chemistry.tick),query=tensor(q),native_selected_indices=list(getattr(core,'last_selected_ca3_pole_indices',[])),native_selected_resonances=list(getattr(core,'last_selected_ca3_pole_resonances',[])),resolvers=list(active),**d));return out
        finally:active=None
    with contextlib.ExitStack()as stack:
        stack.enter_context(hook(core,'_language_apical_context',read));stack.enter_context(hook(ro,'resolve_episode_pole',resolver));yield rows
    require(active is None,'leaked apical provenance scope')
