""" revocable execution-bound research scope for native retrieval/cue hooks.

A copied ContextVar carries a reference, not authority. All affected hook
entries check a shared live frame plus exact thread/task; exiting clears
owner references in the shared frame/state. Not a general external writer
sandbox, and not a substitute for native evaluation snapshot budgets.
"""
from contextlib import contextmanager
import asyncio
import threading
from dataclasses import dataclass

def _execution():
    try: task=asyncio.current_task()
    except RuntimeError: task=None
    return threading.get_ident(),task

@dataclass(eq=False)
class _ScopeLease:
    execution:tuple
    active:bool=True

def require_live_scope(state):
    if state is None:return None
    if type(state) is not dict:
        raise RuntimeError("Invalid native research scope")
    lease=state.get("_lease")
    if type(lease) is not _ScopeLease or not lease.active or lease.execution!=_execution():
        raise RuntimeError("Expired or foreign native research scope")
    return state

@contextmanager
def scoped_state(var,state):
    if var.get() is not None or type(state) is not dict or "_lease" in state:
        raise ValueError("Exact independent native research scope required")
    lease=_ScopeLease(_execution());state["_lease"]=lease;token=var.set(state)
    try:yield state
    finally:
        lease.active=False;lease.execution=()
        # A copied context must not retain an owner, task, source, or
        # mutable result collection after the live scope has revoked.
        state.clear();state["_lease"]=lease
        var.reset(token)

def require_retrieval_scope_access():
    # Narrow explicit native CAM retrieval chain, not every research scope.
    from .cam_dht_version import _SCOPE as version
    from .cam_eligible_bucket import _EXP as expansion
    from .cam_source_availability import _SCOPE as availability
    from .cam_post_token_recovery import _SCOPE as post_token
    for var in (version,expansion,availability,post_token):require_live_scope(var.get())
