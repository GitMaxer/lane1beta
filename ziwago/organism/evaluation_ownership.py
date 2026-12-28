"""Owner/execution admission for actual Flat read-only evaluation transactions.

Adapted from the old CAM evaluation-safety lease's native reservation, without
any CAM policy hook. A snapshot restores global RNG and temporarily patches
native methods; even distinct owners restore shared process-global Python,
Torch and NumPy RNG, so non-LIFO concurrent evaluations are not safe. This
guard excludes overlapping foreign executions before snapshot and through
the guarded language/training entry points during evaluation. Exact same-
execution LIFO nesting remains supported. It is not a general arbitrary
external random/restore/tensor-writer sandbox; independently concurrent
native receivers belong in isolated processes.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import threading

_LOCK=threading.RLock()
_FRAMES=ContextVar('native_evaluation_frames',default=())
_OWNERS={}
_RECEIVERS={}
_PROCESS=[]  # actual LIFO evaluation frames own the process-global RNG


def _execution():
    try: task=asyncio.current_task()
    except RuntimeError: task=None
    return threading.get_ident(),task


def _depth(owner):
    value=getattr(owner,'_evaluation_depth',0)
    if type(value) is not int or value<0:raise RuntimeError('Invalid native evaluation depth')
    return value


@dataclass(eq=False)
class _Frame:
    owner:object
    receiver:object
    execution:tuple
    depth:int
    active:bool=True
    ready:bool=False


def _current(owner,stack):
    frames=_FRAMES.get()
    top=stack[-1]
    return (bool(frames) and frames[-1] is top and top.owner is owner
            and top.active and top.ready and top.execution==_execution()
            and _depth(owner)==top.depth and getattr(owner,'learning_enabled',None) is False)


def _process_current():
    if not _PROCESS:return False
    top=_PROCESS[-1]
    stack=_OWNERS.get(id(top.owner))
    return bool(stack) and stack[-1] is top and _current(top.owner,stack)


def require_evaluation_access(owner):
    """Reject foreign guarded native entry during actual process RNG ownership."""
    with _LOCK:
        # Distinct unreserved native language/training entry could consume
        # shared RNG while another evaluation later rolls it back. Even the
        # same execution must explicitly nest an evaluation for that owner.
        if _PROCESS and (_PROCESS[-1].owner is not owner or not _process_current()):
            raise RuntimeError('Native evaluation process RNG belongs to another or expired evaluation context')
        stack=_OWNERS.get(id(owner))
        receiver=getattr(owner,'moe_cortex',None)
        shared=_RECEIVERS.get(id(receiver)) if receiver is not None else None
        if stack is None and shared is None:return
        if stack is None or not _current(owner,stack):
            raise RuntimeError('Native evaluation owner belongs to another or expired evaluation context')


@contextmanager
def _reserve(owner):
    execution=_execution();key=id(owner);receiver=getattr(owner,'moe_cortex',None)
    receiver_key=id(receiver) if receiver is not None else None
    with _LOCK:
        stack=_OWNERS.get(key,[])
        shared=_RECEIVERS.get(receiver_key) if receiver_key is not None else None
        if shared is not None and shared!=key:
            raise RuntimeError('Native evaluation receiver is shared with another active owner')
        if stack and not _current(owner,stack):
            raise RuntimeError('Native evaluation owner belongs to another or expired evaluation context')
        # A distinct owner's snapshot also captures the same global RNG.
        # Admit nesting only in the actual active top frame/execution; foreign
        # thread/task/copied empty context refuses promptly, never blocks.
        if _PROCESS and not _process_current():
            raise RuntimeError('Native evaluation process RNG belongs to another or expired evaluation context')
        if _depth(owner)!=len(stack):raise RuntimeError('Native evaluation depth does not match actual transaction')
        frame=_Frame(owner,receiver,execution,len(stack)+1)
        # Drop stale references from copied previously-completed contexts. They
        # convey no authority to enter the current live transaction.
        live=tuple(f for f in _FRAMES.get() if f.active and f.execution==execution)
        token=_FRAMES.set((*live,frame))
        _OWNERS.setdefault(key,[]).append(frame)
        _PROCESS.append(frame)
        if receiver_key is not None:_RECEIVERS[receiver_key]=key
    try:yield frame
    finally:
        with _LOCK:
            frame.ready=frame.active=False
            stack=_OWNERS[key]
            if not stack or stack[-1] is not frame or not _PROCESS or _PROCESS[-1] is not frame:
                raise RuntimeError('Native evaluation reservation exit out of order')
            _PROCESS.pop();stack.pop()
            if not stack:
                del _OWNERS[key]
                if receiver_key is not None:del _RECEIVERS[receiver_key]
            # Revocation must be shared; stale copied contexts must neither
            # authorize later operations nor retain a large owner or Task.
            frame.owner=frame.receiver=None;frame.execution=()
        _FRAMES.reset(token)


def tracked_evaluation(method):
    """Reserve before actual snapshot; remain reserved until actual restore."""
    @wraps(method)
    @contextmanager
    def wrapped(owner,*args,**kwargs):
        with _reserve(owner) as frame:
            with method(owner,*args,**kwargs) as result:
                with _LOCK:
                    if (not _PROCESS or _PROCESS[-1] is not frame or result is not owner or _depth(owner)!=frame.depth
                            or getattr(owner,'learning_enabled',None) is not False):
                        raise RuntimeError('Native evaluation did not enter its actual transaction')
                    frame.ready=True
                try:yield result
                finally:
                    with _LOCK:frame.ready=False
    return wrapped
