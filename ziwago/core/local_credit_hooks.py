"""Opt-in scoped observation of native fast-weight and topology writes.
No observer is stored on the host or included in runtime snapshots.
"""
from contextvars import ContextVar

ACTIVE = ContextVar('ziwago_local_credit', default=None)

def before(syn, kind, delta=None, coords=None):
    observer = ACTIVE.get()
    if observer is not None and observer.owns(syn):
        observer.before_write(syn, kind, delta, coords)
        return observer
    return None

def after(observer, syn):
    if observer is not None:
        observer.after_write(syn)
