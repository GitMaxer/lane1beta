"""Reuse existing native paused-owner runtime fingerprint without full cloning.
Every byte is hashed on every call; native version/clock checks fail closed.
Actual parity against historical full-clone pin is required before use.
"""
import time
from native_flat_scope import pin
from ziwago.organism.trainer_handoff import _runtime_digests

def fast_pin(core,*,stats=False):
    sha,other,version=_runtime_digests(core)
    return (sha,dict(runtime_version=version,method='native trainer_handoff._runtime_digests'))if stats else sha

def parity(core):
    started=time.monotonic();a=pin(core);full=time.monotonic()-started
    started=time.monotonic();b,stats=fast_pin(core,stats=True);fast=time.monotonic()-started
    return dict(exact=a==b,full_seconds=full,reference_seconds=fast,full_sha=a,reference_sha=b,**stats)
