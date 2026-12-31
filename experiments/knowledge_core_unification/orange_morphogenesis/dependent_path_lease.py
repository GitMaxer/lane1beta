"""M347 owner-scoped selective path receipt renewal.
A current verified traversal pins every visited source subject (including
observed-empty and unobserved/uncertain frontier). A later owner generation
may renew the same derived receipt only when all dependencies and policy
remain identical under the original lock. No shortcut for changed source.
Trust boundary: original owner controls mutations through its public API;
not protection from arbitrary in-process writes to owner/lease internals.
"""
from dataclasses import replace
from .typed_relation_composition import TypedRelationComposition
def _policy(o):
    return (o.atlas.pin,o.widths,o.split_fallback,o.prepared_prefix,o.shard_fallback)
def _stamp(o,s):
    x=o._sources.get(s)
    return None if x is None else (x.digest(),tuple(sorted(o._retired.get(s,set()))))
def _dependencies(x,frontier_limit):
    # Reconstruct the verified query's exact visitation order from its
    # source-qualified witnesses. No absent/empty frontier is silently lost.
    witness=dict(x.witnesses);front=[(x.subject,)];visited=set()
    for role in x.roles:
        nxt=[]
        for path in front:
            sid=path[-1];visited.add(sid);r=witness.get((sid,role))
            if r is not None:
                nxt.extend(path+(t,) for t in r.candidate.targets)
                if len(nxt)>frontier_limit:return tuple(sorted(visited))
        front=sorted(set(nxt))
    return tuple(sorted(visited))
class DependentPathLease:
    __slots__=('_owner','_result','_stamps','_policy','_frontier_limit')
    def __init__(self,owner,subject,roles,*,expected_pin,frontier_limit=64):
        if type(owner)is not TypedRelationComposition:raise ValueError('original owner required')
        with owner._lock:
            x=owner.query(subject,roles,expected_pin=expected_pin,frontier_limit=frontier_limit)
            if x is None or not owner.verify(x,expected_pin=expected_pin,frontier_limit=frontier_limit):raise ValueError('current verified path required')
            self._owner=owner;self._result=x;self._policy=_policy(owner);self._frontier_limit=frontier_limit
            self._stamps=tuple((s,_stamp(owner,s)) for s in _dependencies(x,frontier_limit))
    @property
    def dependencies(self):return tuple(s for s,_ in self._stamps)
    def read(self,*,expected_pin):
        o=self._owner
        with o._lock:
            if expected_pin!=o.pin() or _policy(o)!=self._policy:return None
            if any(_stamp(o,s)!=p for s,p in self._stamps):return None
            # Reissue under current owner generation, same verified path
            # and nested local proofs. No inferred fact is made observed.
            return replace(self._result,owner_pin=expected_pin)
