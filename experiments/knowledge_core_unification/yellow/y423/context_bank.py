"""Context-separated source-excluded count cache; atomic whole-source revocation.
Detached optimization; no new observation or runtime permission inferred.
"""
from __future__ import annotations
import copy,hashlib,json
from ..y419.project import FastBank

def slot(owner,context):return hashlib.sha256(json.dumps([owner,context],separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
class ContextBank:
    def __init__(self,owner,contexts):
        if type(owner) is not str or not owner or type(contexts) not in (tuple,list) or not contexts or any(type(c) is not str or not c for c in contexts) or len(set(contexts))!=len(contexts):raise ValueError('owner/context inventory')
        self.owner=owner;self.generation=0;self._banks={c:FastBank(slot(owner,c)) for c in contexts}
    def _checked(self,context,owner,generation):
        if type(owner) is not str or owner!=self.owner or type(generation) is not int or generation!=self.generation or type(context) is not str or context not in self._banks:raise ValueError('foreign or stale context bank')
        return self._banks[context]
    def put(self,context,source,revision,schedules,*,owner,generation):
        b=self._checked(context,owner,generation);b.put(source,revision,schedules,owner=b.owner,generation=b.generation);self.generation+=1;return self.generation
    def exclude(self,context,source,*,owner,generation):
        b=self._checked(context,owner,generation);v,proof=b.exclude(source,owner=b.owner,generation=b.generation)
        return v,dict(owner=self.owner,context=context,generation=self.generation,local_receipt=proof,execution_permitted=False)
    def revoke_source(self,source,revisions,*,owner,generation):
        if type(owner) is not str or owner!=self.owner or type(generation) is not int or generation!=self.generation or type(source) is not str or not source or type(revisions) is not dict or any(type(c) is not str or type(r) is not int or r<0 for c,r in revisions.items()):raise ValueError('stale revocation owner')
        # All existing context owners participate; caller cannot omit a live
        # source context. Snapshot the compiled data, not a physical organism.
        found={ctx:b._groups[source][0] for ctx,b in self._banks.items() if source in b._groups}
        if not found or found!=revisions:raise ValueError('incomplete source revocation')
        replacement=copy.deepcopy(self._banks)
        for ctx,rev in revisions.items():
            b=replacement[ctx];b.revoke(source,rev,owner=b.owner,generation=b.generation)
        self._banks=replacement;self.generation+=1;return self.generation
