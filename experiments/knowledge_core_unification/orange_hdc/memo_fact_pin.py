"""Exact HDC160 scoped pin representation with ephemeral per-pass memoization."""
from dataclasses import dataclass
import hashlib
from native_flat_scope import require
from prepared_fact_view import FactEvidenceWindow,identity
from strict_fact_view import sha
def pins(facts,query):
    memo={};raws={}
    def occ(r):
        key=id(r);item=memo.get(key)
        if item is not None:
            require(item[0]is r,'exact within-pass occurrence identity')
            return item[1]
        raw=r.raw;h=raws.get(raw)
        if h is None:h=hashlib.sha256(raw).hexdigest();raws[raw]=h
        x=(key,r.scope,r.source_id,r.revision,r.occurrence_id,h,r.start,r.end,r.role,r.source_class,r.identity)
        memo[key]=(r,x);return x
    def reg(r):
        return sha((id(r),r.epoch,id(r._occ),tuple(sorted((k,occ(v))for k,v in r._occ.items())),
                    id(r._source),tuple(sorted(r._source.items())),id(r._revoked),tuple(sorted(r._revoked))))
    def fact(f):
        return sha((id(f),f.epoch,id(f._obs),tuple(sorted((k,id(o),o.annotation_id,o.group,occ(o.giver),occ(o.receiver),occ(o.context),o.status)for k,o in f._obs.items())),
                    id(f._source_group),tuple(sorted(f._source_group.items()))))
    return(reg(facts.sources),reg(query),fact(facts))

@dataclass(frozen=True,slots=True)
class MemoStrictFactView:
    view:FactEvidenceWindow;expected:tuple;owner:tuple
    @classmethod
    def build(cls,facts,query):
        owner=identity();before=pins(facts,query);v=FactEvidenceWindow.build(facts,query);out=cls(v,before,owner);out.check();return out
    def check(self):
        require(identity()==self.owner,'foreign strict fact view')
        self.view.check();f=self.view.facts
        require(pins(f,self.view.query.registry)==self.expected,'complete scoped source content/identity changed')
    def qualify(self,*args):
        self.check();z=self.view.qualify(*args);self.check();return z
