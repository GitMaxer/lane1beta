"""Whole scoped source evidence integrity guard, not a live fact permit."""
from dataclasses import dataclass
import hashlib
from native_flat_scope import require
from prepared_fact_view import FactEvidenceWindow,identity
def sha(value):return hashlib.sha256(repr(value).encode()).hexdigest()
def occurrence(r):
    return(id(r),r.scope,r.source_id,r.revision,r.occurrence_id,r.raw_sha,r.start,r.end,r.role,r.source_class,r.identity)
def reg_pin(reg):
    return sha((id(reg),reg.epoch,id(reg._occ),tuple(sorted((k,occurrence(r))for k,r in reg._occ.items())),
                id(reg._source),tuple(sorted(reg._source.items())),id(reg._revoked),tuple(sorted(reg._revoked))))
def fact_pin(facts):
    return sha((id(facts),facts.epoch,id(facts._obs),tuple(sorted((k,id(o),o.annotation_id,o.group,occurrence(o.giver),occurrence(o.receiver),occurrence(o.context),o.status)for k,o in facts._obs.items())),
                id(facts._source_group),tuple(sorted(facts._source_group.items()))))
@dataclass(frozen=True,slots=True)
class StrictFactView:
    view:FactEvidenceWindow;expected:tuple;owner:tuple
    @classmethod
    def build(cls,facts,query):
        owner=identity();before=(reg_pin(facts.sources),reg_pin(query),fact_pin(facts));w=FactEvidenceWindow.build(facts,query)
        out=cls(w,before,owner);out.check();return out
    def check(self):
        require(identity()==self.owner,'foreign strict fact view')
        self.view.check();f=self.view.facts
        require((reg_pin(f.sources),reg_pin(self.view.query.registry),fact_pin(f))==self.expected,'complete scoped source content/identity changed')
    def qualify(self,*args):
        self.check();z=self.view.qualify(*args);self.check();return z
