"""Role-pair-specific actual source path, distinct from generic W31 bridge."""
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from coordinator import Coordinator
from role34 import RolePublic
from deep30 import PathCue
class RolePathCoordinator:
    def __init__(self,core):
        require(type(core)is Coordinator and core.current_source()[1]is not None,'current actual one-source coordinator')
        self.core=core;self.path=RolePublic(core.factor);self._seal()
    def _seal(self):self._issued=(self.core,self.path,self.core.body,self.core.factor)
    def current_source(self):
        a,b,c,f=self._issued
        require(self.core is a and self.path is b and a.body is c and a.factor is f and b.p is f and b.body.gate is c,'split role-specific source authority')
        return a.current_source()
    def sync(self):
        st=self.current_source();n=len(self.core.body.owner._journal);z=self.path.sync_after_external()
        require(z['source_replayed']is False and self.current_source()==st and n==len(self.core.body.owner._journal),'role path replayed source');return z
    def write(self,ops):
        self.current_source();z=self.core.write(ops);p=self.sync();return z|dict(role_path=p)
    def resume(self,*,budget):
        self.current_source();z=self.core.resume(budget=budget);return z|dict(role_path=self.sync())
    def rebuild_role(self):
        self.current_source();n=len(self.core.body.owner._journal)
        if self.core.factor.retired:self.core.rebuild_factor()
        self.path=RolePublic(self.core.factor);self._seal();require(len(self.core.body.owner._journal)==n,'role rebuild wrote source')
    def exchange(self,reads,factors,laws,paths):
        require(type(paths)is tuple and 1<=len(paths)<=8 and all(type(p)is PathCue for p in paths),'explicit typed role path requests')
        st=self.current_source();x=json.loads(self.core.exchange(reads,factors,laws));y=[json.loads(self.path.solve(q))for q in paths]
        require(self.current_source()==st and all(z['source_authority']is False and z['execution_permitted']is False for z in y),'actual role source cut/authority')
        return encode(x|dict(version='purple.one-owner-multi-view-role-pair.v1',role_path_resonances=y))
    def verify(self,prior,reads,factors,laws,paths):
        try:return type(prior)is bytes and prior==self.exchange(reads,factors,laws,paths)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
