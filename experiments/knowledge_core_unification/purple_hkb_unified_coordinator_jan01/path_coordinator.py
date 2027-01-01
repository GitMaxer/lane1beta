"""One authoritative source, exact typed bridge path as a fourth read lane.

No path inference mutates source. The bridge follows the already committed
Coordinator CAS; it must share the exact same factor capability object.
No new factor model, no duplicated numerical M, no inferred context switch.
"""
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from coordinator import Coordinator
from path31 import BridgePublic
from deep30strict import PathCue

class PathCoordinator:
    def __init__(self,core):
        require(type(core)is Coordinator and core.current_source()[1]is not None,'current one-owner coordinator')
        self.core=core;self.path=BridgePublic(core.factor);self._seal()
    def _seal(self):
        self._issued=(self.core,self.path,self.core.body,self.core.factor)
    def current_source(self):
        a,b,c,f=self._issued
        require(self.core is a and self.path is b and a.body is c and a.factor is f and b.public is f and b.body.gate is c,'split or replaced source authority')
        return a.current_source()
    def sync(self):
        start=self.current_source();n=len(self.core.body.owner._journal);z=self.path.sync_after_external()
        require(z['source_replayed'] is False and len(self.core.body.owner._journal)==n and self.current_source()==start,'path view wrote source')
        return z
    def write(self,ops):
        self.current_source();z=self.core.write(ops);p=self.sync()
        require(z['source_state']==self.current_source(),'path did not follow actual source')
        return z|dict(path=p)
    def resume(self,*,budget):
        self.current_source();z=self.core.resume(budget=budget);return z|dict(path=self.sync())
    def rebuild_path(self):
        self.current_source();n=len(self.core.body.owner._journal)
        # Reconstruct the factor view once if stale; never use BridgePublic
        # rebuild which would create another factor capability under this core.
        if self.core.factor.retired:self.core.rebuild_factor()
        self.path=BridgePublic(self.core.factor);self._seal()
        require(len(self.core.body.owner._journal)==n,'path rebuild wrote source')
    def exchange(self,reads,factors,laws,paths):
        require(type(paths)is tuple and 1<=len(paths)<=8 and all(type(p)is PathCue for p in paths),'bounded typed path lane')
        begin=self.current_source();prior=json.loads(self.core.exchange(reads,factors,laws))
        p=[json.loads(self.path.solve(q))for q in paths]
        require(self.current_source()==begin,'different source cuts')
        require(all(not x['source_authority']and not x['execution_permitted']for x in p),'path lane asserted authority')
        return encode(prior|dict(version='purple.one-owner-multi-view-path.v1',path_resonances=p))
    def verify(self,prior,reads,factors,laws,paths):
        try:return type(prior)is bytes and prior==self.exchange(reads,factors,laws,paths)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
