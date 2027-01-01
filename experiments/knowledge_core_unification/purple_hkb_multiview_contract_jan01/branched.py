"""One authoritative source coordinator + actual independent context bank."""
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import pin
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.branch_bank import Bank
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.dormant import Dormant
from coordinator import Coordinator
from path_coordinator import PathCoordinator
from role_coordinator import RolePathCoordinator
class Branched:
    def __init__(self,body,bank):
        require(type(body)in(Coordinator,PathCoordinator,RolePathCoordinator)and type(bank)is Bank,'actual one source context bank')
        self.body=body;self.root=body if type(body)is Coordinator else body.core;self.observer=self.root.domains.actual;self.bank=bank
        require(bank.observer is self.observer and bank.old.current()and (bank.new.current()or type(bank.new)is Dormant),'actual same owner source context capability')
        self._issued=(self.body,self.root,self.observer,self.bank)
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,(self.body,self.root,self.observer,self.bank)))and self.root.domains.actual is self.observer and self.bank.observer is self.observer and self.observer.body is self.root.body,'split branch source')
        return self.body.current_source()
    def write(self,ops):
        self.current_source();g=self.root.body;prior=g.owner._atlas._state;old=pin(self.observer)
        z=self.body.write(ops);n=len(g.owner._journal)
        if old!=pin(self.observer):r=self.bank.follow_external(prior,g.transition)
        else:r=dict(status='unchanged_source',source_replayed=False)
        require(len(g.owner._journal)==n and r['source_replayed']is False,'bank replayed source');return z|dict(enrolled_branches=r)
    def resume(self,*,budget):
        self.current_source();g=self.root.body;n=len(g.owner._journal);z=self.body.resume(budget=budget);require(len(g.owner._journal)==n,'resume replayed source');return z
    def exchange(self,reads,factors,local_laws,paths,optional):
        require(type(optional)is tuple and 1<=len(optional)<=64 and all(type(f)is int and f==17 for _,f in optional),'separate typed branch feature17 only')
        require(type(local_laws)is tuple and all(type(f)is int and f==8 for _,f in local_laws),'separate local domain8 only')
        st=self.current_source()
        if type(self.body)in(PathCoordinator,RolePathCoordinator):core=json.loads(self.body.exchange(reads,factors,local_laws,paths))
        else:require(not paths,'no path adapter');core=json.loads(self.body.exchange(reads,factors,local_laws))
        d=json.loads(self.bank.exchange(optional));b=d['binding'];require([b['epoch'],b['generation'],b['source_directory']]==list(st)and self.current_source()==st,'branch source cut differs')
        return encode(core|dict(version='purple.one-owner-multi-view-branched.v1',optional_law_hypotheses=d))
