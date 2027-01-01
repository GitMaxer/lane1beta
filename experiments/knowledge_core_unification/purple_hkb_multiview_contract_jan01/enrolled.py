"""One real source and one existing Observer; explicit optional training scope.
M observations never implicitly expand the operator's enrolled set.
"""
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.enrollment import Law,pin
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.packed import PackedLaw
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.exchange import issue as enrolled_issue
from coordinator import Coordinator
from path_coordinator import PathCoordinator
from role_coordinator import RolePathCoordinator
class Enrolled:
    def __init__(self,body,law):
        require(type(body)in(Coordinator,PathCoordinator,RolePathCoordinator)and type(law)in (Law,PackedLaw) and law.feature==17,'typed independent enrolled lane')
        self.body=body;self.root=body.core if type(body)in(PathCoordinator,RolePathCoordinator) else body;self.observer=self.root.domains.actual
        require(law.observer is self.observer and law.current(),'actual same owner source enrollment')
        self.law=law;self._seal()
    def _seal(self):self._issued=(self.body,self.root,self.observer,self.law)
    def current_source(self):
        require(all(a is b for a,b in zip(self._issued,(self.body,self.root,self.observer,self.law)))and self.root.domains.actual is self.observer and self.law.observer is self.observer and self.observer.body is self.root.body,'split enrolled authority')
        return self.body.current_source()
    def write(self,ops):
        self.current_source();g=self.root.body;prior=g.owner._atlas._state;old=pin(self.observer)
        z=self.body.write(ops);n=len(g.owner._journal)
        if old!=pin(self.observer):r=self.law.advance(prior,g.transition)
        else:r=dict(status='unchanged_source',source_replayed=False)
        require(len(g.owner._journal)==n and r['source_replayed']is False,'enrollment replayed source mutation')
        return z|dict(enrolled_law=r)
    def resume(self,*,budget):
        self.current_source();g=self.root.body;n=len(g.owner._journal);z=self.body.resume(budget=budget)
        require(len(g.owner._journal)==n,'resume replayed source');return z
    def confirm_law(self):
        self.current_source();old=self.law;self.law=old.requalify();self._seal();require(old.retired and self.law.current(),'explicit new current enrolled law');return self.law.digest
    def refit_law(self,seed,*,members=None):
        self.current_source();new,report=self.law.refit(seed,members=members)
        if new is not None:self.law=new;self._seal()
        return dict(admitted=new is not None,report=report)
    def exchange(self,reads,factors,local_laws,paths,optional):
        require(type(optional)is tuple and 1<=len(optional)<=64 and all(type(f)is int and f in (17,27,35)for _,f in optional),'independent optional features')
        require(type(local_laws)is tuple and all(type(f)is int and f==8 for _,f in local_laws),'local8 only')
        st=self.current_source()
        if type(self.body)in(PathCoordinator,RolePathCoordinator):prior=json.loads(self.body.exchange(reads,factors,local_laws,paths))
        else:require(not paths,'no path adapter');prior=json.loads(self.body.exchange(reads,factors,local_laws))
        d=json.loads(enrolled_issue(self.observer,self.law,optional));b=d['binding'];require([b['epoch'],b['generation'],b['source_directory']]==list(st)and self.current_source()==st,'enrolled feature source cut differs')
        return encode(prior|dict(version='purple.one-owner-multi-view-enrolled.v1',optional_law_hypotheses=d))
    def verify(self,prior,reads,factors,local_laws,paths,optional):
        try:return type(prior)is bytes and prior==self.exchange(reads,factors,local_laws,paths,optional)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
