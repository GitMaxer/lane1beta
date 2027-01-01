"""One real Observer/Tape for domain8 and optional distinct feature laws.
Cache observes exact already-committed source transition; no second writer.
The feature8 packed-domain lane remains independent of optional TapeLaw
feature17/27/35 capabilities. No automatic rebind of stale laws.
"""
from types import MappingProxyType
import json
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_fast_tape_jan01.law import TapeLaw,rebind,train
from experiments.knowledge_core_unification.purple_shared_law_cache_jan01.cache import MetadataCache,pin
from experiments.knowledge_core_unification.purple_multilaw_batch_jan01.exchange import issue as multi_issue
from coordinator import Coordinator
from path_coordinator import PathCoordinator
FEATURES=(17,27,35)

class Mixed:
    def __init__(self,body,laws,*,cache_budget=512<<10):
        require(type(body)in(Coordinator,PathCoordinator)and type(laws)is dict and set(laws)<=set(FEATURES),'explicit optional independent feature map')
        self.body=body;self.root=body.core if type(body)is PathCoordinator else body;self.observer=self.root.domains.actual
        require(all(l is None or(type(l)is TapeLaw and l.feature==f and l.tape is self.observer.tape and l.current())for f,l in laws.items()),'actual current same-owner feature capabilities')
        self.laws=MappingProxyType({f:laws.get(f)for f in FEATURES});self.cache=MetadataCache(self.observer,cache_budget)
        self._seal()
    def _seal(self):
        self._issued=(self.body,self.root,self.observer,self.cache,self.laws)
    def current_source(self):
        require(all(x is y for x,y in zip(self._issued,(self.body,self.root,self.observer,self.cache,self.laws)))and self.root.domains.actual is self.observer and self.cache.body is self.observer and self.observer.body is self.root.body,'separate optional feature writer')
        return self.body.current_source()
    def write(self,ops):
        self.current_source();g=self.root.body;ready=self.cache.ensure();prior=g.owner._atlas._state;old=pin(g)
        z=self.body.write(ops);n=len(g.owner._journal)
        if old!=pin(g) and ready:self.cache.advance(prior,g.transition)
        require(len(g.owner._journal)==n,'cache replayed a source mutation')
        return z|dict(optional_laws={str(f):'current'if l is not None and l.current()else'stale_or_unqualified'for f,l in self.laws.items()},cache=self.cache.accounting())
    def resume(self,*,budget):
        self.current_source();g=self.root.body;n=len(g.owner._journal);z=self.body.resume(budget=budget)
        require(len(g.owner._journal)==n,'resume replayed source');return z
    def confirm_law(self,feature):
        self.current_source();require(type(feature)is int and feature in FEATURES and self.laws[feature]is not None,'explicit prior feature capability')
        prior=self.laws[feature];new=rebind(prior);require(new.current()and new.tape is self.observer.tape,'current law rebind')
        self.laws=MappingProxyType(dict(self.laws)|{feature:new});self._seal();return new.digest
    def fit_law(self,feature,seed):
        self.current_source();require(type(feature)is int and feature in FEATURES and self.observer.status().law_ready,'current actual source and geometry')
        previous=self.laws[feature];_,report,selected,_,_=train(self.observer.tape,seed,features=(feature,))
        # Nonqualifying feature is an explicit refusal, never reuse stale model.
        law=selected.get(feature)
        if law is not None:require(law.current()and law.tape is self.observer.tape,'fresh actual law')
        self.laws=MappingProxyType(dict(self.laws)|{feature:law});self._seal()
        return dict(previous_retired=previous is not law,admitted=law is not None,report={str(k):v for k,v in report.items()})
    def exchange(self,reads,factors,local_laws,paths,optional):
        require(type(optional)is tuple and 1<=len(optional)<=64 and all(type(f)is int and f in FEATURES for _,f in optional),'strict optional feature requests')
        require(type(local_laws)is tuple and all(f==8 and type(f)is int for _,f in local_laws),'local domain8 only')
        st=self.current_source()
        if type(self.body)is PathCoordinator:prior=json.loads(self.body.exchange(reads,factors,local_laws,paths))
        else:require(not paths,'no path adapter');prior=json.loads(self.body.exchange(reads,factors,local_laws))
        laws={f:self.laws[f]for _,f in optional};raw,metrics=multi_issue(self.cache,laws,optional);d=json.loads(raw);binding=d['binding']
        require([binding['epoch'],binding['generation'],binding['source_directory']]==list(st)and self.current_source()==st,'optional feature source cut differs')
        return encode(prior|dict(version='purple.one-owner-multi-view-feature.v1',optional_law_hypotheses=d))
    def verify(self,prior,reads,factors,local_laws,paths,optional):
        try:return type(prior)is bytes and prior==self.exchange(reads,factors,local_laws,paths,optional)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError,OverflowError):return False
