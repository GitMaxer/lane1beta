"""One authoritative source CAS, multiple optional detached HKB views.

The factor, law and read lanes are explicit, not alternate factual writers.
Only actual Observation/Revocation inputs may mutate source. Optional views
are synchronized from the committed current CAS, never by replaying writes.
"""
from dataclasses import asdict
import json
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.purple_hkb_unified_carrier_jan01.bridge import issue_read
from experiments.knowledge_core_unification.purple_hkb_one_owner_domains_jan01.gate import OneOwnerDomains
from experiments.knowledge_core_unification.purple_hkb_one_body_query_jan01.exchange import issue as same_owner_issue
from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate
from carrier29 import CarrierAdapter
from public29 import FactorPublic,FactorCue
from sole_deep import SoleSurface

class Coordinator:
    """Trusted local registration, no duck-typed or peer-supplied model."""
    def __init__(self,body,domains,factor):
        require(type(body)is PersistentCompactGate and type(domains)is OneOwnerDomains and domains.actual.body is body,
                'one current exact source authority')
        require(type(factor)is FactorPublic and type(factor.a)is CarrierAdapter and type(factor.body)is SoleSurface and factor.body.gate is body,
                'one shared carrier for factor view')
        require(domains.current()and factor.a.current() is not False and factor.a.state==body._state(),'current initialized derived views')
        self.body=body;self.domains=domains;self.factor=factor;self._issued=(body,domains,factor)
    def current_source(self):
        require(self.body is self._issued[0] and self.domains is self._issued[1]and self.factor is self._issued[2],
                'foreign authority replacement')
        require(self.domains.actual.body is self.body and self.factor.body.gate is self.body,'split source writer')
        return self.body._state()
    def write(self,ops):
        require(type(ops)is tuple and 1<=len(ops)<=64 and all(type(o)in (Write,Revoke)for o in ops),
                'typed actual source receipt operations')
        old=self.current_source();n=len(self.body.owner._journal)
        if self.domains.current():
            d=self.domains.transact(ops);source=d['source_change']
        else:
            # Optional law loss does not block unrelated authoritative work.
            change=self.body.write(ops);s=self.domains.actual.sync();source=change.status
            d=dict(domain_state='retired_or_pending',source_change=source,tape_current=s.tape_current,execution_permitted=False)
        after=self.current_source();count=len(self.body.owner._journal)-n
        require(after[0]-old[0]==count,'source journal and epoch disagree')
        f=self.factor.sync_after_external()
        require(f['source_replayed'] is False and len(self.body.owner._journal)==n+count,'derived view attempted another source write')
        return dict(source_change=source,source_state=after,actual_receipt_mutations=count,domain=d,factor=f,source_replayed=False,execution_permitted=False)
    def resume(self,*,budget):
        self.current_source();n=len(self.body.owner._journal)
        if self.domains.state_admitted() and self.domains.actual.tape is not None and self.domains.actual.tape.current() and self.domains.state.token is self.domains.actual.tape.token:
            d=self.domains.resume_geometry(budget=budget)
        else:
            z=self.body.resume(budget=budget);s=self.domains.actual.sync();d=dict(source_change=z.status,tape_current=s.tape_current,domain_current=False)
        f=self.factor.sync_after_external();require(f['source_replayed'] is False and len(self.body.owner._journal)==n,'recovery wrote source')
        return dict(domain=d,factor=f,source_state=self.current_source(),execution_permitted=False)
    def rebuild_factor(self):
        n=len(self.body.owner._journal);self.current_source();self.factor=self.factor.rebuild_factor_view();self._issued=(self.body,self.domains,self.factor)
        require(len(self.body.owner._journal)==n,'rebuild wrote source')
    def sync_factor(self):
        self.current_source();return self.factor.sync_after_external()
    def exchange(self,reads,factors,laws):
        require(type(reads)is tuple and type(factors)is tuple and type(laws)is tuple and len(reads)<=16 and len(factors)<=16 and len(laws)<=64,'bounded separate lanes')
        require(all(type(p)is bytes for p in reads)and all(type(q)is FactorCue for q in factors),'typed actual requests')
        start=self.current_source()
        direct=[json.loads(issue_read(self.body,p))for p in reads]
        f=[json.loads(self.factor.propose_factor(q).wire())for q in factors]
        l=json.loads(same_owner_issue(self.domains,laws))if laws else None
        require(self.current_source()==start,'different source cuts across views')
        return encode(dict(version='purple.one-owner-multi-view.v1',source_state=start,source_epoch=start[0],
                           source_reads=direct,factor_resonances=f,domain_hypotheses=l,
                           source_authority=False,execution_permitted=False))
    def verify(self,raw,reads,factors,laws):
        try:return type(raw)is bytes and raw==self.exchange(reads,factors,laws)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError):return False
