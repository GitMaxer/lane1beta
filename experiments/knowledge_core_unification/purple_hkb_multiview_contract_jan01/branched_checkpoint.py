"""One combined cold-checkpoint source; no duplicate M or source history.
The core checkpoint owns source, local8 and factor policy. The role path is
reconstructed from actual semantic-role observations. Branch descriptors are
only optional access candidates, separately qualified with local source and
explicit independent guard receipts. No new-source authority or auto revival.
"""
from dataclasses import dataclass
from experiments.knowledge_core_unification.hkb.contract import encode,decode,keys,require
from experiments.knowledge_core_unification.purple_hkb_checkpoint_jan01.checkpoint import Capture,digest,hexsha
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.branch_checkpoint import descriptor,parse,qualify,cut,EXTRA
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.branch_bank import Bank
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.dormant import Dormant
from experiments.knowledge_core_unification.purple_hkb_training_enrollment_jan01.wire_projection import WireOperator
from experiments.knowledge_core_unification.purple_hkb_deep_law_jan01.models import Spec,SHAPE,BYTE_CAP,spec_bytes
from coordinator import Coordinator
from role_coordinator import RolePathCoordinator
from restart import capture as core_capture,prepare as core_prepare,BOUND as CORE_BOUND
from branched import Branched
VERSION='purple.hkb-typed-branched-multiview-checkpoint.v1';BOUND=CORE_BOUND+EXTRA

def policy(n,o,axis,cats):
    require(type(axis)is int and 0<=axis<len(SHAPE)and type(cats)is tuple and cats and tuple(sorted(set(cats)))==cats and all(type(i)is int and 0<=i<SHAPE[axis]for i in cats),'explicit typed context selector')
    _,os,om=parse(o);_,ns,nm=parse(n)
    require(o['active']and type(om)is Spec and o['feature']==n['feature']==17 and not(set(os[axis])&set(cats))and set(cats)<=set(ns[axis])and spec_bytes(om)+spec_bytes(nm)<=BYTE_CAP,'actual disjoint context policy')
    if type(nm)is WireOperator:require(nm.support[axis]==cats,'exact projected context')

def capture(m):
    require(type(m)is Branched and type(m.body)is RolePathCoordinator and m.bank.old.current(),'exact current role-typed one source')
    st=m.current_source();prior=cut(m.root.body);q=m.body.path;q.index.current()
    c=core_capture(m.root);o,n=descriptor(m.bank.old),descriptor(m.bank.new);a=m.bank.axis;cats=m.bank.categories;policy(n,o,a,cats)
    v=dict(version=VERSION,core=decode(c.raw,CORE_BOUND),core_sha=c.sha256,axis=a,categories=cats,old=o,new=n)
    raw=encode(v);require(len(raw)<=BOUND and m.current_source()==st and cut(m.root.body)==prior ,'combined current source cut');q.index.current()
    return Capture(raw,digest(raw),st[0],False)

@dataclass(frozen=True,slots=True)
class Prepared:
    core:object
    old:bytes
    new:bytes
    axis:int
    categories:tuple
    def admit(self,old_guard,*,new_guard=None):
        # If any independent view fails, no combined authority is issued.
        # A fresh prepare is needed after a consumed core candidate.
        c=self.core.admit();obs=c.domains.actual;st=cut(c.body)
        o=decode(self.old,EXTRA);n=decode(self.new,EXTRA);old=qualify(obs,o,old_guard,axis=self.axis,categories=self.categories,is_new=False,strict_provenance=True)
        if n['active']:new=qualify(obs,n,new_guard,axis=self.axis,categories=self.categories,is_new=True,strict_provenance=True)
        else:
            _,_,spec=parse(n);new=Dormant(obs,17,spec,self.new)
        role=RolePathCoordinator(c);bank=Bank(old,new,self.axis,self.categories);m=Branched(role,bank)
        require(cut(c.body)==st and m.bank.observer is c.domains.actual ,'actual same observer and unchanged source');role.path.index.current()
        return m

def prepare(raw,*,expected_sha256,theta):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted external combined checkpoint version')
    v=decode(raw,BOUND);keys(v,'version core core_sha axis categories old new');require(v['version']==VERSION and encode(v)==raw,'exact canonical combined checkpoint')
    a=v['axis'];cats=tuple(v['categories']);policy(v['new'],v['old'],a,cats)
    c=core_prepare(encode(v['core']),expected_sha256=v['core_sha'],theta=theta);require(c.body._state()[1]is not None,'current geometry only; pending recovery separate')
    return Prepared(c,encode(v['old']),encode(v['new']),a,cats)
