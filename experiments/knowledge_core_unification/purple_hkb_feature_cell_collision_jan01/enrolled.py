"""Exact explicit membership over feature/scope-local qualified cells.
One bounded 2048-bit cell mask and exact actual source Merkle commitments.
New unrelated cells don't overwrite the learned access operator; if selected
source membership/provenance changes, sticky retire. No hidden consensus.
"""
from dataclasses import dataclass
import weakref
import numpy as np
from ..hkb.contract import encode,require
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_deep_law_jan01.models import Spec,BYTE_CAP,spec_bytes,select
from ..purple_hkb_fast_tape_jan01.tape import apply,flat,leaves,sem,prov,count
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard,evaluate
from ..purple_hkb_training_enrollment_jan01.enrollment import cal,META_CAP,pin
from ..purple_hkb_training_enrollment_jan01.packed import Cells,VarSet
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from ..purple_shared_law_jan01.exchange import H
from .view import View,FeatureStamp
from .scoped import ScopedAccess

@dataclass(frozen=True,slots=True)
class GuardLease:
    """Independent actual guard stays externally owned. Only a weak current
    observer capability + exact immutable source stamp, never its M/Atlas.
    If external authority disappears or changes, refuse until explicit guard.
    """
    observer_ref:object
    identities:tuple
    namespace:str
    root:bytes
    epoch:int
    journal_len:int
    feature:int
    members_sha:str
    digest:str
    @classmethod
    def issue(cls,guard):
        require(type(guard)is Guard and guard.current(),'actual current independent guard lease');o=guard.observer;p=pin(o);members=H(encode(guard.members));sha=H(encode([p.owner.namespace,p.root.hex(),p.epoch,p.journal_len,guard.feature,members]));return cls(weakref.ref(o),(id(p.owner),id(p.atlas),p.state_id),p.owner.namespace,p.root,p.epoch,p.journal_len,guard.feature,members,sha)
    def current(self):
        try:
            o=self.observer_ref()
            if o is None:return False
            p=pin(o);return (id(p.owner),id(p.atlas),p.state_id)==self.identities and p.owner.namespace==self.namespace and (p.root,p.epoch,p.journal_len)==(self.root,self.epoch,self.journal_len)and H(encode([self.namespace,self.root.hex(),self.epoch,self.journal_len,self.feature,self.members_sha]))==self.digest
        except (ValueError,TypeError,AttributeError):return False

@dataclass(frozen=True,slots=True)
class Enrollment:
    cells:Cells
    groups:VarSet
    entities:VarSet
    support:tuple
    stamp:FeatureStamp
    fit_count:int
    cal_count:int

def immutable_spec(spec):
    return type(spec)is Spec and type(spec.family)is str and spec.family in ("rule","memo","tt","cp","matrix") and type(spec.shape)is tuple and all(type(n)is int and n>0 for n in spec.shape) and type(spec.rank)is int and spec.rank>=0 and type(spec.blobs)is tuple and all(type(b)is bytes for b in spec.blobs)

def mask_for(view,f):require(type(view)in(View,ScopedAccess)and view.current()and f in FEATURES,'actual current feature');return Cells.make(c.cell for c in leaves(view.roots[FEATURES.index(f)]))

def selected(view,feature,mask):
    require(type(view)in(View,ScopedAccess)and view.current()and feature in FEATURES and type(mask)is Cells and type(mask.raw)is bytes and len(mask.raw)==256,'bounded exact cell membership');fi=FEATURES.index(feature);expected=sum(b.bit_count()for b in mask.raw);u={};groups=set();ents=set();rows={'fit':[],'validate':[]};collision=[]
    for c in leaves(view.roots[fi]):
        if c.cell not in mask:continue
        require(flat(c.cell)not in u,'ambiguous actual selected cell');u[flat(c.cell)]=c;rows[c.part].append((c.cell,c.alphas[fi]));groups.update(c.groups)
        for k in c.events:s=view.events[k];ents.update((s.row.left,s.row.right))
        z=view.collisions[fi].get(c.cell)
        if z is not None:require(z[0]=='duplicate_agree_consensus','selected conflicting source cell');collision.append((c.cell,z))
    require(len(u)==expected and expected>0,'selected feature/scope cell missing or quarantined');d={k:(np.array([x for x,y in sorted(v)],dtype=int).reshape(-1,6),np.array([y for x,y in sorted(v)],dtype=float))for k,v in rows.items()};x,y=d['fit'];a,b=d['validate'];require(len(x)>=24 and len(a)>=12,'actual selected fit/cal source support');support=tuple(tuple(map(int,np.unique(x[:,k])))for k in range(6));r,_=apply(None,u,fi);st=FeatureStamp(sem(r),prov(r),H(encode([getattr(view,'scope',None),view.mode,sorted(collision)])),count(r));q=Enrollment(mask,VarSet.make(groups,'text'),VarSet.make(ents,'text'),support,st,len(x),len(a));require(heap(q)<=META_CAP and view.current(),'bounded exact selected source metadata');return q,d

class EnrolledLaw:
    @classmethod
    def train(cls,view,feature,guard,family,seed,*,mask=None):
        mask=mask_for(view,feature)if mask is None else mask;q,d=selected(view,feature,mask);x,y=d['fit'];a,b=d['validate'];spec,p=select(family,x,y,a,b,seed,byte_cap=BYTE_CAP);require(spec is not None and p['admitted'],'actual selected feature law fit/cal refused');return cls(view,feature,mask,spec,guard),p
    def __init__(self,view,feature,mask,spec,guard,serial=0):
        require(immutable_spec(spec) and spec_bytes(spec)<=BYTE_CAP and type(guard)is Guard and guard.feature==feature,'bounded actual explicitly enrolled operator');q,d=selected(view,feature,mask)
        if type(view)is ScopedAccess:require(guard.current()and all(guard.observer.tape.events[k].row.scope==view.scope for k in guard.members),'actual independent guard scope mismatch')
        mae,worst=cal(spec,d);x,y,_,_,guard_cells=guard.panel(view,q);require(not (guard_cells & set(view.collisions[FEATURES.index(feature)])),'independent guard cell quarantined in actual view');proof=evaluate(spec,q.support,x,y);require(proof['qualified'] and view.current()and guard.current(),'independent actual selected guard refused');self.view=view;self.feature=feature;self.spec=spec;self.selection=q;self.stamp=q.stamp;self.serial=serial;self.support=q.support;self.cal_mae=mae;self.cal_max=worst;self.fit_count=q.fit_count;self.cal_count=q.cal_count;self.guard=GuardLease.issue(guard);self.guard_metrics=proof;self.digest=H(encode([feature,getattr(view,'scope',None),mask.raw.hex(),q.stamp.semantic.hex(),q.stamp.provenance.hex(),q.stamp.collision_sha,serial,mae,worst,H(spec.packed()),self.guard.digest]));self.retired=False;self.reason=None;self._seal()
    def _seal(self):self._issued=(self.view,self.spec,self.selection,self.guard,self.stamp,self.feature,self.serial,self.support,self.cal_mae,self.cal_max,self.fit_count,self.cal_count,self.digest)
    def intact(self):
        a=(self.view,self.spec,self.selection,self.guard,self.stamp);return all(x is y for x,y in zip(a,self._issued[:5],strict=True))and self._issued[5:]==(self.feature,self.serial,self.support,self.cal_mae,self.cal_max,self.fit_count,self.cal_count,self.digest)
    def source_current(self):return not self.retired and self.intact()and self.view.current()and self.guard.current()
    def current(self):return self.source_current()and self.view.cut[1]is not None
    def retire(self,reason):self.retired=True;self.reason=str(reason);return dict(status='retired_explicit_requalification',reason=self.reason)
    def advance(self,new,transition):
        if self.retired:return dict(status='retired_explicit_requalification',reason=self.reason)
        try:
            require(self.intact()and type(new)is type(self.view)and new.body is self.view.body and new.mode==self.view.mode and getattr(new,'scope',None)==getattr(self.view,'scope',None)and new.current()and type(transition)is Transition and transition.current()and transition.prior_state_id==id(self.view.state)and transition.prior_journal_len==self.view.journal_len,'missed actual source update')
            q,_=selected(new,self.feature,self.selection.cells);require(q==self.selection and self.feature not in new.transient_features(self.view,transition)and self.guard.current(),'selected actual source membership/provenance or independent guard changed')
            self.view=new;self._seal();require(self.source_current(),'changed selected access');return dict(status='same_enrolled_feature_law'if self.current()else'same_enrolled_feature_law_geometry_pending',retained_digest=self.digest,metadata_heap=heap(self.selection))
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:return self.retire(exc)
    def resume_geometry(self,view):
        if self.retired:return dict(status='retired_explicit_requalification',reason=self.reason)
        try:
            require(self.intact()and type(view)is type(self.view)and view.body is self.view.body and getattr(view,'scope',None)==getattr(self.view,'scope',None)and view.mode==self.view.mode and view.current()and self.view.state is view.state and self.view.journal_len==view.journal_len and self.view.cut[1]is None and view.cut[1]is not None and self.view.cut[0]==view.cut[0]and self.view.cut[2]==view.cut[2],'actual pending geometry resume without source mutation')
            q,_=selected(view,self.feature,self.selection.cells);require(q==self.selection and self.guard.current(),'source proof changed during geometry resume');self.view=view;self._seal();require(self.current(),'current resumed enrolled access');return dict(status='same_enrolled_feature_law_geometry_resumed',retained_digest=self.digest)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:return self.retire(exc)
    def confirm(self,view,guard):
        require(self.intact()and type(view)is type(self.view)and view.body is self.view.body and view.mode==self.view.mode and getattr(view,'scope',None)==getattr(self.view,'scope',None)and view.current(),'explicit prior actual scope law');q,_=selected(view,self.feature,self.selection.cells);require(q.stamp.semantic==self.stamp.semantic and q.stamp.collision_sha==self.stamp.collision_sha and q.stamp.count==self.stamp.count,'prior semantic membership not restored: explicit refit needed');z=EnrolledLaw(view,self.feature,self.selection.cells,self.spec,guard,self.serial+1);self.retire('explicit current selected requalification');return z
