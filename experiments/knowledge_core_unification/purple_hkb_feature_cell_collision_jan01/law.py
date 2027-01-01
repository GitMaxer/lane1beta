"""Feature-local access over actual collision-qualified rows; no global tape
retirement, no candidate source authority or automatic access resurrection.
"""
from dataclasses import asdict
import numpy as np
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,FEATURES,coordinates,same
from ..purple_hkb_deep_law_jan01.law import Result,HistoryIndex,route
from ..purple_hkb_deep_law_jan01.models import Spec,BYTE_CAP,spec_bytes,select
from ..purple_shared_law_jan01.exchange import _keys,geometry,binding,H
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard,evaluate
from ..purple_hkb_training_enrollment_jan01.enrollment import cal
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from .view import View
from .scoped import ScopedAccess
from .dormant import DormantFeature
from .enrolled import EnrolledLaw,immutable_spec,GuardLease

class Law:
    @classmethod
    def train(cls,view,feature,guard,family,seed):
        data,_=view.arrays(feature);x,y=data['fit'];a,b=data['validate'];spec,report=select(family,x,y,a,b,seed,byte_cap=BYTE_CAP);require(spec is not None and report['admitted'],'actual feature-local fit/cal refused');return cls(view,feature,spec,guard),report
    def __init__(self,view,feature,spec,guard,serial=0):
        require(type(view)in(View,ScopedAccess) and view.current()and feature in FEATURES and immutable_spec(spec) and spec_bytes(spec)<=BYTE_CAP and type(guard)is Guard and guard.feature==feature,'bounded actual collision-local operator')
        data,q=view.arrays(feature);fi=FEATURES.index(feature);x,y=data['fit'];a,b=data['validate'];require(len(x)>=24 and len(a)>=12,'actual source feature support')
        # Guard cannot overlap any quarantined same-feature training cell.
        q.cells=q.cells|frozenset(view.collisions[fi])
        if type(view)is ScopedAccess:
            require(guard.current()and all(guard.observer.tape.events[k].row.scope==view.scope for k in guard.members),'actual independent guard scope mismatch')
        mae,worst=cal(spec,data);gx,gy,*_=guard.panel(view,q);proof=evaluate(spec,q.support,gx,gy);require(proof['qualified']and view.current()and guard.current(),'independent actual noncolliding guard refused')
        self.view=view;self.feature=feature;self.spec=spec;self.stamp=view.stamps[fi];self.serial=serial;self.support=q.support;self.cal_mae=mae;self.cal_max=worst;self.fit_count=len(x);self.cal_count=len(a);self.guard=proof;self.guard_lease=GuardLease.issue(guard);self.digest=H(encode([feature,self.stamp.semantic.hex(),self.stamp.provenance.hex(),self.stamp.collision_sha,serial,mae,worst,H(spec.packed()),self.guard_lease.digest]));self.retired=False;self.reason=None;self._seal()
    def _seal(self):self._issued=(self.view,self.feature,self.spec,self.stamp,self.serial,self.support,self.cal_mae,self.cal_max,self.fit_count,self.cal_count,self.digest,self.guard_lease)
    def intact(self):
        a,f,b,c,*z=self._issued;return a is self.view and b is self.spec and c is self.stamp and f==self.feature and tuple(z)==(self.serial,self.support,self.cal_mae,self.cal_max,self.fit_count,self.cal_count,self.digest,self.guard_lease)
    def current(self):return not self.retired and self.intact()and self.guard_lease.current()and self.view.current()and self.view.cut[1]is not None and self.view.stamps[FEATURES.index(self.feature)]==self.stamp
    def retire(self,reason):self.retired=True;self.reason=str(reason);return dict(status='retired_explicit_requalification',reason=self.reason)
    def advance(self,new,transition):
        if self.retired:return dict(status='retired_explicit_requalification',reason=self.reason)
        try:
            require(self.intact()and type(new)is type(self.view)and type(new)in(View,ScopedAccess)and new.body is self.view.body and new.mode==self.view.mode and getattr(new,'scope',None)==getattr(self.view,'scope',None) and new.current()and type(transition)is Transition and transition.current()and transition.prior_state_id==id(self.view.state)and transition.prior_journal_len==self.view.journal_len,'missed actual source update')
            fi=FEATURES.index(self.feature);require(new.stamps[fi]==self.stamp and self.feature not in new.transient_features(self.view,transition),'feature-local evidence or collision changed; explicit requalification')
            self.view=new;self._seal();require(self.current(),'source changed during exact feature proof update');return dict(status='same_feature_law',retained_digest=self.digest)
        except (ValueError,TypeError,AttributeError,KeyError,IndexError)as exc:return self.retire(exc)
    def confirm(self,view,guard):
        require(self.intact()and type(view)is type(self.view)and type(view)in(View,ScopedAccess)and view.body is self.view.body and view.mode==self.view.mode and getattr(view,'scope',None)==getattr(self.view,'scope',None) and view.current(),'explicit prior access and actual current source');q=Law(view,self.feature,self.spec,guard,self.serial+1);self.retire('explicit current recalibration');return q

def issue(view,law,queries):
    require(type(view)in(View,ScopedAccess) and view.current()and type(law)in(Law,DormantFeature,EnrolledLaw) and law.view.body is view.body and type(queries)is tuple and 1<=len(queries)<=64 and all(type(f)is int and f in FEATURES for _,f in queries),'typed current collision-qualified view');g=view.body;prior=binding(g);reqkeys=tuple(_keys(req)for req,f in queries);keys=tuple(dict.fromkeys(k for row in reqkeys for k in row));require(len(keys)<=192,'bounded source keys')
    facts={k:factual(g.owner,_probe(k))for k in keys};issued=g.issued if prior['generation']is not None else None;geom,_=geometry(issued,keys,facts)if issued is not None else ({},{})
    history=HistoryIndex.issue(g.owner,capacity=4096);active=law.current()and law.view is view;routes={};rows=[];q=(law.selection if type(law)is EnrolledLaw else view.arrays(law.feature)[1])if active else None
    for (_,f),(ka,kb,target)in zip(queries,reqkeys,strict=True):
        fact=facts[target];proofs=();model=None;collision=None
        def stop(s):return Result(s,f)
        if issued is None:r=stop('pending_memory')
        elif target[3]not in SCHEMA or SCHEMA[target[3]]!=(target[4],target[6]):r=stop('unknown_role_or_relation')
        elif target in geom and f in geom[target][0]:
            l,p=geom[target][0][f];r=Result('observed_fact',f,p,l,geom[target][1])
        elif type(view)is ScopedAccess and target[0]!=view.scope:r=stop('outside_actual_context_scope')
        elif not history.current():r=stop('stale_exception_index')
        elif target in history.targets or history.overflow:r=stop('revoked_disputed_or_unknown_exception')
        elif fact.evidence.status not in ('unknown','ungrounded')and fact.evidence.pins:r=stop('target_not_qualified')
        else:
            for k in (ka,kb):
                if k not in routes:routes[k]=route(g.owner,k)
            a,b=routes[ka],routes[kb];cell=None
            if a is None or b is None or not same(a.after,b.before):r=stop('unqualified_prefix')
            else:
                try:cell=coordinates(a.row,b.row,target,g.owner.roles)
                except ValueError:r=stop('unknown_chain')
            if cell is not None:
                collision=view.collision(f,cell)
                if collision is not None:r=stop('actual_enrolled_consensus_cell_overlap'if collision[0]=='duplicate_agree_consensus'else'feature_cell_quarantined')
                elif not active:r=stop('stale_or_unqualified_feature_law')
                elif f!=law.feature:r=stop('no_qualified_law')
                elif any(h in q.groups for h in a.groups+b.groups)or any(e in q.entities for e in(a.row.left,a.row.right,b.row.left,b.row.right)):r=stop('actual_enrolled_scope_overlap')
                elif cell in q.cells:r=stop('actual_enrolled_cell_overlap')
                elif any(v not in s for v,s in zip(cell,law.support,strict=True)):r=stop('outside_fit_support')
                elif ka not in geom or kb not in geom or f not in geom[kb][0]:r=stop('unrecoverable_prefix')
                else:
                    alpha=float(law.spec.predict(np.array([cell]))[0]);require(np.isfinite(alpha)and 0<=alpha<=1,'law outside domain');p=np.asarray(geom[kb][0][f][1]);v=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)));r=Result('hypothesis',f,v,None,tuple(sorted(a.pins+b.pins)),law.stamp.provenance.hex(),law.cal_max,alpha);proofs=((ka,geom[ka][1]),(kb,geom[kb][1]));model=dict(digest=law.digest,feature=f,semantic=law.stamp.semantic.hex(),provenance=law.stamp.provenance.hex(),collision_sha=law.stamp.collision_sha,fit_count=law.fit_count,cal_count=law.cal_count,cal_max=law.cal_max,serial=law.serial)
                    if type(law)is EnrolledLaw:model['independent_guard_provenance']=law.guard.digest
                    elif type(law)is Law:model['independent_guard_provenance']=law.guard_lease.digest
        rows.append(dict(result=asdict(r),factual=asdict(fact.evidence),model=model,collision=collision,blue=dict(origin='observed_geometry'if r.status=='observed_fact'else'hypothetical_geometry'if r.status=='hypothesis'else'unavailable',weights=r.weights,ordinal=r.level,feature=f,confidence=None,source_authority=False,execution_permitted=False),yellow=dict(status=r.status,typed_target=target,prefix_proofs=proofs,token_id=None,logit=None,physical_state=None,source_authority=False,execution_permitted=False)))
    wire=encode(dict(type='purple.feature-local-cell-collision.v1',binding=prior,request_sha=H(encode([(k,f)for k,(_,f)in zip(reqkeys,queries,strict=True)])),results=rows,source_authority=False,execution_permitted=False))
    require(view.current()and binding(g)==prior and history.current()and(issued is None or issued.current())and(not active or law.current()),'changed current actual collision proof or independent guard');return wire
