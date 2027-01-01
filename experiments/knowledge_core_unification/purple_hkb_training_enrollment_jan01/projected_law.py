"""Actual source-qualified scoped numerical access operator.
No authority outside explicit finite domain; same enrolled-source proof.
Projection exact at issuance, only explicit same-semantic requalification.
"""
from hashlib import sha256
import numpy as np
from ..hkb.contract import require
from ..purple_hkb_deep_law_jan01.models import CAL_MAE,CAL_MAX,spec_bytes
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .enrollment import selected,pin,H,PACK_BUILD_WORKSPACE
from .packed import PackedLaw,PackedSelected
from .wire_projection import WireOperator

def scoped_cal(wire,data):
    fx,fy=data['fit'];cx,cy=data['validate'];sup=wire.support
    mask=lambda x:np.array([all(int(z) in v for z,v in zip(row,sup,strict=True))for row in x],dtype=bool)
    fm=mask(fx);cm=mask(cx);require(int(fm.sum())>=24 and int(cm.sum())>=12,'actual in-scope fit/cal support')
    y=wire.predict(cx[cm]);require(np.isfinite(y).all()and np.all(y>=0)and np.all(y<=1),'bounded current scoped calibration')
    e=np.abs(y-cy[cm]);mae=float(e.mean());worst=float(e.max());require(mae<=CAL_MAE and worst<=CAL_MAX,'actual independent scoped cal failure')
    return mae,worst,int(fm.sum()),int(cm.sum())

class ProjectedLaw(PackedLaw):
    @classmethod
    def from_packed(cls,raw,support):
        require(type(raw)is PackedLaw and raw.current(),'explicit qualified actual full operator')
        raw.audit();require(type(support)is tuple and all(set(v)<=set(a)for v,a in zip(support,raw.selection.support,strict=True)),'scope subset of actually admitted support')
        wire=WireOperator.from_spec(raw.spec,support)
        p=cls._qualify(raw.observer,raw.feature,raw.members,wire,raw.serial,raw.selection.semantic,raw.digest)
        require(raw.current()and p.current(),'source changed during projection')
        return p
    @classmethod
    def _qualify(cls,observer,feature,members,wire,serial,expected_semantic,original_digest):
        require(type(wire)is WireOperator and spec_bytes(wire)<=4096 and type(original_digest)is str and len(original_digest)==64,'bounded explicit projected wire proof')
        q,data=selected(observer,feature,members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
        require(q.semantic==expected_semantic and all(set(v)<=set(a)for v,a in zip(wire.support,q.support,strict=True)),'projected semantic/support source mismatch')
        ncells=wire.audit();mae,worst,nfit,ncal=scoped_cal(wire,data);packed=PackedSelected.make(q)
        obj=object.__new__(cls);obj.observer=observer;obj.spec=wire;obj.feature=feature;obj.selection=packed;obj.serial=serial;obj.cal_mae=mae;obj.cal_max=worst
        obj.original_access_digest=original_digest;obj.scoped_fit=nfit;obj.scoped_cal=ncal;obj.scoped_cells=ncells
        obj.digest=H(['projected-actual-scope',original_digest,q.semantic,q.provenance,serial,nfit,ncal,mae,worst,sha256(wire.raw).hexdigest()])
        obj.build_metadata_heap=heap((q,packed));require(obj.build_metadata_heap<=PACK_BUILD_WORKSPACE,'transient packed source proof workspace cap')
        obj.source=pin(observer);obj._source_issue=obj.source;obj._retired=False;obj.reason=None
        obj._issue=(observer,observer.tape,wire,packed,feature,serial,mae,worst,obj.digest)
        obj._projection_meta=(obj.original_access_digest,nfit,ncal,ncells)
        require(obj.current(),'actual current projected source qualification')
        return obj
    def intact(self):
        return super().intact()and self._projection_meta==(self.original_access_digest,self.scoped_fit,self.scoped_cal,self.scoped_cells)
    def requalify(self):
        require(self.intact()and self.observer.tape is not None and self.observer.tape.current(),'explicit genuine prior scoped proof')
        q=ProjectedLaw._qualify(self.observer,self.feature,self.members,self.spec,self.serial+1,self.selection.semantic,self.original_access_digest)
        self.retire('explicit new projected handle');return q
    def refit(self,*args,**kwargs):
        raise ValueError('projected scope cannot refit outside retained operator: explicitly train a new full source-qualified operator')
    def audit(self):
        require(self.source_current(),'actual current projected enrollment')
        q,data=selected(self.observer,self.feature,self.members,independent=True,metadata_cap=PACK_BUILD_WORKSPACE);a,m,nf,nc=scoped_cal(self.spec,data)
        require(PackedSelected.make(q)==self.selection and a==self.cal_mae and m==self.cal_max and nf==self.scoped_fit and nc==self.scoped_cal and self.spec.audit()==self.scoped_cells,'complete actual current projected scope proof')
        return dict(members=len(self.selection.member_ids),selection_heap=heap(self.selection),model_heap=spec_bytes(self.spec),source_replayed=False,scoped_fit=nf,scoped_cal=nc,scoped_cells=self.scoped_cells,original_access_digest=self.original_access_digest)
