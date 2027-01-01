"""One actual source checkpoint with exact selected scope/feature masks.
Only immutable numerical operator and 256-byte exact cell membership stored;
source-derived receipt roster rebuilt, independent guard required. Dormant
scope retains no hypothesis authority until explicit same-semantic proof.
"""
from dataclasses import dataclass
from ..hkb.contract import encode,decode,keys,require
from ..purple_hkb_checkpoint_jan01.checkpoint import Capture,digest,hexsha,LIMIT
from ..purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture,restore as body_restore
from ..purple_hkb_training_enrollment_jan01.branch_checkpoint import model_wire,model_load,cut
from ..purple_hkb_training_enrollment_jan01.packed import Cells
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_deep_law_jan01.models import Spec,spec_bytes
from .view import View
from .scoped import ScopedAccess
from .enrolled import EnrolledLaw,selected
from .dormant import DormantFeature
from .checkpoint import base,stamp_wire,rebind_dormant,EXTRA,BOUND
VERSION='purple.hkb.enrolled-feature-cell-checkpoint.v1'

def descriptor(law):
    if type(law)is DormantFeature:
        v=decode(law.descriptor,EXTRA);spec,_=parse(v);require(law.retired is True and type(law.view)in(View,ScopedAccess)and law.view.current()and encode(v)==law.descriptor and v['active']is False and v['feature']==law.feature and spec==law.spec and v['mode']==base(law.view).mode and v['scope']==getattr(law.view,'scope',None),'inert exact dormant descriptor only');return v
    require(type(law)is EnrolledLaw and law.intact()and(law.current()or law.retired),'genuine prior exact selected operator');return dict(active=law.current(),feature=law.feature,scope=getattr(law.view,'scope',None),mode=base(law.view).mode,stamp=stamp_wire(law.stamp),serial=law.serial,mask=law.selection.cells.raw.hex(),model=model_wire(law.spec))

def parse(v):
    keys(v,'active feature scope mode stamp serial mask model');require(type(v['active'])is bool and type(v['feature'])is int and v['feature']in FEATURES and v['mode']in('strict','exact_consensus')and(v['scope']is None or ortype_str(v['scope'])),'typed explicit enrolled scope');require(type(v['serial'])is int and 0<=v['serial']<2**32-1,'bounded explicit serial');s=v['stamp'];keys(s,'semantic provenance collision_sha count');require(all(hexsha(s[k])for k in('semantic','provenance','collision_sha'))and type(s['count'])is int and 0<s['count']<=2048,'exact selected proof')
    x=v['mask'];require(type(x)is str and len(x)==512,'exact bounded membership mask');raw=bytes.fromhex(x);require(raw.hex()==x and sum(b.bit_count()for b in raw)==s['count'],'canonical exact membership count');m=model_load(v['model']);require(type(m)is Spec and spec_bytes(m)<=4096,'bounded exact selected law');return m,Cells(raw)

def ortype_str(x):return type(x)is str and 0<len(x)<=128

def policy(ds):
    require(type(ds)in(tuple,list)and 1<=len(ds)<=8,'bounded enrolled bank');r=[parse(z)for z in ds];require(any(z['active']for z in ds)and len({z['mode']for z in ds})==1 and len({(z['scope'],z['feature'])for z in ds})==len(ds)and sum(spec_bytes(m)for m,_ in r)<=4096,'one collision policy, unique local scope and model cap')

def capture(laws):
    require(type(laws)is tuple and 1<=len(laws)<=8 and all(type(l)in(EnrolledLaw,DormantFeature)for l in laws),'explicit bounded prior enrolled bank');body=laws[0].view.body;require(all(l.view.body is body for l in laws),'one actual authoritative source');st=body._state();c=cut(body);ds=tuple(descriptor(l)for l in laws);policy(ds);sole=body_capture(body);raw=encode(dict(version=VERSION,body=decode(sole.raw,LIMIT),body_sha=sole.sha256,source_cut=c,laws=ds));require(len(raw)<=BOUND and body._state()==st and cut(body)==c and all(not v['active'] or l.current()for v,l in zip(ds,laws,strict=True)),'actual source or independent guard changed during capture');return Capture(raw,digest(raw),st[0],False)

@dataclass(frozen=True,slots=True)
class Prepared:
    body:object
    source_cut:tuple
    descriptors:bytes
    _used:bool=False
    def admit(self,guards):
        require(not self._used and cut(self.body)==self.source_cut and self.body._state()[1]is not None,'current unconsumed source checkpoint');ds=decode(self.descriptors,EXTRA);policy(ds);require(type(guards)is tuple and len(guards)==len(ds),'explicit actual independent guard roster');root=View(self.body,mode=ds[0]['mode']);scopes={};out=[]
        for v,guard in zip(ds,guards,strict=True):
            spec,m=parse(v);s=v['scope'];view=root
            if s is not None:
                if s not in scopes:scopes[s]=ScopedAccess(root,s)
                view=scopes[s]
            if v['active']:
                q,_=selected(view,v['feature'],m);require(stamp_wire(q.stamp)==v['stamp'],'actual cold selected source mismatch');out.append(EnrolledLaw(view,v['feature'],m,spec,guard,v['serial']+1))
            else:out.append(DormantFeature(view,v['feature'],spec,encode(v)))
        require(cut(self.body)==self.source_cut and all(not v['active'] or l.current()for v,l in zip(ds,out,strict=True)),'actual source or independent guard changed during cold selected admission');object.__setattr__(self,'_used',True);return root,tuple(out)

def prepare(raw,*,expected_sha256):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted external checkpoint version pin');v=decode(raw,BOUND);keys(v,'version body body_sha source_cut laws');require(v['version']==VERSION and encode(v)==raw,'exact canonical selected feature checkpoint');policy(v['laws']);b=body_restore(encode(v['body']),expected_sha256=v['body_sha']);c=cut(b);require(encode(c)==encode(v['source_cut'])and b._state()[1]is not None,'actual source and current geometry cut');return Prepared(b,c,encode(v['laws']))

def admit_dormant(law,guard):
    require(type(law)is DormantFeature and law.retired is True and law.view.current(),'explicit current dormant descriptor');v=decode(law.descriptor,EXTRA);spec,m=parse(v);require(not v['active']and v['feature']==law.feature and spec==law.spec and v['mode']==base(law.view).mode and v['scope']==getattr(law.view,'scope',None),'exact dormant typed descriptor');q,_=selected(law.view,law.feature,m);now=stamp_wire(q.stamp);require(all(now[k]==v['stamp'][k]for k in ('semantic','collision_sha','count')),'prior selected semantic scope not restored: explicit new training required');return EnrolledLaw(law.view,law.feature,m,law.spec,guard,v['serial']+1)
