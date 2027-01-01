"""Single actual M/source checkpoint with collision-aware scoped access.
Trusted external version pin; cold source reconstruction and independent
actual guard for active access; retired descriptors permanently inert until
explicit new current-source guard. No serialized training arrays.
"""
from dataclasses import dataclass
from ..hkb.contract import encode,decode,keys,require
from ..purple_hkb_checkpoint_jan01.checkpoint import Capture,digest,hexsha,LIMIT
from ..purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture,restore as body_restore
from ..purple_hkb_training_enrollment_jan01.branch_checkpoint import model_wire,model_load,cut
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from ..purple_hkb_deep_law_jan01.models import Spec,BYTE_CAP,spec_bytes
from ..purple_hkb_persistent_sole_jan01.transition import Transition
from .view import View,FeatureStamp
from .scoped import ScopedAccess
from .law import Law
from .dormant import DormantFeature
VERSION='purple.hkb.feature-cell-checkpoint.v1';EXTRA=512*1024;BOUND=LIMIT+EXTRA

def base(view):return view.parent if type(view)is ScopedAccess else view

def stamp_wire(s):return dict(semantic=s.semantic.hex(),provenance=s.provenance.hex(),collision_sha=s.collision_sha,count=s.count)

def descriptor(law):
    if type(law)is DormantFeature:
        v=decode(law.descriptor,EXTRA);spec=parse(v);require(law.retired is True and type(law.view)in(View,ScopedAccess)and law.view.current()and encode(v)==law.descriptor and v['active']is False and v['feature']==law.feature and spec==law.spec and v['mode']==base(law.view).mode and v['scope']==getattr(law.view,'scope',None),'inert exact dormant descriptor only');return v
    require(type(law)is Law and law.intact()and (law.current()or law.retired),'genuine issued feature-local access only')
    return dict(active=law.current(),feature=law.feature,scope=getattr(law.view,'scope',None),mode=base(law.view).mode,stamp=stamp_wire(law.stamp),serial=law.serial,model=model_wire(law.spec))

def parse(v):
    keys(v,'active feature scope mode stamp serial model');require(type(v['active'])is bool and type(v['feature'])is int and v['feature']in FEATURES and v['mode']in('strict','exact_consensus')and (v['scope']is None or(type(v['scope'])is str and 0<len(v['scope'])<=128))and type(v['serial'])is int and 0<=v['serial']<2**32-1,'typed feature/scope descriptor')
    s=v['stamp'];keys(s,'semantic provenance collision_sha count');require(all(hexsha(s[k])for k in('semantic','provenance','collision_sha'))and type(s['count'])is int and 0<s['count']<=4096,'bounded actual feature roots')
    m=model_load(v['model']);require(type(m)is Spec and spec_bytes(m)<=BYTE_CAP,'bounded full law access descriptor');return m

def capture(laws):
    require(type(laws)is tuple and 1<=len(laws)<=8 and all(type(l)in(Law,DormantFeature)for l in laws),'explicit bounded actual access bank');body=laws[0].view.body;st=body._state();c=cut(body)
    ds=tuple(descriptor(l)for l in laws);require(all(l.view.body is body for l in laws)and len({v['mode']for v in ds})==1 and len({(v['scope'],v['feature'])for v in ds})==len(ds),'one source and one collision policy, unique typed scopes')
    require(any(v['active']for v in ds)and sum(spec_bytes(parse(v))for v in ds)<=4096,'bounded access bank with active proof');sole=body_capture(body);raw=encode(dict(version=VERSION,body=decode(sole.raw,LIMIT),body_sha=sole.sha256,source_cut=c,laws=ds));require(len(raw)<=BOUND and body._state()==st and cut(body)==c and all(not v['active'] or l.current()for v,l in zip(ds,laws,strict=True)),'actual source or independent guard changed during capture');return Capture(raw,digest(raw),st[0],False)

@dataclass(frozen=True,slots=True)
class Prepared:
    body:object
    source_cut:tuple
    descriptors:bytes
    _used:bool=False
    def admit(self,guards):
        require(not self._used and cut(self.body)==self.source_cut and self.body._state()[1]is not None,'current unconsumed source checkpoint');ds=decode(self.descriptors,EXTRA);require(type(guards)is tuple and len(guards)==len(ds),'explicit guard roster')
        root=View(self.body,mode=ds[0]['mode']);scopes={};out=[]
        for v,guard in zip(ds,guards,strict=True):
            spec=parse(v);s=v['scope'];view=root
            if s is not None:
                if s not in scopes:scopes[s]=ScopedAccess(root,s)
                view=scopes[s]
            if v['active']:
                require(stamp_wire(view.stamps[FEATURES.index(v['feature'])])==v['stamp'],'actual cold source feature proof mismatch')
                out.append(Law(view,v['feature'],spec,guard,v['serial']+1))
            else:out.append(DormantFeature(view,v['feature'],spec,encode(v)))
        require(cut(self.body)==self.source_cut and all(not v['active'] or l.current()for v,l in zip(ds,out,strict=True)),'actual source or independent guard changed during cold admission');object.__setattr__(self,'_used',True);return root,tuple(out)

def prepare(raw,*,expected_sha256):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted external checkpoint version pin');v=decode(raw,BOUND);keys(v,'version body body_sha source_cut laws');require(v['version']==VERSION and encode(v)==raw and type(v['laws'])is list and 1<=len(v['laws'])<=8,'exact canonical feature checkpoint');ds=v['laws'];ms=[parse(z)for z in ds];require(any(z['active']for z in ds)and len({z['mode']for z in ds})==1 and len({(z['scope'],z['feature'])for z in ds})==len(ds)and sum(map(spec_bytes,ms))<=4096,'bounded unique typed views')
    b=body_restore(encode(v['body']),expected_sha256=v['body_sha']);c=cut(b);require(encode(c)==encode(v['source_cut'])and b._state()[1]is not None,'actual source and current geometry cut');return Prepared(b,c,encode(ds))

def rebind_dormant(law,new,transition):
    require(type(law)is DormantFeature and law.retired is True and type(new)is type(law.view)and type(new)in(View,ScopedAccess)and new.body is law.view.body and new.mode==law.view.mode and getattr(new,'scope',None)==getattr(law.view,'scope',None)and new.current()and type(transition)is Transition and transition.current()and transition.prior_state_id==id(law.view.state)and transition.prior_journal_len==law.view.journal_len,'actual sequential retired descriptor source update');return DormantFeature(new,law.feature,law.spec,law.descriptor)

def admit_dormant(law,guard):
    require(type(law)is DormantFeature and law.retired is True and law.view.current(),'explicit current dormant descriptor');v=decode(law.descriptor,EXTRA);spec=parse(v);require(not v['active']and v['feature']==law.feature and spec==law.spec and v['mode']==base(law.view).mode and v['scope']==getattr(law.view,'scope',None),'exact dormant typed descriptor');now=stamp_wire(law.view.stamps[FEATURES.index(law.feature)]);require(all(now[k]==v['stamp'][k]for k in ('semantic','collision_sha','count')),'prior semantic source scope not restored: explicit new training required');return Law(law.view,law.feature,law.spec,guard,v['serial']+1)
