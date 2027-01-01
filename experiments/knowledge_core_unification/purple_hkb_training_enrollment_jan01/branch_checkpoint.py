"""Cold branch checkpoints: one authoritative M, no restored authority by fiat.
A trusted version pin authenticates the checkpoint, not current-world freshness.
Active access receives fresh actual source/calibration and independent guard
proof. Dormant access cannot issue hypotheses until separate explicit proof.
"""
from dataclasses import dataclass
from hashlib import sha256
import math,numpy as np
from ..hkb.contract import encode,decode,keys,require
from ..purple_hkb_checkpoint_jan01.checkpoint import digest,hexsha,Capture,LIMIT
from ..purple_hkb_persistent_sole_jan01.checkpoint import capture as body_capture,restore as body_restore
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_deep_law_jan01.models import Spec,SHAPE,BYTE_CAP,spec_bytes,tt_shapes,matrix_sizes,design
from ..purple_hkb_deep_law_jan01.histories import FEATURES
from .wire_projection import WireOperator,scope_grid
from .projected_law import ProjectedLaw
from .packed import PackedLaw,HexSet
from .enrollment import selected,PACK_BUILD_WORKSPACE
from .consolidation import Guard,evaluate
from .branch_bank import Bank
from .dormant import Dormant

VERSION='purple.hkb-branch-checkpoint.v1';EXTRA=512*1024;BOUND=LIMIT+EXTRA

def cut(b):
    return (b.owner._atlas._state.seal.hex(),len(b.owner._journal),b._state()[0],digest(b.owner.dumps()))

def model_wire(spec):
    if type(spec)is WireOperator:return dict(kind='scope',raw=spec.raw.hex())
    require(type(spec)is Spec and spec.shape==SHAPE and spec.family in ('tt','cp','matrix','rule','memo'),'exact bounded law family')
    return dict(kind='full',family=spec.family,rank=spec.rank,blobs=[b.hex()for b in spec.blobs])

def model_load(v):
    require(type(v)is dict and v.get('kind')in ('scope','full'),'typed model descriptor')
    if v['kind']=='scope':
        keys(v,'kind raw');x=v['raw'];require(type(x)is str and 0<len(x)<=2*BYTE_CAP,'bounded scope bytes');obj=WireOperator(bytes.fromhex(x));obj.audit()
    else:
        keys(v,'kind family rank blobs');f,r=v['family'],v['rank'];ranks={'tt':range(1,9),'cp':range(1,17),'matrix':range(1,13),'rule':(1,2),'memo':(0,)};require(type(f)is str and f in ranks and type(r)is int and r in ranks[f]and type(v['blobs'])is list,'bounded model family/rank')
        xs=v['blobs'];require(all(type(x)is str and len(x)<=2*BYTE_CAP for x in xs) and sum(map(len,xs))<=2*BYTE_CAP,'bounded model bytes')
        bs=tuple(bytes.fromhex(x)for x in xs)
        if f=='tt':shapes=tt_shapes(SHAPE,r)
        elif f=='cp':shapes=[(n,r)for n in SHAPE]
        elif f=='matrix':shapes=[(n,r)for n in matrix_sizes(SHAPE)]
        elif f=='rule':
            require(r<=2,'typed rule degree');shapes=[(design(np.zeros((1,len(SHAPE)),dtype=int),SHAPE,r).shape[1],)]
        else:
            require(len(bs)==2 and len(bs[0])%len(SHAPE)==0 and len(bs[1])//8==len(bs[0])//len(SHAPE) and len(bs[1])%8==0 and 0<len(bs[1]),'exact bounded memo layout')
            a=np.frombuffer(bs[0],dtype='<u1').reshape(-1,len(SHAPE));require(np.all(a<SHAPE) and np.isfinite(np.frombuffer(bs[1],dtype='<f8')).all(),'finite bounded memo data');shapes=None
        if shapes is not None:require(len(bs)==len(shapes) and all(len(b)==8*math.prod(s)and np.isfinite(np.frombuffer(b,dtype='<f8')).all()for b,s in zip(bs,shapes,strict=True)),'canonical finite model sizes')
        obj=Spec(f,SHAPE,r,bs)
    require(model_wire(obj)==v and spec_bytes(obj)<=BYTE_CAP,'canonical bounded model bytes');return obj

def descriptor(law):
    if type(law)is Dormant:return decode(law.descriptor,EXTRA)
    require(type(law)in(PackedLaw,ProjectedLaw) and law.intact(),'genuine previously issued operator')
    if law.current():law.audit()
    else:require(law.retired,'missed transition is not a checkpoint candidate')
    q=law.selection
    return dict(active=law.current(),feature=law.feature,members=q.member_ids.raw.hex(),semantic=q.semantic,provenance=q.provenance,serial=law.serial,
                support=q.support,fit=q.fit_count,cal=q.cal_count,projection_origin=law.original_access_digest if type(law)is ProjectedLaw else None,model=model_wire(law.spec))

def parse(v):
    keys(v,'active feature members semantic provenance serial support fit cal projection_origin model')
    require(type(v['active'])is bool and type(v['feature'])is int and v['feature']in FEATURES and type(v['serial'])is int and 0<=v['serial']<2**32-1,'typed law metadata')
    x=v['members'];require(type(x)is str and 0<len(x)<=64*4096 and len(x)%64==0,'bounded exact source IDs')
    mem=HexSet(bytes.fromhex(x));members=mem.tuple();require(HexSet.make(members).raw.hex()==x,'canonical ordered source roster')
    require(hexsha(v['semantic'])and hexsha(v['provenance'])and all(type(v[k])is int and 0<v[k]<=len(members)for k in ('fit','cal')),'typed source proof')
    support=tuple(tuple(a)for a in v['support']);require(len(support)==len(SHAPE)and all(a and tuple(sorted(set(a)))==a and all(type(i)is int and 0<=i<n for i in a)for a,n in zip(support,SHAPE,strict=True)),'canonical support')
    spec=model_load(v['model']);p=v['projection_origin'];require((type(spec)is WireOperator and hexsha(p)and all(set(a)<=set(b)for a,b in zip(spec.support,support,strict=True)))or(type(spec)is Spec and p is None),'projection provenance and scope')
    return members,support,spec

def qualify(observer,v,guard,*,axis,categories,is_new,strict_provenance):
    mem,sup,spec=parse(v);f=v['feature'];q,data=selected(observer,f,mem,independent=True,metadata_cap=PACK_BUILD_WORKSPACE)
    require(q.semantic==v['semantic'] and q.support==sup and (q.fit_count,q.cal_count)==(v['fit'],v['cal']) and (not strict_provenance or q.provenance==v['provenance']),'actual current selected source proof differs')
    require(type(guard)is Guard and guard.feature==f,'explicit independent current guard');x,y,*_=guard.panel(observer,q)
    require(all((int(row[axis])in categories)==is_new for row in x),'independent guard context mismatch')
    support=spec.support if type(spec)is WireOperator else sup
    require(evaluate(spec,support,x,y)['qualified'],'independent current guard refused')
    if type(spec)is WireOperator:return ProjectedLaw._qualify(observer,f,mem,spec,v['serial']+1,q.semantic,v['projection_origin'])
    return PackedLaw._build(observer,f,mem,spec,v['serial']+1,q.semantic)

def capture(bank,*,pending_operations=()):
    require(type(bank)is Bank,'actual one-owner branch bank');st=bank.current_source();prior=cut(bank.observer.body)
    require(bank.old.current(),'old admitted context required');o=descriptor(bank.old);n=descriptor(bank.new)
    require(o['active']and (n['active']or bank.new.retired),'explicit active/dormant branch state')
    raw=body_capture(bank.observer.body,pending_operations=pending_operations)
    v=dict(version=VERSION,body=decode(raw.raw,LIMIT),body_sha=raw.sha256,source_cut=prior,axis=bank.axis,categories=bank.categories,old=o,new=n)
    wire=encode(v);require(len(wire)<=BOUND and bank.current_source()==st and cut(bank.observer.body)==prior,'changed checkpoint source cut')
    return Capture(wire,digest(wire),st[0],st[1]is None)

@dataclass(frozen=True,slots=True)
class Prepared:
    body:object
    source_cut:tuple
    old:bytes
    new:bytes
    axis:int
    categories:tuple
    _used:bool=False
    def _current(self):require(not self._used and cut(self.body)==self.source_cut,'changed or consumed checkpoint')
    def resume(self,*,budget):
        self._current();n=len(self.body.owner._journal);z=self.body.resume(budget=budget);require(len(self.body.owner._journal)==n and cut(self.body)==self.source_cut,'resume mutated source');return z
    def admit(self,old_guard,*,new_guard=None):
        self._current();require(self.body._state()[1]is not None,'pending geometry cannot issue access');obs=Observer(self.body);require(obs.status().law_ready,'actual current selected tape')
        o=decode(self.old,EXTRA);n=decode(self.new,EXTRA)
        old=qualify(obs,o,old_guard,axis=self.axis,categories=self.categories,is_new=False,strict_provenance=True)
        if n['active']:
            new=qualify(obs,n,new_guard,axis=self.axis,categories=self.categories,is_new=True,strict_provenance=True)
        else:
            _,_,spec=parse(n);new=Dormant(obs,n['feature'],spec,self.new)
        self._current();b=Bank(old,new,self.axis,self.categories);object.__setattr__(self,'_used',True);return b

def prepare(raw,*,expected_sha256):
    require(type(raw)is bytes and 0<len(raw)<=BOUND and hexsha(expected_sha256)and digest(raw)==expected_sha256,'trusted external checkpoint version pin')
    v=decode(raw,BOUND);keys(v,'version body body_sha source_cut axis categories old new');require(v['version']==VERSION and encode(v)==raw,'canonical branch checkpoint')
    a=v['axis'];cat=tuple(v['categories']);require(type(a)is int and 0<=a<len(SHAPE)and cat and tuple(sorted(set(cat)))==cat and all(type(i)is int and 0<=i<SHAPE[a]for i in cat),'explicit context selector')
    o,n=v['old'],v['new'];_,os,om=parse(o);_,ns,nm=parse(n);require(o['active'] and type(om)is Spec and o['feature']==n['feature'] and not(set(os[a])&set(cat)) and set(cat)<=set(ns[a])and spec_bytes(om)+spec_bytes(nm)<=BYTE_CAP,'bounded disjoint context proof')
    if type(nm)is WireOperator:require(nm.support[a]==cat,'exact projected context')
    b=body_restore(encode(v['body']),expected_sha256=v['body_sha']);c=cut(b);require(encode(c)==encode(v['source_cut']),'actual authoritative source cut mismatch')
    return Prepared(b,c,encode(o),encode(n),a,cat)

def admit_dormant(bank,guard):
    require(type(bank)is Bank and type(bank.new)is Dormant and bank.old.current(),'explicit dormant requalification only');bank.current_source();st=cut(bank.observer.body)
    v=decode(bank.new.descriptor,EXTRA);require(not v['active'],'inactive checkpoint descriptor')
    obj=qualify(bank.observer,v,guard,axis=bank.axis,categories=bank.categories,is_new=True,strict_provenance=False)
    require(cut(bank.observer.body)==st and bank.old.current(),'source changed during requalification');bank.new=obj;bank._seal();return obj.digest
