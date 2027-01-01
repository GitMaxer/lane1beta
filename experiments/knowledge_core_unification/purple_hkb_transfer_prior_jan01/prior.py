"""Source-qualified structural proposal, not a source fact or target law."""
from dataclasses import dataclass,replace
from hashlib import sha256
from struct import pack,unpack_from
from time import perf_counter
import numpy as np
from ..hkb.contract import require,encode
from ..purple_hkb_deep_law_jan01.models import SHAPE,select,errors,WORK_CAP,BYTE_CAP
from ..purple_hkb_patch_bank_jan01.bank import fit_edit,heap
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_fast_tape_jan01.law import TapeLaw,admit
PIN=104 # semantic+provenance+version+source law digest
SOURCE_EPS=1e-6

def source_data(tape):
    d,g=tape.arrays(8);return (*d["fit"],*d["validate"],g)
def pin_bytes(l):
    return l.semantic+l.provenance+pack("<Q",l.version)+bytes.fromhex(l.digest)
@dataclass(frozen=True,slots=True)
class PriorAdmission:
    base:object
    axis:int
    tapes:tuple
    pins:bytes
    digest:bytes
@dataclass(frozen=True,slots=True)
class Prior:
    base:object
    axis:int
    tapes:tuple
    pins:bytes
    digest:bytes
    admission:object=None
    def packed(self):return encode(["shared-structured-prior.v1",self.axis,[t.owner._owner.namespace for t in self.tapes]])+self.pins+self.base.packed()
    def current(self):
        try:
            a=self.admission
            if type(a)is not PriorAdmission or a.base is not self.base or a.axis!=self.axis or a.tapes is not self.tapes or a.pins is not self.pins or a.digest is not self.digest:return False
            if len(self.pins)!=PIN*len(self.tapes)or sha256(self.packed()).digest()!=self.digest:return False
            for i,t in enumerate(self.tapes):
                p=self.pins[PIN*i:PIN*(i+1)]
                if not t.current()or t.roots_for(8)!=(p[:32],p[32:64],unpack_from("<Q",p,64)[0]):return False
            return True
        except (ValueError,TypeError,AttributeError):return False
@dataclass(frozen=True,slots=True)
class Operator:
    prior:Prior
    blob:bytes
    @property
    def family(self):return "transfer-core"
    @property
    def rank(self):return self.prior.base.rank
    def spec(self):
        b=list(self.prior.base.blobs);b[self.prior.axis]=self.blob;return replace(self.prior.base,blobs=tuple(b))
    def predict(self,x):return self.spec().predict(x)
    def packed(self):return encode(["transfer-operator.v1",self.prior.digest.hex(),len(self.blob)])+self.blob
@dataclass(frozen=True,slots=True)
class WarmFull:
    prior:Prior
    spec:object
    @property
    def family(self):return "warm-full-tt"
    @property
    def rank(self):return self.spec.rank
    def predict(self,x):return self.spec.predict(x)
    def packed(self):return encode(["warm-full-prior.v1",self.prior.digest.hex()])+self.spec.packed()
def local_spec(base,axis,x,y):
    # All levels in exactly one source-selected core are fitted; no
    # generator matrix or target held labels. Reuses all other blob bytes.
    e,work=fit_edit(base,Block(()),x,y,axis);c=base.arrays()[axis].copy()
    vals=np.frombuffer(e.core,dtype="<f8").reshape(c.shape[1],c.shape[0],c.shape[2])
    for j,v in enumerate(vals):c[:,j,:]=v
    b=list(base.blobs);b[axis]=c.astype("<f8").tobytes()
    return replace(base,blobs=tuple(b)),work
def admit_source(tape,spec,m,worst):
    fx,fy,cx,cy,groups=source_data(tape)
    support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
    return admit(tape,8,spec,m,worst,len(fx),len(cx),groups,support)
def issue(base,axis,laws):
    require(len(laws)>=3 and all(type(l)is TapeLaw and l.current()and l.feature==8 for l in laws),"source-qualified prior anchors")
    require(len({id(l.tape.owner)for l in laws})==len(laws),"independent source owners")
    require(laws[0].spec is base and all(l.cal_max<=SOURCE_EPS for l in laws),"source structural high-precision qualification")
    require(all(all(a is b for i,(a,b)in enumerate(zip(base.blobs,l.spec.blobs,strict=True))if i!=axis)for l in laws[1:]),"source shared-core identity")
    # Source entity/group independence. Actual owners are not copied.
    group=set();entities=set()
    for l in laws:
        e=set(l.tape._entities);g=set(l.groups)
        require(not entities&e and not group&g,"source group/entity overlap")
        entities|=e;group|=g
    p=Prior(base,axis,tuple(l.tape for l in laws),b"".join(pin_bytes(l)for l in laws),b"")
    d=sha256(p.packed()).digest();return replace(p,digest=d,admission=PriorAdmission(p.base,p.axis,p.tapes,p.pins,d))
def learn(bundles,seed):
    anchor=bundles[0].gate.tape;fx,fy,cx,cy,_=source_data(anchor)
    base,m=select("tt",fx,fy,cx,cy,seed)
    require(base is not None and m["admitted"]and base.rank==2 and m["cal_max"]<=SOURCE_EPS,"anchor TT unqualified")
    anchorlaw=admit_source(anchor,base,m["cal_mae"],m["cal_max"])
    report={"anchor":m,"validation":[]};choices={i:[]for i in range(len(SHAPE))};cost=0
    cold_laws=[anchorlaw]
    for b in bundles[1:]:
        tape=b.gate.tape;fx,fy,cx,cy,_=source_data(tape);axes={}
        for i in choices:
            try:s,w=local_spec(base,i,fx,fy)
            except ValueError:continue
            cost+=w;a,mx=errors(s,cx,cy);axes[str(i)]=dict(mae=a if np.isfinite(a)else None,max=mx if np.isfinite(mx)else None,work=w,admitted=a<=SOURCE_EPS and mx<=SOURCE_EPS)
            choices[i].append((s,w,a,mx))
        cold,cm=select("tt",fx,fy,cx,cy,seed+len(report["validation"])+17)
        if cold is not None and cm["admitted"]and cm["cal_max"]<=SOURCE_EPS:
            try:cold_laws.append(admit_source(tape,cold,cm["cal_mae"],cm["cal_max"]))
            except ValueError:pass
        report["validation"].append(dict(axes=axes,cold=cm))
    valid=[i for i,v in choices.items()if len(v)==len(bundles)-1 and all(a<=SOURCE_EPS and m<=SOURCE_EPS for _,_,a,m in v)]
    require(valid,"no reusable source core")
    axis=min(valid,key=lambda i:(sum(w for _,w,_,_ in choices[i]),sum(m for _,_,_,m in choices[i]),i))
    laws=[anchorlaw]
    for b,(s,w,a,mx)in zip(bundles[1:],choices[axis],strict=True):laws.append(admit_source(b.gate.tape,s,a,mx))
    prior=issue(base,axis,laws);seen={id(l.tape)for l in laws}
    duplicates=[]
    for l in laws:
        clone=replace(l.spec,blobs=tuple(bytes(bytearray(v))for v in l.spec.blobs))
        duplicates.append(admit_source(l.tape,clone,l.cal_mae,l.cal_max))
    report.update(axis=axis,source_axis_search_work=cost,shared_laws_heap=heap(tuple(laws),seen.copy()),
                  duplicated_same_function_laws_heap=heap(tuple(duplicates),seen.copy()),cold_qualified=len(cold_laws),
                  cold_laws_heap=heap(tuple(cold_laws),seen.copy()),prior_heap=heap(prior,seen.copy()),shared_laws_plus_prior_heap=heap((tuple(laws),prior),seen.copy()),
                  all_shared_blob_identity=True,source_laws=[dict(digest=l.digest,cal_mae=l.cal_mae,cal_max=l.cal_max)for l in laws])
    return prior,laws,report
