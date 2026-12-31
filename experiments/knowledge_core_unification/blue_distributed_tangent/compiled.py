"""Layout-only compiled distributed read: entire known path, no intermediate
semantic decode. A validated immutable M generation and factual lane are
required. Numeric predictions remain non-authoritative.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,encode,require
from ..hkb.joint import factual
from ..hkb.superposition import address
from .memory import TangentMemory,_layout,free
from .plan import PagePlan,_pin
from .walsh import GramPlan
from .trajectory import tangent_basis,components
from .coupled import CoupledProgram,_R

def _digest(metadata,data):
    return sha256(encode(metadata)+data).hexdigest()

@dataclass(frozen=True)
class PathPlan:
    theta:str
    path:tuple
    source_mask:int
    output_mask:int
    partial:bool
    map_bytes:bytes
    checksum:str
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)

    def metadata(self):
        return [self.theta,self.path,hex(self.source_mask),hex(self.output_mask),self.partial]
    def intact(self):
        return self._seal==self.checksum==_digest(self.metadata(),self.map_bytes)
    @classmethod
    def compile(cls,program,path,mask):
        require(type(program)is CoupledProgram and program.current() and program.content_current()
                and type(path)is tuple and 1<=len(path)<=4 and type(mask)is int
                and 0<mask<1<<64,"current program and source mask")
        source=[i for i in range(64) if mask>>i&1]
        r=np.zeros((128,2*len(source)))
        for j,i in enumerate(source):r[2*i:2*i+2,2*j:2*j+2]=np.eye(2)
        available=mask;partial=False;ops={o.name:o for o in program.operators}
        for name in path:
            op=ops.get(name);require(op is not None and op.qualified,"unqualified path")
            out=np.zeros_like(r);known=0
            for c in op.outputs:
                if not all(available>>t.source&1 for t in c.terms):continue
                for t in c.terms:out[2*c.target:2*c.target+2]+=t.weight*(_R[t.permutation]@r[2*t.source:2*t.source+2])
                known|=1<<c.target
            require(known!=0,"unsupported path")
            partial=partial or known!=sum(1<<c.target for c in op.outputs)
            r=out;available=known
        idx=[j for i in range(64) if available>>i&1 for j in (2*i,2*i+1)]
        payload=r[idx].astype("<f8").tobytes()
        p=cls(program.digest,path,mask,available,partial,payload,"")
        result=cls(program.digest,path,mask,available,partial,payload,_digest(p.metadata(),payload))
        object.__setattr__(result,"_seal",result.checksum)
        return result
    def nbytes(self):return len(encode(self.metadata()))+len(self.map_bytes)+len(self.checksum)

@dataclass(frozen=True)
class VerifiedPage:
    memory:str
    layout:str
    plan_checksum:str
    epoch:int
    _seal:tuple|None=field(default=None,init=False,repr=False,compare=False)

    @classmethod
    def certify(cls,memory,page,plan):
        require(type(memory)is TangentMemory and type(plan) in (PagePlan,GramPlan),"typed plan")
        status,fields=plan.recover(memory,page)
        require(status=="recovered" and fields is not None,"failed physical-page certificate")
        # No decoded fields are kept. Verification is derived from a checked
        # solve, not from externally asserted truth.
        result=cls(memory.generation,plan.pin,plan.checksum,memory.epoch)
        object.__setattr__(result,"_seal",(memory.generation,plan.pin,plan.checksum,memory.epoch))
        return result
    def matches(self,memory,page,plan):
        return (self._seal==(self.memory,self.layout,self.plan_checksum,self.epoch) and memory.current() and memory.content_current()
                and self.memory==memory.generation and self.epoch==memory.epoch
                and self.layout==plan.pin==_pin(memory,page)
                and self.plan_checksum==plan.checksum
                and any(p is page for p in memory.pages))

def read(memory,program,packet,pathplan,pageplan,certificate):
    """From actual page vector -> compiled dense signal. No intermediate field.
    Only pure addressed query; conditioning nonlinear likelihoods need the
    ordinary reference path. This is a research acceleration, not authority.
    """
    require(type(memory)is TangentMemory and type(program)is CoupledProgram
            and type(pathplan)is PathPlan and type(pageplan) in (PagePlan,GramPlan)
            and type(certificate)is VerifiedPage,"typed compiled read")
    q=Query.parse(packet)
    require(q.levels is not None and len(q.orientations)==1,"single v2 query")
    facts=factual(memory.owner,q)
    def finish(status,out=None):return status,facts,out
    if not memory.current() or not program.current() or not program.content_current():return finish("stale")
    if facts.evidence.status!="observed":return finish(facts.evidence.status)
    k=address(q)
    if k[:3]!=program.location:return finish("wrong_context")
    if set(facts.evidence.groups).intersection(program.groups):return finish("group_overlap")
    if facts.conflict_mask or facts.insufficient_mask:return finish("disputed_field")
    if facts.micro_mask!=facts.paired.mask or not facts.paired.rows:return finish("incomplete_field")
    if q.micro or q.levels:return finish("nonlinear_condition_unsupported")
    if pathplan.theta!=program.digest or not pathplan.intact():return finish("stale_path")
    for page in memory.pages:
        offset=0
        for slot in page.slots:
            n=3*slot.mask.bit_count()
            if slot.key!=k:offset+=n;continue
            if slot.mask!=facts.paired.mask or slot.mask!=pathplan.source_mask:return finish("stale_mask")
            if not certificate.matches(memory,page,pageplan):return finish("stale_certificate")
            # Validate the immutable plan bytes: accidental corruption guard,
            # same limitations as Wave14 digest, not a cryptographic signature.
            width=memory.width;total=sum(3*s.mask.bit_count() for s in page.slots)
            selected=[offset+j for j in range(n) if j%3!=2]
            if type(pageplan)is GramPlan:
                status,x=pageplan.solve(memory,page)
                if x is None:return finish(status)
                raw=x[offset:offset+n]
            else:
                from .plan import _digest as plan_digest
                if pageplan._seal!=pageplan.checksum or pageplan.checksum!=plan_digest(pageplan.pin,pageplan.forward,pageplan.dual):return finish("bad_plan")
                if len(pageplan.dual)!=total*width*8:return finish("bad_plan")
                dual=np.frombuffer(pageplan.dual,"<f8").reshape(total,width)
                raw=dual[offset:offset+n]@page.vector
            if not np.allclose(raw,free(facts.paired),rtol=0,atol=1e-8):return finish("interference")
            source=raw.reshape(-1,3)[:,:2].ravel()
            rows=2*pathplan.output_mask.bit_count()
            if len(pathplan.map_bytes)!=rows*len(selected)*8:return finish("bad_path")
            a=np.frombuffer(pathplan.map_bytes,"<f8").reshape(rows,len(selected))
            output=a@source
            idx=[j for i in range(64) if pathplan.output_mask>>i&1 for j in (2*i,2*i+1)]
            z=tangent_basis(width)[:,idx]@output
            if not np.isfinite(z).all():return finish("interference")
            try:result=components(z,pathplan.output_mask)
            except ValueError:return finish("interference")
            if not memory.current() or not program.current():return finish("stale")
            return finish("partial" if pathplan.partial else "inferred",result)
    return finish("missing")
