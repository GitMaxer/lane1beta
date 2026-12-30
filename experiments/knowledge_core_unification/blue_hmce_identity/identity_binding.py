"""Experimental explicit source identity witness adapter for HMCE×UKC.

Opaque tags are observed source claims. Literal-only matches are candidates,
never authority; no source_id is used as an identity feature. This wraps the
exact HMCE witness ledger rather than replacing it.
"""
import re,hashlib,dataclasses
import numpy as np
from vendor_hmce_typed_atlas import Owner,Atlas,Source,IdentityWitness,Span as DonorSpan,Limits
from typed_geometry import Observation, Layout, code, require, vector_sha
PATTERN=re.compile(rb'(?<![A-Za-z0-9_-])entity\[([A-Za-z0-9_-]{1,48})\]\s+name\[([^\[\]\r\n]{1,128})\]')
@dataclasses.dataclass(frozen=True)
class Claim:
    tag:str
    literal:str
    span:tuple[int,int]
@dataclasses.dataclass(frozen=True)
class Resolution:
    status:str
    literal:str
    candidates:tuple[str,...]
    independent_groups:tuple[str,...]
    authorized_digest:str|None=None
    pin_sha:str|None=None
def parse(raw):
    require(type(raw)is bytes and 0<len(raw)<=8192,'bounded source bytes')
    raw.decode('utf-8','strict')
    out=tuple(Claim(m.group(1).decode('ascii'),m.group(2).decode('utf-8','strict'),(m.start(2),m.end(2)))for m in PATTERN.finditer(raw))
    require(len(out)<=32,'source claim cap')
    return out
class IdentityBinding:
    def __init__(self,namespace='HMCE-UKC',min_groups=2):
        require(type(min_groups)is int and min_groups>=2,'independent witness floor')
        self.owner=Owner(namespace);self.atlas=Atlas(self.owner);self.min_groups=min_groups
        self._tags={};self._active={};self._heads={}
    def register(self,source_id,revision,group,raw,expected_prior=None):
        require(type(source_id)is str and 0<len(source_id)<=256 and type(group)is str and 0<len(group)<=256 and type(revision)is int and revision>=0,'bounded source header')
        current=self._heads.get(source_id)
        if current:
            oldpin,oldraw,oldgroup=current
            if source_id in self._active and revision==oldpin.revision and expected_prior==oldpin.revision and group==oldgroup and raw==oldraw:return oldpin
            require(expected_prior==oldpin.revision and revision==oldpin.revision+1 and group==oldgroup,'stale source revision')
        else:require(expected_prior is None and revision==0,'new source begins revision zero')
        claims=parse(raw);require(claims,'explicit identity observation required')
        tags={z.tag for z in claims};require(len(tags|set(self._tags))<=4096,'bounded stable anchor capacity')
        for tag in sorted(tags):
            if tag not in self._tags:self._tags[tag]=self.atlas.mint(self.owner,tag)
        refs=tuple(IdentityWitness(self._tags[c.tag],DonorSpan(*c.span,raw[c.span[0]:c.span[1]]))for c in claims)
        pin=self.atlas.register(self.owner,Source(source_id,revision,group,raw,refs,()),expected_prior=expected_prior)
        self._active[source_id]=(pin,raw,claims);self._heads[source_id]=(pin,raw,group);return pin
    def revoke(self,source_id,pin):
        require(source_id in self._active and self._active[source_id][0]is pin,'exact current source pin')
        self.atlas.revoke(self.owner,pin);del self._active[source_id]
    def candidates(self,literal):
        require(type(literal)is str and bool(literal),'literal')
        matching={}
        for pin,_,cs in self._active.values():
            require(self.atlas.current(self.owner,pin),'stale internal source')
            for c in cs:
                if c.literal==literal:matching.setdefault(c.tag,set()).add(pin.group)
        if not matching:return Resolution('unknown',literal,(),())
        tags=tuple(sorted(matching));groups=tuple(sorted(set.union(*matching.values())))
        if len(tags)>1:return Resolution('ambiguous',literal,tags,groups)
        status='unique_candidate' if len(groups)>=self.min_groups else 'single_group_candidate'
        # Crucial: unique prior literal match is not source authority.
        return Resolution(status,literal,tags,groups)
    def explicit(self,obs,pin):
        require(type(obs)is Observation,'exact typed source observation')
        literal=obs.validate();item=self._active.get(obs.source_id)
        require(item is not None and item[0]is pin and self.atlas.current(self.owner,pin) and pin.revision==obs.revision and item[1]==obs.raw,'current bound raw source/pin')
        matches=[c for c in item[2]if c.span==(obs.identity.start,obs.identity.end)and c.literal==literal]
        require(len(matches)==1,'occurrence must have exactly one explicit identity claim')
        tag=matches[0].tag;a=self._tags[tag]
        groups=tuple(sorted({e.pin.group for e in self.atlas.identity_evidence(self.owner,a)}))
        return Resolution('source_claim',literal,(tag,),groups,a.digest,pin.claim_sha)
    def detached_anchor(self,atlas,obs,pin,variant='fixed'):
        r=self.explicit(obs,pin);rec=atlas.encode(obs,variant=variant);v=rec.typed.copy()
        n=atlas.layout.identity;v[:n]=code(atlas.seed,'hmce-opaque-anchor',[r.authorized_digest],n)
        require(np.array_equal(v[n:],rec.typed[n:]),'no role or attribute rewrite')
        # Separate own receipt; does not mislabel as native delivery.
        return dict(resolution=dataclasses.asdict(r),typed=v,typed_sha=vector_sha(v),literal_geometry_sha=vector_sha(rec.typed),residual_equal=True)
