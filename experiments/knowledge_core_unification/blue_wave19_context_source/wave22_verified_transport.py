"""Opt-in immutable canonical source transport; experimental shams stay separate.
No externally supplied carrier table can be admitted to the production-shaped
candidate. Bind exact current source/lease/lexical compiler and mode. No W write.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from .authority import issue,issued,current
from .context_reference_lease import ReferenceLease,encode,ALL
from .reference_lens import project
from .learned_lexicon import Lexicon,resolve
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class CarrierBank:
    source_pin:str
    owner_pin:str
    lease_pin:str
    lexical_pin:str
    beta:float|None
    rows:tuple
    def digest(self):
        return sha256(json.dumps(vars(self),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate(source,lease,compiler):
    require(type(lease)is ReferenceLease and current(lease,source,lease.source_pin),'current reference authority')
    require(lease.owner_digest==source.owner.digest() and lease.axes==source.axes and lease.locations==source.locations and lease.theta==source.model.topology,'source/lease canonical identity')
    require(type(compiler)is Lexicon and issued(compiler)and compiler.source_pin==lease.source_pin,'current exact lexical authority')

def compile_bank(source,lease,compiler,*,beta=None):
    validate(source,lease,compiler);require(beta is None or type(beta)is float and 0<beta<=1,'declared fixed lens')
    rows=[]
    for k in ALL:
        status,z=encode(source,lease,k);require(status=='encoded','exact source carrier')
        if beta is not None:z=project(source,lease,z,beta=beta)
        require(z.shape==(64,)and np.isfinite(z).all()and abs(np.linalg.norm(z)-1)<1e-8,'unit carrier')
        rows.append((k,tuple(map(float,z))))
    validate(source,lease,compiler)
    return issue(CarrierBank(lease.source_pin,lease.owner_digest,lease.digest(),compiler.digest(),beta,tuple(rows)))

class VerifiedTransport:
    def __init__(self,source,lease,compiler,enc,dec,bank):
        self.source=source;self.lease=lease;self.compiler=compiler;self.enc=enc;self.dec=dec;self.bank=bank;self.receipts=[]
        require(self.current(),'current compiled carrier bank')
    def current(self):
        b=self.bank
        if type(b)is not CarrierBank or not issued(b):return False
        try:validate(self.source,self.lease,self.compiler)
        except (ValueError,TypeError,AttributeError):return False
        return (b.source_pin,b.owner_pin,b.lease_pin,b.lexical_pin)==(self.lease.source_pin,self.lease.owner_digest,self.lease.digest(),self.compiler.digest())
    def visible(self,p):
        if not self.current():return None
        status,key,spans=resolve(self.compiler,p,self.enc,self.dec,self.bank.source_pin)
        if status!='observed_source_cue' or key not in ALL:return None
        return key,spans
    def __contains__(self,p):return type(p)is str and self.visible(p)is not None
    def __getitem__(self,p):
        v=self.visible(p);require(v is not None,'stale or unobserved exact carrier')
        key,spans=v;z=np.asarray(dict(self.bank.rows)[key],float)
        self.receipts.append(dict(visible=key,spans=spans,source_pin=self.bank.source_pin,bank_pin=self.bank.digest(),mode='canonical_verified'))
        return z,z
