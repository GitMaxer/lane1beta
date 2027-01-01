"""Opt-in role transaction component. Native tensor ops, no runtime hooks/owner writes."""
from dataclasses import dataclass
import hashlib,json
import torch

ROLES=('AGENT','ACTION','RECIPIENT','OBJECT')
def req(ok,problem):
    if not ok: raise ValueError(problem)

def sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def source_sha(ids):
    return hashlib.sha256(json.dumps(tuple(ids),separators=(',',':')).encode()).hexdigest()

def validate_frame(frame):
    req(set(frame)==set(ROLES),'frame roles')
    return {r:tuple(frame[r]) for r in ROLES}

def encode(enc,spans):
    # Same union as training/readout/train_knowledge_pack._role_trace_for.
    req(len(spans)>0 and all(type(i) is int and 0<=i<enc.vocab_size for i in spans),'valid source IDs')
    code=torch.stack([enc.encode_token_id(i).detach().float() for i in spans]).amax(dim=0)
    req(code.shape==(2048,) and bool(((code==0)|(code==1)).all()),'binary source code')
    return code

@dataclass(frozen=True)
class EditAuthorization:
    owner:str
    epoch:int
    role:str
    old_source:str
    new_source:str
    old_bundle:str
    new_frame_sha:str

def frame_sha(frame):
    return hashlib.sha256(json.dumps(validate_frame(frame),sort_keys=True,separators=(',',':')).encode()).hexdigest()

class Record:
    """Trusted authority object must be supplied by an outside authenticated source gate."""
    def __init__(self,native,encoder,owner,source_ids,frame):
        req(type(owner) is str and owner,'owner')
        self.native=native;self.encoder=encoder;self.owner=owner;self.epoch=0
        self.source=source_sha(source_ids);self._spans=validate_frame(frame)
        self._codes={r:encode(encoder,self._spans[r]) for r in ROLES}
        self._bundle=native.bundle_roles(self._codes)
    def bundle(self):return self._bundle.clone()
    def codes(self):return {r:v.clone() for r,v in self._codes.items()}
    def snapshot(self):
        return (self.owner,self.epoch,self.source,frame_sha(self._spans),sha(self._bundle),tuple(sha(self._codes[r]) for r in ROLES))
    def authorize_fixture(self,role,new_ids,new_frame):
        # Testing oracle, emphatically not an authority system; parent must qualify native source.
        return EditAuthorization(self.owner,self.epoch,role,self.source,source_sha(new_ids),sha(self._bundle),frame_sha(new_frame))
    def edit(self,auth,new_ids,new_frame):
        new=validate_frame(new_frame)
        req(type(auth) is EditAuthorization and auth.owner==self.owner and auth.epoch==self.epoch,'current owner epoch')
        req(auth.old_source==self.source and auth.new_source==source_sha(new_ids) and auth.old_bundle==sha(self._bundle) and auth.new_frame_sha==frame_sha(new),'source/aggregate receipt mismatch')
        req([r for r in ROLES if new[r]!=self._spans[r]]==[auth.role],'single authorized facet')
        r=auth.role;code=encode(self.encoder,new[r])
        req(not torch.equal(code,self._codes[r]),'different spans alias same role vector')
        # Other role source identities can legitimately be the same span. Different source
        # spans mapping to the same code are not differentiable by this source-only read.
        for k in ROLES:
            if k!=r and new[k]!=new[r]:
                req(not torch.equal(self._codes[k],code),'cross-slot source collision')
        n=self.native
        proposed=self._bundle+n.bind_role(2*(code-self._codes[r]),r).reshape_as(self._bundle)
        req(bool(torch.isfinite(proposed).all()) and float(proposed.abs().max())<=4,'aggregate bounds')
        self._codes={**self._codes,r:code}; self._spans=new;self._bundle=proposed
        self.source=source_sha(new_ids);self.epoch+=1
    def read(self,owner,epoch,role):
        req(owner==self.owner and epoch==self.epoch and role in ROLES,'read current source owner/epoch/role')
        n=self.native
        # Execute exact downstream native cleanup primitives with native role order.
        raw=n.unbind_role(self._bundle,role)
        chosen=n._project_to_sparse_basis(raw,tuple(self._codes[r] for r in ROLES))
        trace=n.k_wta_by_block(chosen)
        # Native role_trace is not exposed as an aggregate-fed public API; this
        # invokes its actual operations. The 516 column is a detached initializer,
        # not actual SLL feature or learned score.
        return raw,trace,n.token_code_to_projector_column(trace,516)
