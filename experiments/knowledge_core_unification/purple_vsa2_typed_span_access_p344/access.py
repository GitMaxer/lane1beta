"""Role-local source geometry, independently observed span/alias M, immutable operator.
This composes P266/P303/P304; it is not an autonomous parser or fact authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..purple_vsa2_source_span_plan_p266.plan import SourcePlan,verify
from ..purple_vsa2_provenanced_receiver_p303.plan import Evidence,STATES,pin,digest,matrix_bytes
from ..purple_vsa2_scoped_source_alias_p304.alias import Memory

@dataclass(frozen=True,slots=True)
class SpanAccess:
    owner_sha:str
    vector_space_sha:str
    tokenizer_pin:str
    roles:tuple[str,str]
    theta:bytes
    mean:bytes
    min_abs:float
    @property
    def sha(self):return digest([self.owner_sha,self.vector_space_sha,self.tokenizer_pin,self.roles,self.theta.hex(),self.mean.hex(),self.min_abs])

def compile_access(owner,space,tokenizer_pin,roles,theta,mean,min_abs=.1):
    for x in (owner,space,tokenizer_pin):pin(x)
    if type(roles)is not tuple or len(roles)!=2 or len(set(roles))!=2 or not all(type(r)is str and r and r==r.strip().casefold() for r in roles):raise ValueError("invalid roles")
    if type(min_abs)not in (int,float) or not np.isfinite(min_abs) or not 0<min_abs<1:raise ValueError("invalid margin")
    return SpanAccess(owner,space,tokenizer_pin,roles,matrix_bytes(theta,(2,64)),matrix_bytes(mean,(2,64)),float(min_abs))

def project(access,source,evidence,memory,project_token,encode,split,*,text,ids,expected_access,expected_source,expected_evidence,expected_evidence_owner,expected_receiver_owner,expected_space,expected_memory,expected_scope,stop=()):
    if type(access)is not SpanAccess or type(source)is not SourcePlan or type(evidence)is not Evidence or type(memory)is not Memory:raise ValueError("untyped request")
    if access.sha!=pin(expected_access) or access.owner_sha!=pin(expected_receiver_owner) or access.vector_space_sha!=pin(expected_space) or memory.sha!=pin(expected_memory):raise ValueError("stale operator/owner/space/M")
    if evidence.sha!=pin(expected_evidence) or evidence.owner_sha!=pin(expected_evidence_owner) or source.input_digest!=pin(expected_source) or evidence.source_sha!=expected_source or evidence.span_plan_sha!=source.digest or evidence.scope!=expected_scope:raise ValueError("foreign source/evidence")
    ids=tuple(ids)
    if any(type(i)is not int or not 0<=i<50257 for i in ids) or not verify(source,text,access.tokenizer_pin,split,encode,ids,stop):raise ValueError("source BPE mismatch")
    if type(evidence.statuses)is not tuple or len(evidence.statuses)!=2 or type(evidence.spans)is not tuple or len(evidence.spans)!=2:raise ValueError("invalid roles")
    occupied=[]
    for status,occ in zip(evidence.statuses,evidence.spans):
        if status not in STATES or type(occ)is not tuple or len(set(occ))!=len(occ) or any(type(j)is not int or not 0<=j<len(source.spans) or not source.spans[j].lexical for j in occ):raise ValueError("bad occurrence")
        if status=="observed_in_scope" and not occ:raise ValueError("missing observed span")
        occupied.extend(occ)
    if len(occupied)!=len(set(occupied)):raise ValueError("overlapping role evidence")
    theta=np.frombuffer(access.theta,dtype='<f8').reshape(2,64);mean=np.frombuffer(access.mean,dtype='<f8').reshape(2,64);rows=[]
    for j,(status,occ) in enumerate(zip(evidence.statuses,evidence.spans)):
        row=dict(role=access.roles[j],status=status,qualified=False,coordinate=None,occurrences=occ,canonical=None,token_ids=(),vector_sha=None)
        if status!="observed_in_scope":rows.append(row);continue
        vals=[];unknown=False;conflict=False
        for i in occ:
            raw=source.spans[i].raw.decode('utf8');alias=raw.strip().casefold()
            if memory.ambiguous(expected_scope,access.roles[j],alias):conflict=True;continue
            val=memory.resolve(expected_scope,access.roles[j],alias)
            if val is None:unknown=True;continue
            vals.append((val,raw))
        if conflict or len({v for v,_ in vals})>1:row['status']="conflict";rows.append(row);continue
        if unknown or not vals:row['status']="unknown_alias";rows.append(row);continue
        # Identical role meaning is not amplified by repeated evidence; choose
        # a deterministic first actual occurrence and preserve token boundary.
        canonical,raw=vals[0];left=raw[:len(raw)-len(raw.lstrip())];right=raw[len(raw.rstrip()):]
        tok=tuple(encode(left+canonical+right))
        if not tok or any(type(i)is not int or not 0<=i<50257 for i in tok):raise ValueError("invalid canonical span tokens")
        v=np.stack([np.asarray(project_token(i),dtype='<f8')for i in tok])
        if v.shape!=(len(tok),64) or not np.isfinite(v).all():raise ValueError("invalid role projection")
        with np.errstate(over="ignore",invalid="ignore"):
            vector=v.mean(0);raw_score=(vector-mean[j])@theta[j]
        if not np.isfinite(vector).all() or not np.isfinite(raw_score):raise ValueError("nonfinite role score")
        score=float(np.clip(raw_score,-1.,1.))
        row.update(canonical=canonical,token_ids=tok,vector_sha=sha256(vector.astype('<f8').tobytes()).hexdigest())
        if abs(score)<access.min_abs:row['status']="uncertain_margin"
        else:row.update(coordinate=score,qualified=True)
        rows.append(row)
    result=dict(access_sha=access.sha,source_sha=source.input_digest,span_sha=source.digest,evidence_sha=evidence.sha,memory_sha=memory.sha,space_sha=access.vector_space_sha,scope=expected_scope,axes=rows,fact_authority=False,execution_permitted=False)
    return dict(result,proposal_sha=digest(result))
