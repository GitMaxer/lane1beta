"""Data-only prospective rectangular full-score capture; no native hooks/authority."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,numpy as np,torch
import capture_contract as base
from rectangular import RectInput,eligible,require,_sh,_pin

BASE_PIN='0b3a1002e96b3c3e86903802239ae32f98b365a17bcefd495de364e134149cd0'
@dataclass(frozen=True)
class Probe:
    source:str
    context:int
    current_source_receipt_sha:str
    actual_ONSET_pair_id:str
    target_token_id:int
    feature_bytes:bytes
    feature_sha:str
    missing_actual_STOP:bool


def _sha(b):return hashlib.sha256(b).hexdigest()
def capture(projector,expected_projector_sha,token_ids,probes,candidates,*,column_chunk=512,byte_cap=536870912,forecast_byte_cap=268435456,known_reference=None):
    _pin();require(_sha(Path(base.__file__).read_bytes())==BASE_PIN and _sha(Path(base.handoff.__file__).read_bytes())==base.HANDOFF_SHA,'exact v1 capture and native digest source pins')
    require(type(projector)is torch.Tensor and projector.device.type=='cpu'and projector.dtype==torch.float32 and projector.ndim==2 and projector.is_contiguous(),'explicit full CPU W snapshot')
    require(_sh(expected_projector_sha)and type(token_ids)is tuple and type(probes)is tuple and type(candidates)is tuple and 0<len(candidates)<=len(probes)<=128,'bounded explicit current sources')
    require(type(column_chunk)is int and 1<=column_chunk<=2048 and type(byte_cap)is int and 1<=byte_cap<=805306368,'bounded capture')
    d,v=tuple(projector.shape);n,m=len(probes),len(candidates)
    require(0<d<=4096 and 1<v<=65536 and len(token_ids)==v==len(set(token_ids))and all(type(t)is int and t>=0 for t in token_ids)and base.EOS in token_ids,'full exact vocabulary columns including EOS')
    est=projector.numel()*4+n*d*4+m*2*(2*d+v)*4+n*(d+v)*8+m*2*(d+v+n)*8+(d+n)*column_chunk*8
    require(est<=byte_cap,'bounded logical rectangular capture allocation')
    require(base.handoff.data_sha256(projector)==expected_projector_sha,'exact current full projector SHA');W=projector.detach().numpy();require(np.isfinite(W).all(),'finite actual projector')
    idx={t:i for i,t in enumerate(token_ids)};pi={};names=[];contexts=[];missing=[];pp=[];X=np.empty((n,d),np.float64);Y=np.empty(n,np.int64)
    for i,r in enumerate(probes):
        require(type(r)is Probe and type(r.source)is str and 0<len(r.source)<=256 and r.source not in pi and type(r.context)is int and _sh(r.current_source_receipt_sha)and type(r.actual_ONSET_pair_id)is str and 0<len(r.actual_ONSET_pair_id)<=256 and type(r.target_token_id)is int and r.target_token_id in idx and r.target_token_id!=base.EOS and type(r.missing_actual_STOP)is bool,'actual current scored ONSET probe and explicit STOP availability')
        X[i]=base._f32(r.feature_bytes,r.feature_sha,d);Y[i]=idx[r.target_token_id];pi[r.source]=i;names.append(r.source);contexts.append(r.context)
        if r.missing_actual_STOP:missing.append(r.source)
        pp.append(_sha(json.dumps([r.source,r.context,r.current_source_receipt_sha,r.actual_ONSET_pair_id,r.target_token_id,r.feature_sha,r.missing_actual_STOP],ensure_ascii=False,separators=(',',':')).encode()))
    cand=[];cp=[];Z=np.empty((m,2,d),np.float64);E=np.empty((m,2,v),np.float64);G=np.empty((m,2),np.float64);P=np.empty((m,2),np.int64)
    for j,r in enumerate(candidates):
        require(type(r)is base.Source and r.source in pi and r.source not in cand and r.source not in missing,'candidate requires actually observed STOP on a current probe')
        p=probes[pi[r.source]];require(r.context==p.context and r.current_source_receipt_sha==p.current_source_receipt_sha,'same current source occurrence/context proof');cand.append(r.source);records=[]
        for k,(phase,s)in enumerate((('ONSET',r.onset),('STOP',r.stop))):
            require(type(s)is base.Step and s.source==r.source and s.phase==phase and type(s.pair_id)is str and 0<len(s.pair_id)<=256 and type(s.target_token_id)is int and s.target_token_id in idx and type(s.gain)in (float,int)and 0<=s.gain<=1e6,'actual complete candidate phase receipt')
            if k==0:require(s.pair_id==p.actual_ONSET_pair_id and s.target_token_id==p.target_token_id and s.feature_sha==p.feature_sha and s.feature_bytes==p.feature_bytes,'candidate ONSET matches actual current probe receipt')
            else:require(s.target_token_id==base.EOS,'actual STOP target')
            base._f32(s.feature_bytes,s.feature_sha,d);Z[j,k]=base._f32(s.projected_bytes,s.projected_sha,d);E[j,k]=base._f32(s.error_bytes,s.native_error_sha,v);G[j,k]=s.gain;P[j,k]=idx[s.target_token_id]
            records.append([s.pair_id,s.phase,s.target_token_id,s.feature_sha,s.projected_sha,s.native_error_sha,s.gain])
        cp.append(_sha(json.dumps([r.source,r.context,r.current_source_receipt_sha,records],ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()))
    known=tuple(sorted(set(map(int,Y))|set(map(int,P.flat))));S=np.empty((n,v),np.float64)
    for j in range(0,v,column_chunk):S[:,j:j+column_chunk]=X@W[:,j:j+column_chunk].astype(np.float64)
    C=np.stack([[X@Z[j,k]for k in (0,1)]for j in range(m)])
    if known_reference is not None:
        require(type(known_reference)is np.ndarray and known_reference.dtype==np.float64 and known_reference.shape==(n,len(known))and np.isfinite(known_reference).all()and np.max(np.abs(S[:,known]-known_reference))<1e-10,'actual known scores agree with full current capture')
    require(base.handoff.data_sha256(projector)==expected_projector_sha,'current full W changed during capture')
    x=RectInput(tuple(names),tuple(cand),token_ids,Y,S,C,G,E,P,tuple(contexts),known,tuple(missing),tuple(pp),tuple(cp),'current_full_training_claim',expected_projector_sha);eligible(x,forecast_byte_cap)
    return x,dict(projector_sha=expected_projector_sha,full_baseline_sha=base._shape_pin(S),probe_count=n,eligible_count=m,missing_STOP_probes=missing,missing_STOP_error_arrays=0,logical_capture_bound=est,projector_unchanged=True,source_authority_verified_by_caller_only=True,full_candidate_CE_bytes_receipts_exact=True,authority=False,execution_permitted=False)
