"""Prospective current-training full-vocabulary capture contract, data only.

No native owner or hook. Caller must independently authorize and freshly
revalidate source/occurrence and skill scope. This verifies exact historical
CE/feature bytes and full projector logical SHA, not ownership or truth.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json
import numpy as np
import torch
import ziwago.organism.trainer_handoff as handoff
from full_utility import Input,eligible,require,_shape_pin

HANDOFF_SHA='feb39e6d0ee32e9f0673c43e9325b209ab4a34b922a1ad6cdc76751f868dbc5d'
EOS=50256

def sha(x):return hashlib.sha256(x).hexdigest()
def valid_sha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)

def _f32(raw,digest,count):
    require(type(raw)is bytes and len(raw)==count*4 and valid_sha(digest)and sha(raw)==digest,'exact captured FP32 byte receipt')
    x=np.frombuffer(raw,dtype='<f4');require(np.isfinite(x).all(),'finite captured FP32 values');return x

@dataclass(frozen=True)
class Step:
    source:str
    pair_id:str
    phase:str
    target_token_id:int
    feature_bytes:bytes
    feature_sha:str
    projected_bytes:bytes
    projected_sha:str
    error_bytes:bytes
    native_error_sha:str
    gain:float

@dataclass(frozen=True)
class Source:
    source:str
    context:int
    current_source_receipt_sha:str # independently revalidated by caller, not authenticated by this helper
    onset:Step
    stop:Step


def capture(projector, expected_projector_sha,token_ids,sources,*,column_chunk=512,byte_cap=268435456,forecast_byte_cap=134217728,known_reference=None):
    require(sha(Path(handoff.__file__).read_bytes())==HANDOFF_SHA,'exact native logical digest source pin')
    require(type(projector)is torch.Tensor and projector.device.type=='cpu' and projector.dtype==torch.float32 and projector.ndim==2 and projector.is_contiguous(),'explicit exact CPU snapshot of full native W required')
    require(valid_sha(expected_projector_sha)and type(token_ids)is tuple and type(sources)is tuple and 0<len(sources)<=128,'bounded explicit current capture')
    require(type(column_chunk)is int and 1<=column_chunk<=2048 and type(byte_cap)is int and 1<=byte_cap<=536870912,'bounded capture staging')
    d,v=tuple(projector.shape);n=len(sources)
    require(0<d<=4096 and 1<v<=65536 and len(token_ids)==v==len(set(token_ids)) and all(type(t)is int and t>=0 for t in token_ids)and EOS in token_ids,'full exact actual vocabulary columns including EOS')
    # Account existing projector bytes, captured historical bytes, derived FP64
    # arrays and bounded chunk/copies. Not a complete Python RSS proof.
    estimated=projector.numel()*4 + n*2*(2*d+v)*4 + n*(3*d+2*v+v)*8 + d*column_chunk*8 + n*column_chunk*8 + n*n*2*8
    require(estimated<=byte_cap,'capture byte bound')
    require(handoff.data_sha256(projector)==expected_projector_sha,'exact current full projector SHA')
    W=projector.detach().numpy();require(np.isfinite(W).all(),'finite actual projector')
    index={t:i for i,t in enumerate(token_ids)};source_ids=[];contexts=[];pins=[];targets=np.empty((n,2),np.int64);X=np.empty((n,d),np.float64);Z=np.empty((n,2,d),np.float64);E=np.empty((n,2,v),np.float64);G=np.empty((n,2),np.float64)
    for i,r in enumerate(sources):
        require(type(r)is Source and type(r.source)is str and 0<len(r.source)<=256 and r.source not in source_ids and type(r.context)is int and valid_sha(r.current_source_receipt_sha),'caller current independent source proof required')
        source_ids.append(r.source);contexts.append(r.context);record=[]
        for p,(name,s)in enumerate((('ONSET',r.onset),('STOP',r.stop))):
            require(type(s)is Step and s.source==r.source and s.phase==name and type(s.pair_id)is str and bool(s.pair_id) and len(s.pair_id)<=256 and type(s.target_token_id)is int and s.target_token_id in index and (s.target_token_id==EOS if p else s.target_token_id!=EOS) and type(s.gain)in (float,int)and 0<=s.gain<=1e6,'actual source/matched phase target receipt')
            feature=_f32(s.feature_bytes,s.feature_sha,d);z=_f32(s.projected_bytes,s.projected_sha,d);err=_f32(s.error_bytes,s.native_error_sha,v)
            if p==0:X[i]=feature
            Z[i,p]=z;E[i,p]=err;G[i,p]=s.gain;targets[i,p]=index[s.target_token_id]
            record.append([s.pair_id,s.phase,s.target_token_id,s.feature_sha,s.projected_sha,s.native_error_sha,s.gain])
        pins.append(sha(json.dumps([r.source,r.context,r.current_source_receipt_sha,record],separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()))
    known=tuple(sorted(set(map(int,targets.flat))))
    # This is explicitly frozen FP64 projection, not the native free greedy score
    # calculation. Chunking prevents expanding the full FP32 W to FP64 at once.
    S=np.empty((n,v),np.float64)
    for i in range(0,v,column_chunk):S[:,i:i+column_chunk]=X@W[:,i:i+column_chunk].astype(np.float64)
    C=np.stack([[X@Z[j,p]for p in (0,1)]for j in range(n)])
    if known_reference is not None:
        require(type(known_reference)is np.ndarray and known_reference.dtype==np.float64 and known_reference.shape==(n,len(known))and np.isfinite(known_reference).all(),'actual known-column independent baseline reference')
        require(float(np.max(np.abs(S[:,known]-known_reference)))<1e-10,'chunked full baseline agrees with actual known score reference')
    require(handoff.data_sha256(projector)==expected_projector_sha,'current full projector changed while capturing')
    inp=Input(tuple(source_ids),token_ids,targets[:,0].copy(),S,C,G,E,targets,tuple(contexts),known,'current_full_training_claim',tuple(pins),expected_projector_sha)
    eligible(inp,forecast_byte_cap)
    return inp,dict(projector_sha=expected_projector_sha,actual_source_receipt_sha=[r.current_source_receipt_sha for r in sources],capture_receipt_sha=pins,full_baseline_sha=_shape_pin(S),full_CE_bytes_receipts_exact=True,logical_capture_bound=estimated,column_chunk=column_chunk,projector_unchanged=True,source_authority_verified_by_caller_only=True,authority=False,execution_permitted=False)
