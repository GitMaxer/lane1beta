"""Detached actual native standalone temporal codec, source-observed tangent controls."""
from dataclasses import dataclass
import base64,hashlib,math
from pathlib import Path
import torch
from torch.nn import functional as F
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer as NativeCodec
CODEC_SHA='9ff09f502e555c5cd8117fccaa45fda9d3a9b8becf254ef27e26d339766b478d'
ROLE='observed_color_attribute';ANGLES=(.00001,.001,.01,.05,.35)
def require(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(t):return t.detach().contiguous().cpu().numpy().tobytes()
def same(a,b):return a.shape==b.shape and a.dtype==b.dtype and raw(a)==raw(b)
def source_packet(p):
    require(type(p)is dict and set(p)=={'shape','dtype','sha256','b64'}and p['shape']==[64]and p['dtype']=='float32'and type(p['b64'])is str and len(p['b64'])==344 and type(p['sha256'])is str and len(p['sha256'])==64,'actual 64D archived FP32 receipt');b=base64.b64decode(p['b64'],validate=True);require(len(b)==256 and sha(b)==p['sha256'],'exact archived source raw SHA');x=torch.frombuffer(bytearray(b),dtype=torch.float32);require(bool(torch.isfinite(x).all())and float(x.double().norm())>1e-8,'finite nonzero source cue');return x

def check_source(repo):require(sha((Path(repo)/'ziwago/cortex/genesis_engine.py').read_bytes())==CODEC_SHA,'exact actual native codec source')
def unit(x):return x.double()/x.double().norm()
def angle(a,b):return math.acos(max(-1.,min(1.,float(unit(a)@unit(b)))))
def cos(a,b):return max(-1.,min(1.,float(unit(a)@unit(b))))

@dataclass(frozen=True,slots=True)
class SourceWitness:
    key:str
    raw_sha:str
    role:str
    literal:str
    sites:tuple
    ids:tuple
    span:tuple
    template:int
    @property
    def group(self):return sha((self.role+'\0'+self.literal).encode())

def witness(key,raw_prompt,prompt_ids,raw_sha,w):
    require(type(key)is str and 0<len(key)<=256 and type(raw_prompt)is str and type(raw_sha)is str and sha(raw_prompt.encode('utf8'))==raw_sha,'actual source occurrence raw SHA')
    require(type(w)is dict and set(w)=={'ids','literal','role','sites','span','template'}and all(type(w[k])is str and 0<len(w[k])<=128 for k in ('literal','role')) and type(w['template'])is int and w['template']>=0,'typed observed input witness')
    a,b=w['span'];sites=w['sites'];ids=w['ids'];r=raw_prompt.encode('utf8');require(type(a)is int and type(b)is int and 0<=a<b<=len(r)and r[a:b].decode('utf8')==w['literal'],'actual literal span in source bytes')
    require(type(sites)is list and type(ids)is list and 0<len(sites)==len(ids)<=64 and all(type(i)is int and 0<=i<len(prompt_ids)for i in sites)and [prompt_ids[i]for i in sites]==ids,'actual observed BPE sites')
    return SourceWitness(key,raw_sha,w['role'],w['literal'],tuple(sites),tuple(ids),(a,b),w['template'])

def observed_tangent(q,y):
    u=unit(q);v=unit(y);t=v-(u@v)*u;require(float(t.norm())>1e-8,'nondegenerate actual measured tangent');return u,t/t.norm()
def matched_sham(u,t):
    z=t.roll(1);z=z-(z@u)*u-(z@t)*t;require(float(z.norm())>1e-8,'fixed independent sham tangent degeneracy');z=z/z.norm();require(abs(float(z@u))<1e-10 and abs(float(z@t))<1e-10,'actual orthogonal matched sham');return z

def counterfactual(q,delivered,source,expected_key,theta,sham=False):
    # Observed source fixture only; unknown/foreign source no direction generation.
    if type(source)is not SourceWitness or source.key!=expected_key or source.role!=ROLE:return q,'EXACT_UNKNOWN_OR_FOREIGN_FALLBACK'
    require(type(theta)is float and theta in ANGLES and type(sham)is bool,'fixed preregistered theta')
    u,t=observed_tangent(q,delivered);d=matched_sham(u,t)if sham else t;y=((math.cos(theta)*u+math.sin(theta)*d)*q.double().norm()).float();require(abs(float(y.double().norm()-q.double().norm()))<2e-6*max(1.,float(q.double().norm()))and abs(angle(q,y)-theta)<2e-6,'matched actual source norm and angle');return y,'MATCHED_SHAM'if sham else 'OBSERVED_SOURCE_TANGENT'

@dataclass(frozen=True,slots=True)
class CodecObservation:
    input_sha:str
    raster_sha:str
    decoded_sha:str
    token_sha:str
    raster:torch.Tensor
    token:torch.Tensor
    clipped:int

def encode(x):
    require(type(x)is torch.Tensor and x.dtype==torch.float32 and x.shape==(64,)and bool(torch.isfinite(x).all())and float(x.double().norm())>1e-8,'actual fixed component input');codec=NativeCodec(n_gamma_slots=1,bins_per_gamma=81);role=codec.ROLE_SLOT_NAMES[0]
    r,w=codec.encode_roles_into_theta_spike_train({role:x});decoded,report=codec.decode_roles_from_theta_spike_train(r,return_report=True);v=decoded[role];out=F.normalize(v,dim=0)
    # Independent exact current codec arithmetic on actual observed input, no owner.
    delay=torch.round((1-x.clamp(-.5,.5)/.5)*.5*80).long();want=torch.zeros((81,64),dtype=torch.float32);want[delay,torch.arange(64)]=1.;want_v=.5*(1-2*want.ne(0).long().argmax(0).float()/80)
    require(same(r,want)and same(v,want_v)and w[role]==(0,81)and int(r.count_nonzero())==64 and report['roles'][role]['available_neurons']==64 and report['roles'][role]['extra_events']==0,'actual native TTFS independent exact law');require(bool(torch.isfinite(out).all())and float(out.norm())>0,'actual nonzero normalized decoded token')
    return CodecObservation(sha(raw(x)),sha(raw(r)),sha(raw(v)),sha(raw(out)),r,out,int((x.abs()>.5).sum()))

def compare(x,y,a=None,b=None):
    a=encode(x)if a is None else a;b=encode(y)if b is None else b
    require(a.input_sha==sha(raw(x))and b.input_sha==sha(raw(y)),'same actual input/codec observation');return dict(raw_equal=a.input_sha==b.input_sha,raster_equal=a.raster_sha==b.raster_sha,decoded_equal=a.decoded_sha==b.decoded_sha,token_equal=a.token_sha==b.token_sha,input_angle=angle(x,y),post_angle=angle(a.token,b.token),input_l2=float((x.double()-y.double()).norm()),token_l2=float((a.token.double()-b.token.double()).norm()),raster_hamming=int((a.raster!=b.raster).sum()),input_clipped=[a.clipped,b.clipped])
