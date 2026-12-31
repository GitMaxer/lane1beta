"""Group-balanced learned role/scope candidate with source-bound readout.
No role lookup table, parser or implicit fact. Structural masking is an
experimental nuisance-invariance assumption; lexical semantics remain necessary.
"""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
import numpy as np
from ..vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..vsa2_residual.role_block_bridge import arrange_slots
from ...global_merge.role_frame_chart import RoleFrameBlock
from ..vsa2_residual.block_operator import ROLE_SCHEMA
MODES=("position","raw_lexical","native64","masked_lexical","masked_native","mixed")
def digest(o):return sha256(json.dumps(o,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()
def unit(x):
    x=np.asarray(x,float);n=np.linalg.norm(x)
    return x/n if n>1e-12 else x
def token_spans(core,text,mentions,predicate):
    ids=tuple(core.encode_text(text));decoded=[core.decode_tokens([i]) for i in ids]
    if ''.join(decoded)!=' '+text:raise ValueError('unsupported non-ASCII or token reconstruction')
    ends=np.cumsum([len(x) for x in decoded]);starts=np.r_[0,ends[:-1]]
    def align(s):
        a,b=s
        hit=np.flatnonzero((ends>a+1)&(starts<b+1))
        if not len(hit) or ends[hit[-1]]!=b+1 or ''.join(decoded[hit[0]:hit[-1]+1]).strip()!=text[a:b]:
            raise ValueError('source span cuts a BPE piece')
        return int(hit[0]),int(hit[-1]+1)
    return ids,tuple(align(s) for s in mentions),align(predicate)
@dataclass(frozen=True)
class Source:
    text:str
    ids:tuple
    spans:tuple
    predicate:tuple
    views:np.ndarray
    stock:np.ndarray
    def __post_init__(self):
        object.__setattr__(self,'ids',tuple(self.ids))
        object.__setattr__(self,'spans',tuple(tuple(v) for v in self.spans))
        object.__setattr__(self,'predicate',tuple(self.predicate))
        if any(len(v)!=2 or any(type(i) is not int for i in v) for v in (*self.spans,self.predicate)):
            raise ValueError('exact token span indexes')
        if (type(self.text) is not str or not self.text or not 3<=len(self.ids)<=32 or any(type(i) is not int or not 0<=i<50257 for i in self.ids) or len(self.ids)!=len(self.views) or self.views.shape!=(len(self.ids),64)
                or self.stock.shape!=(64,) or not np.isfinite(self.views).all() or not np.isfinite(self.stock).all()):
            raise ValueError('native source view')
        spans=sorted((*self.spans,self.predicate))
        if len(self.spans)!=2 or self.spans[0]>=self.spans[1] or any(not 0<=a<b<=len(self.ids) for a,b in spans) or any(b>c for (_,b),(c,_) in zip(spans,spans[1:])):
            raise ValueError('independent source spans')
        for field in ('views','stock'):
            x=np.ascontiguousarray(getattr(self,field));immutable=np.frombuffer(x.tobytes(),dtype=x.dtype).reshape(x.shape);object.__setattr__(self,field,immutable)
    @cached_property
    def content_pin(self):
        return digest((self.text,self.ids,self.spans,self.predicate))
    @cached_property
    def observation_pin(self):
        # Annotation changes cannot turn one raw observation into new evidence.
        return digest((self.text,self.ids))
    @cached_property
    def pin(self):
        return digest((self.text,self.ids,self.spans,self.predicate,input_pin(self.views,self.spans),sha256(np.asarray(self.stock,dtype='<f8').tobytes()).hexdigest()))
def hashed(seq,width=1024,regional=False):
    a=np.zeros(width)
    for k in (1,2,3):
        for i in range(len(seq)-k+1):
            t=tuple(seq[i:i+k]);h=sha256(repr(t).encode()).digest()
            a[int.from_bytes(h[:8],'little')%width]+=(-1 if h[8]&1 else 1)
    return unit(a)
def features(src,mode):
    if mode not in MODES:raise ValueError('mode')
    ids=src.ids;x=np.asarray(src.views,float)
    markers=sorted((*[(a,b,f'M{i}') for i,(a,b) in enumerate(src.spans)],(*src.predicate,'P')))
    if mode=='position':
        return np.array([1.,*(a/len(ids) for a,b,k in markers),*(b/len(ids) for a,b,k in markers),len(ids)/32],float)
    if mode=='raw_lexical':
        return hashed([str(i) for i in ids])
    if mode=='native64':return unit(src.stock)
    masked=[];parts=[];start=0
    for a,b,k in markers:
        region=x[start:a]
        parts.append(unit(region.mean(0)) if len(region) else np.zeros(64))
        masked.extend(f'{k}:before:{i}' for i in ids[start:a]);masked.append(k);start=b
    region=x[start:];parts.append(unit(region.mean(0)) if len(region) else np.zeros(64))
    masked.extend(f'END:{i}' for i in ids[start:])
    lex=hashed(masked);geo=unit(np.concatenate(parts))
    if mode=='masked_lexical':return lex
    if mode=='masked_native':return geo
    return np.r_[np.sqrt(.6)*lex,np.sqrt(.4)*geo]
@dataclass(frozen=True)
class Example:
    group:str
    source:Source
    actor:int
    def __post_init__(self):
        if type(self.group) is not str or not self.group or type(self.source) is not Source or type(self.actor) is not int or self.actor not in (0,1,2):
            raise ValueError('typed source example')
@dataclass(frozen=True)
class Model:
    mode:str
    weight:np.ndarray
    threshold:float|None
    evidence:tuple
    def __post_init__(self):
        widths=dict(position=9,raw_lexical=1025,native64=65,masked_lexical=1025,masked_native=257,mixed=1281)
        w=np.ascontiguousarray(self.weight,dtype='<f8')
        if self.mode not in widths or w.shape!=(widths[self.mode],3) or not np.isfinite(w).all() or (self.threshold is not None and (not np.isfinite(self.threshold) or self.threshold<0)):
            raise ValueError('finite qualified model')
        object.__setattr__(self,'weight',np.frombuffer(w.tobytes(),dtype='<f8').reshape(w.shape))
        object.__setattr__(self,'evidence',tuple(tuple(v) for v in self.evidence))
    @cached_property
    def pin(self):
        return digest((self.mode,self.threshold,self.evidence,sha256(np.asarray(self.weight,dtype='<f8').tobytes()).hexdigest()))
    def raw(self,src):
        f=np.r_[features(src,self.mode),1.]
        z=f@self.weight
        order=np.argsort(z);winner=int(order[-1]);margin=float(z[order[-1]]-z[order[-2]])
        return winner,margin
    def classify(self,src):
        y,m=self.raw(src)
        return y if self.threshold is not None and y!=2 and m>=max(self.threshold,1e-12) else None
def fit(fit_rows,cal_rows,mode):
    fit_rows,cal_rows=tuple(fit_rows),tuple(cal_rows)
    all_rows=fit_rows+cal_rows
    if any(type(r) is not Example for r in all_rows):raise ValueError('typed examples')
    if set(r.group for r in fit_rows)&set(r.group for r in cal_rows) or len({r.source.observation_pin for r in all_rows})!=len(all_rows):
        raise ValueError('source/group leakage')
    if not fit_rows or not cal_rows or set(r.actor for r in fit_rows)!={0,1,2}:raise ValueError('independent role evidence')
    x=np.stack([np.r_[features(r.source,mode),1.] for r in fit_rows]);y=np.eye(3)[[r.actor for r in fit_rows]]
    counts={g:sum(q.group==g for q in fit_rows) for g in {r.group for r in fit_rows}}
    w=np.sqrt([1/counts[r.group] for r in fit_rows])
    a=x*w[:,None];b=y*w[:,None]
    coef=a.T@np.linalg.solve(a@a.T+.25*np.eye(len(a)),b)
    coef=np.frombuffer(coef.tobytes(),dtype=coef.dtype).reshape(coef.shape)
    m=Model(mode,coef,None,tuple((r.group,r.source.pin,r.actor) for r in all_rows))
    scores=[(*m.raw(r.source),r.actor) for r in cal_rows]
    # fixed minimum calibration coverage; no threshold selected on held rows.
    candidates=[]
    for t in sorted({v for _,v,_ in scores}):
        admitted=[(a,b) for a,v,b in scores if a!=2 and v>=max(t,1e-12)]
        if len(admitted)>=16 and all(a==b for a,b in admitted):candidates.append((len(admitted),-t))
    threshold=-max(candidates)[1] if candidates else None
    return Model(mode,coef,threshold,m.evidence)
def route(model,src,receipt,*,expected_model_pin,expected_source_pin,scope='dyadic-event'):
    v=input_pin(src.views,src.spans)
    def finish(status,actor=None):
        return RoleFrameBlock(status,ROLE_SCHEMA,expected_model_pin,expected_source_pin,v,scope,actor,
                              arrange_slots(src.views,src.spans,actor) if actor is not None else None,
                              (model.pin,) if actor is not None else ())
    if expected_model_pin!=model.pin:return finish('foreign_chart')
    if expected_source_pin!=src.pin:return finish('source_view_mismatch')
    if type(receipt) is not ContextReceipt or receipt.origin!='observed' or receipt.source_sha!=expected_source_pin:
        return finish('independent_context_required')
    if receipt.view_sha!=v:return finish('source_view_mismatch')
    if receipt.context!=scope:return finish('scope_disagreement')
    y=model.classify(src)
    return finish('candidate',y) if y is not None else finish('unknown_orientation')
