"""Experimental role-slot sensory cue. Separate from literal identity and memory authority."""
import inspect,textwrap,types,math
import numpy as np
import torch
from frame import witness,canonical
from layout import raw,exact
from ziwago.cognition.language.query_preparation import _ordered_bind
from probe import clock,sha

def unit(x):
    if not torch.is_tensor(x) or x.shape!=(64,) or not torch.isfinite(x).all() or float(x.norm())<=1e-12:raise ValueError('invalid role cue')
    return torch.nn.functional.normalize(x,p=2,dim=0)

def field_vec(c,text):
    ids=exact(' '+text);assert raw(c._id_to_token_raw,ids)==b' '+text.encode('utf-8')
    vs=torch.stack([c.get_vec64(i).detach().float().cpu() for i in ids])
    return torch.as_tensor(_ordered_bind(vs.double().numpy()),dtype=vs.dtype)

def bind_slots(vecs,kind='factor'):
    if len(vecs)!=3:raise ValueError('three role slots required')
    r,a,p=[unit(x).detach().float().cpu() for x in vecs]
    if kind=='bag':return unit(r+a+p)
    if kind=='factor_reverse':a,p=p,a
    elif kind!='factor':raise ValueError(kind)
    return unit(torch.as_tensor(_ordered_bind(torch.stack([r,a,p]).double().numpy()),dtype=r.dtype))

def canonical_transmission(c,frame):
    text=canonical(tuple(frame));ids=exact(' '+text);assert raw(c._id_to_token_raw,ids)==b' '+text.encode('utf-8')
    observed=[];old=c._transmit_temporal_vector
    def capture(x):
        y=old(x);observed.append((x.detach().clone(),y.detach().clone()));return y
    c._transmit_temporal_vector=capture
    try:out=c.compute_stimulus_vec64(ids)
    finally:c._transmit_temporal_vector=old
    assert len(observed)==1 and torch.equal(observed[0][1],out)
    return ids,observed[0][0],observed[0][1]

def encode_frame(c,frame,mode):
    rel,a,p=tuple(frame)
    if mode in ('canonical','canonical_reverse','canonical_pre'):
        if mode=='canonical_reverse':a,p=p,a
        if mode=='canonical_pre':return unit(canonical_transmission(c,(rel,a,p))[1].detach().float().cpu())
        ids=exact(' '+canonical((rel,a,p)));assert raw(c._id_to_token_raw,ids)==b' '+canonical((rel,a,p)).encode('utf-8')
        return unit(c.compute_stimulus_vec64(ids).detach().float().cpu())
    if mode in ('factor','factor_reverse','bag','factor_post'):
        f=bind_slots([field_vec(c,x) for x in (rel,a,p)],'factor' if mode=='factor_post' else mode)
        return unit(c._transmit_temporal_vector(f).detach().float().cpu()) if mode=='factor_post' else f
    raise ValueError(mode)

def combine(base,apical,cue,gain=.5):
    """Role cue has bounded amplitude relative to one unit native context; off is exact identity."""
    if not isinstance(gain,(int,float)) or not math.isfinite(float(gain)) or not 0<=gain<=1:raise ValueError('invalid cue gain')
    if cue is None or gain==0:return torch.nn.functional.normalize(base+apical,p=2,dim=0)
    return torch.nn.functional.normalize(base+apical+float(gain)*unit(cue).to(base),p=2,dim=0)

class Lane:
    def __init__(self,c,mode,gain=.5):
        assert mode in ('off','canonical','factor','canonical_reverse','factor_reverse','bag','canonical_pre','factor_post');assert 0<=gain<=1
        self.c=c;self.mode=mode;self.gain=gain;self.ready=False;self.cue=None;self.frame=None;self.observations=[];self.records=[];self.reason='unobserved'
    def reset(self):self.ready=False;self.cue=None;self.frame=None;self.reason='unobserved'
    def observe(self,idx,text,rows,onset,unconditional=False):
        self.ready=True;self.cue=None;self.frame=None;self.reason='unconditional' if unconditional else 'missing_or_gap'
        if not unconditional and idx.key(rows,onset) is not None:
            self.frame,self.reason=idx.resolve_frame(text,rows,onset)
            if self.frame is not None and self.mode!='off':self.cue=encode_frame(self.c,self.frame['frame'],self.mode)
        z=dict(text=text,source_sha=None if self.frame is None else self.frame['source_sha'],frame=None if self.frame is None else self.frame['frame'],reason=self.reason,history=[{k:v for k,v in x.items() if k in ('text','ids','tick','start','end','seal')} for x in (rows or [])[-2:]],onset=onset,mode=self.mode,gain=self.gain,active=self.cue is not None,cue_sha=None if self.cue is None else sha(self.cue),cue_vector=None if self.cue is None else self.cue.tolist())
        self.observations.append(z)
    def mix(self,core,q,prefix,pos,base,apical):
        a=apical.to(q);native=combine(base,a,None);result=combine(base,a,self.cue if self.ready else None,self.gain)
        if self.ready:self.records.append(dict(tick=clock(core),prefix=list(prefix),position=pos,source_query_sha=sha(q),native_mix_sha=sha(native),native_mix=native.detach().float().flatten().tolist(),base_sha=sha(base),apical_sha=sha(a),cue_sha=sha(self.cue) if self.cue is not None else None,cue_norm=float(self.cue.norm()) if self.cue is not None else 0.,cue_vector=None if self.cue is None else self.cue.tolist(),mixed_sha=sha(result),mixed=result.detach().float().flatten().tolist(),mix_cos=float(torch.nn.functional.cosine_similarity(native,result,dim=0)),active=self.cue is not None,mode=self.mode,gain=self.gain,reason=self.reason))
        return result
    def install(self):
        old=self.c._language_token_components;f=old.__func__;s=textwrap.dedent(inspect.getsource(f));needle='mesh_state = F.normalize(mesh_base_state + apical_context.to(q_vec), p=2, dim=0)';assert s.count(needle)==1
        s=s.replace(needle,'mesh_state = wave21_mix(self, q_vec, prefix, pos, mesh_base_state, apical_context)')
        ns=dict(f.__globals__,wave21_mix=self.mix);exec(compile(s,'<wave21-native-source-role-lane>','exec'),ns);self.c._language_token_components=types.MethodType(ns[f.__name__],self.c);return old
