"""G10b source-only onset cue and actual native matched SWR writer helper."""
from __future__ import annotations
import contextlib,functools,copy,hashlib,json,math
import numpy as np
import torch
import crossed_panel as cross
SEED=3567;ANGLE=.35;MATCH_DOSE=.01;TOL=2e-6
def require(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return sha(x.detach().cpu().contiguous().numpy().tobytes())
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def receipt(x):
    import base64
    a=x.detach().cpu().contiguous().numpy();b=a.tobytes();return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(b),b64=base64.b64encode(b).decode())
def unit(x):
    a=np.asarray(x,float);n=float(np.linalg.norm(a));require(np.isfinite(n)and n>1e-12,'nonzero source geometry');return a/n
def codevec(*parts):
    h=hashlib.sha256(canon([SEED,*parts]).encode()).digest();b=hashlib.shake_256(h).digest(64*4);return unit(np.frombuffer(b,dtype='<u4').astype(float)*2/(2**32-1)-1)
def literal(raw):
    f=cross.parse(raw);require(f is not None,'exact V4 literal source');parts=[]
    for r in f.participants:parts.append(dict(role=r.grammatical_role,ref=r.identity.text(raw),mass=r.measurement.text(raw),kind=r.kind.text(raw),texture=r.texture.text(raw)))
    role=f.query_marker.text(raw);require(role in ('sender','recipient')and b'badge color'in raw,'literal query role/facet only')
    return dict(parts=parts,query=role,context=f.situation.text(raw),key=(cross.relation_key(raw),role,'badge'))
def source_key(s):return literal(s.raw)['key']
def chart(raw):
    f=literal(raw);parts=f['parts'];anchor=unit(sum(codevec('ref',p['ref'])for p in parts));role=unit(sum(codevec('role-ref',p['role'],p['ref'])for p in parts));prop=unit(sum(codevec('property',p['role'],p['mass'],p['kind'],p['texture'])for p in parts));q=codevec('query',f['query']);c=codevec('context',f['context']);return unit(.4*anchor+.6*role+.25*prop+.3*q+.2*c)
def source_cue(raw,base,mode):
    require(mode in ('native','typed','rotated')and base.dtype==torch.float32 and base.device.type=='cpu'and base.shape==(64,)and bool(torch.isfinite(base).all()),'actual native cue contract')
    if mode=='native':return base.detach().clone()
    t=chart(raw)
    if mode=='rotated':
        rng=np.random.default_rng(np.random.SeedSequence([SEED,1733]));t=t[rng.permutation(64)]*rng.choice([-1.,1.],size=64)
    a=base.detach().numpy().astype(float);norm=float(np.linalg.norm(a));q=unit(a);z=t-float(t@q)*q;require(np.linalg.norm(z)>1e-10,'nondegenerate typed tangent');out=(norm*(np.cos(ANGLE)*q+np.sin(ANGLE)*unit(z))).astype(np.float32)
    require(abs(np.linalg.norm(out)-norm)<2e-6 and abs(float(np.arccos(np.clip(unit(out)@q,-1,1)))-ANGLE)<1e-6,'exact norm and angle')
    return torch.from_numpy(out)

def live_authority(ro,gate,s,row):
    """Source key + actual row only. Trace observed from live memory, never geometry input."""
    k=source_key(s);require(type(row)is int and 0<=row<len(gate.rows)and ro is gate.ro and gate.rows[row]=={k}and len(ro.w_ca3_attractors)==len(gate.rows),'exact unique source-row authority')
    require(ro.episode_trace_status(row)=='unique','actual unique native trace');trace=tuple(ro.episode_trace(row));require(trace and all(type(t)is int and t>=0 and t in ro.tok_to_col for t in trace),'actual live trace active native vocabulary')
    return k,trace,ro.w_ca3_attractors[row]
class DoseRefused(RuntimeError):pass

def replay_step(ro,gate,s,row,mode,emit,step):
    k,trace,base=live_authority(ro,gate,s,row);target=trace[0];cue=source_cue(s.raw,base,mode);d=ro.apical_episode_code(cue);n=len(ro.col_to_tok);idx=torch.nonzero(d,as_tuple=False).flatten()
    require(idx.numel() and n>0 and ro.learning_enabled,'real native writer enabled and nonempty onset code')
    ro.shield._ensure(ro.w_swr_dend_out,n)
    logits=ro._sparse_logits(d,ro.w_swr_dend_out,n)*float(ro.apical_replay_gain);err=-torch.softmax(logits,dim=0);err[ro.tok_to_col[target]]+=1
    atten=ro.shield._attenuation(ro.shield.u_slow.index_select(0,idx));unit_step=float((d[idx]*atten).norm()*err.norm())*.85
    f=MATCH_DOSE/max(unit_step,1e-30);limit=float(ro.apical_replay_gain)*.85*f*float(d[idx].square().sum())*float(err.abs().max())
    if not math.isfinite(f)or not 0<f<=1 or not math.isfinite(limit)or limit>.5+1e-8:
        emit(dict(stage='replay_refused',step=step,source=s.source_id,row=row,mode=mode,reason='matched_dose_or_native_trust_infeasible',candidate_f_mod=f if math.isfinite(f)else None,candidate_trust=limit if math.isfinite(limit)else None))
        raise DoseRefused('matched dose or native trust infeasible')
    before=ro.w_swr_dend_out[:,:n].clone();before_sha=digest(ro.w_swr_dend_out);inactive_sha=digest(ro.w_swr_dend_out[:,n:]);shield_before=digest(ro.shield.u_slow);base_sha=digest(ro.w_dend_out);core_sha=digest(ro.w_core_dend_out)
    stats=ro.imprint_apical_replay([cue],[target],f_mod=f)
    delta=ro.w_swr_dend_out[:,:n]-before;dose=float(delta.norm());nrows=int(torch.count_nonzero(torch.any(delta!=0,dim=1)))
    ok=stats['apical_replay_updates']==1 and stats['apical_replay_skipped']==0 and nrows==stats['apical_replay_rows']==idx.numel()and abs(dose-MATCH_DOSE)<=TOL
    require(digest(ro.w_dend_out)==base_sha and digest(ro.w_core_dend_out)==core_sha and digest(ro.w_swr_dend_out[:,n:])==inactive_sha and ro.episode_trace_status(row)=='unique' and tuple(ro.episode_trace(row))==trace,'actual isolated SWR-only writer trace unchanged')
    emit(dict(stage='replay_step',step=step,source=s.source_id,source_sha=s.digest,source_key=repr(k),row=row,mode=mode,actual_trace=list(trace),target_from_live_trace=target,base=receipt(base),cue=receipt(cue),code=receipt(d),f_mod=f,actual_W_delta=dose,actual_rows=nrows,actual_writer=stats,matched=ok,W_before=before_sha,W_after=digest(ro.w_swr_dend_out),W_active_before=digest(before),W_active_after=digest(ro.w_swr_dend_out[:,:n]),changed_indices=idx.tolist(),before_rows=receipt(before[idx]),after_rows=receipt(ro.w_swr_dend_out[idx,:n]),inactive_sha=inactive_sha,base_W_sha=base_sha,core_W_sha=core_sha,shield_before=shield_before,shield_after=digest(ro.shield.u_slow)))
    if not ok:raise DoseRefused('actual native writer underfill or dose mismatch')
    return dose
class ReplayBeforeImage:
    """Only native writer's mutable fields copied; full owner digest verified by runner."""
    def __init__(self,ro):
        self.ro=ro;require(ro.shield is ro._regulators.shield,'live shield alias')
        self.w=ro.w_swr_dend_out.detach().clone();self.shield=copy.deepcopy(vars(ro.shield));self.rows=ro.last_sparse_rows.clone()
    def restore(self):
        r=self.ro;require(r.shield is r._regulators.shield and r.w_swr_dend_out.shape==self.w.shape,'same owner and SWR capacity')
        with torch.no_grad():r.w_swr_dend_out.copy_(self.w)
        vars(r.shield).clear();vars(r.shield).update(copy.deepcopy(self.shield));r.last_sparse_rows=self.rows.clone()
        require(torch.equal(r.w_swr_dend_out,self.w),'exact SWR before image')

@contextlib.contextmanager
def hook(obj,name,fn):
    had=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        require(vars(obj).get(name)is fn,'foreign source hook')
        if had:setattr(obj,name,old)
        else:delattr(obj,name)

class OnsetScope:
    def __init__(self,core,gate,provenance,s,mode,emit):
        self.core=core;self.ro=core.dendritic_plateau_readout;self.gate=gate;self.prov=provenance;self.s=s;self.mode=mode;self.emit=emit;self.pending=None;self.score_pending=None;self.context_pending=None
    @contextlib.contextmanager
    def scope(self):
        core=self.core;ro=self.ro;old_cue=core._language_apical_cue;old_code=ro.apical_episode_code;old_logits=ro.apical_logits;old_context=core._language_score_context
        @functools.wraps(old_cue)
        def cue(ctx,pos):
            original=old_cue(ctx,pos)
            if pos!=0:
                self.emit(dict(stage='native_continuation_cue',source=self.s.source_id,pos=int(pos),available=original is not None,cue_sha=None if original is None else digest(original),modified=False))
                return original
            row=self.prov.valid()
            if original is None or row is None or not self.prov.active_token or ctx.get('pole_idx')!=row or ctx.get('trace_status')!='unique':
                self.emit(dict(stage='onset_refused',source=self.s.source_id,pos=0,mode=self.mode,reason='no_exact_witnessed_unique_actual_onset',row=row,ctx_row=ctx.get('pole_idx'),actual_available=original is not None))
                return original
            try:k,trace,base=live_authority(ro,self.gate,self.s,row)
            except RuntimeError as err:
                self.emit(dict(stage='onset_refused',source=self.s.source_id,pos=0,mode=self.mode,reason=str(err),row=row,ctx_row=ctx.get('pole_idx'),actual_available=True));return original
            if tuple(ctx.get('trace')or())!=trace or not torch.equal(original,base):
                self.emit(dict(stage='onset_refused',source=self.s.source_id,pos=0,mode=self.mode,reason='actual_native_ctx_or_row_mismatch',row=row,ctx_row=ctx.get('pole_idx'),actual_available=True));return original
            require(self.pending is None and self.score_pending is None and self.context_pending is None,'one actual onset code consumption')
            y=original if self.mode=='native' else source_cue(self.s.raw,base,self.mode);self.pending=(row,digest(y))
            self.emit(dict(stage='onset_cue',source=self.s.source_id,source_sha=self.s.digest,source_key=repr(k),row=row,pos=0,mode=self.mode,actual_ctx_status=ctx['trace_status'],base=receipt(base),cue=receipt(y),target_input=False))
            return y
        @functools.wraps(old_code)
        def code(x,*a,**kw):
            y=old_code(x,*a,**kw)
            if self.pending is not None:
                row,sh=self.pending;require(self.prov.active_token and self.prov.valid()==row and digest(x)==sh,'actual native onset cue consumed')
                self.emit(dict(stage='onset_code',source=self.s.source_id,row=row,cue_sha=sh,code=receipt(y)))
                self.pending=None;self.score_pending=(row,digest(y))
            return y
        @functools.wraps(old_logits)
        def logits(d,*a,**kw):
            y=old_logits(d,*a,**kw)
            if self.score_pending is not None:
                row,sh=self.score_pending;require(digest(d)==sh and self.prov.active_token and self.prov.valid()==row,'actual native apical score consumed code')
                self.emit(dict(stage='onset_native_logits',source=self.s.source_id,row=row,code_sha=sh,gate=float(kw.get('gate',a[0]if a else 1.0)),tokens=list(ro.col_to_tok),scores=None if y is None else receipt(y)))
                self.score_pending=None
                if y is not None:self.context_pending=(row,digest(y.detach().float()))
            return y
        @functools.wraps(old_context)
        def ctx(tokens,scores,q,*a,**kw):
            y=old_context(tokens,scores,q,*a,**kw)
            if self.context_pending is not None and isinstance(scores,torch.Tensor)and list(tokens)==list(ro.col_to_tok)and digest(scores.detach().float())==self.context_pending[1]:
                row,sh=self.context_pending;require(self.prov.active_token and self.prov.valid()==row,'actual native apical score context')
                self.emit(dict(stage='onset_native_score_context',source=self.s.source_id,row=row,score_sha=sh,context=receipt(y)));self.context_pending=None
            return y
        with contextlib.ExitStack()as stack:
            for obj,name,fn in ((core,'_language_apical_cue',cue),(ro,'apical_episode_code',code),(ro,'apical_logits',logits),(core,'_language_score_context',ctx)):stack.enter_context(hook(obj,name,fn))
            yield self
        require(self.pending is None and self.score_pending is None and self.context_pending is None,'no unconsumed actual onset cue/code/score context')
