"""Opt-in source-only teacher→free residual credit. No target IDs in geometry.
Uses ordinary native rank-one W writer; physical read, logits, credit unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import ast,base64,contextlib,hashlib,inspect,math,threading,types,textwrap
from pathlib import Path
import numpy as np
import torch
from typed_geometry import require,sha,canon
from compact_v7 import DirectionV7
from crossed_v7 import Source,pair_group,source_family,parse
from position_writer_guard import SOURCE_SHA,RUNTIME

def vec(x):
    return x.detach().cpu().contiguous().numpy().astype('<f4',copy=False).tobytes()
def h(x):return sha(vec(x))
def enc(b):return base64.b64encode(b).decode()
def unit(x):
    n=np.linalg.norm(x);return x/n if n>1e-10 else None
def digest_ok(s):return isinstance(s,str)and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def _float(b,d):
    require(type(b)is bytes and len(b)==4*d,'exact actual float32 read bytes')
    x=np.frombuffer(b,dtype='<f4').astype(np.float64);require(np.isfinite(x).all(),'finite actual read');return x
@dataclass(frozen=True)
class Join:
    """Only source/raw and witnessed read chronology; no score or teacher target in fit."""
    source:Source;position:int;teacher_read:bytes;free_read:bytes;teacher_receipt:str;free_receipt:str
    def validate(self,d):
        require(type(self.source)is Source and self.source.split in ('fit','cal')and parse(self.source.raw)is not None,'train-only literal source')
        require(type(self.position)is int and self.position==0,'same observed empty-prefix first physical phase')
        require(digest_ok(self.teacher_receipt)and digest_ok(self.free_receipt),'actual source-join provenance')
        t,f=_float(self.teacher_read,d),_float(self.free_read,d)
        require(unit(t)is not None and unit(f)is not None,'nonzero eventful teacher/free read')
        return unit(t),unit(f)
@dataclass(frozen=True)
class Proposed:
    status:str;candidate:np.ndarray;sham:np.ndarray;shared:np.ndarray;angle:float;details:dict

def tangent_rotation(read,guide,angle,protected=None,decoder_axis=None):
    """Fixed-angle rotation in unprotected native read space, exact old projections
    mathematically. Finite float32 updates separately checked; no target columns.
    """
    x=np.asarray(read,dtype=np.float64);g=np.asarray(guide,dtype=np.float64)
    require(x.ndim==1 and x.shape==g.shape and np.isfinite(x).all()and np.isfinite(g).all(),'finite paired native read')
    require(0<=angle<=.25,'bounded residual angle')
    # Preserve old read subspace and decoder-axis projection. QR via SVD removes duplicates.
    cols=[]
    if protected is not None:
        p=np.asarray(protected,dtype=np.float64);require(p.ndim==2 and p.shape[0]==len(x)and p.shape[1]<=64 and np.isfinite(p).all(),'bounded independent protected read span')
        if p.size:cols.append(p)
    if decoder_axis is not None:
        a=np.asarray(decoder_axis,dtype=np.float64);require(a.shape==x.shape and np.isfinite(a).all(),'actual decoder axis')
        if np.linalg.norm(a)>1e-10:cols.append(a[:,None])
    Q=np.zeros((len(x),0))
    if cols:
        U,s,_=np.linalg.svd(np.concatenate(cols,axis=1),full_matrices=False)
        Q=U[:,s>max(1e-8,1e-7*float(s[0]))]
    project=lambda v:Q@(Q.T@v)
    frozen=project(x);u=x-frozen;n=np.linalg.norm(u)
    if n<=max(1e-8,1e-4*np.linalg.norm(x)):return x.copy(),False,dict(reason='guard_span_exhausted',rank=Q.shape[1])
    v=u/n;r=g-project(g);r-=v*(v@r);m=np.linalg.norm(r)
    if m<=1e-8:return x.copy(),False,dict(reason='source_residual_degenerate',rank=Q.shape[1])
    y=frozen+n*(math.cos(angle)*v+math.sin(angle)*r/m)
    require(abs(np.linalg.norm(y)-np.linalg.norm(x))<=1e-9*max(1.,np.linalg.norm(x)) and np.linalg.norm(project(y-x))<1e-8*max(1.,np.linalg.norm(x)),'protected subspace and norm invariant')
    return y,True,dict(rank=Q.shape[1],residual_norm=float(n),tangent_norm=float(m),global_angle=float(np.arccos(np.clip(x@y/max(1e-20,np.linalg.norm(x)*np.linalg.norm(y)),-1.,1.))),guard_delta=float(np.linalg.norm(project(y-x))))
class ResidualModel:
    """Fit native teacher→free contrast from source-disjoint actual FIT/CAL.
    No teacher score/ID/response fields enter this component.
    """
    def __init__(self,srcs,*,seed=0,angle=.15,ridge=.2,dim=516):
        require(0<angle<=.25 and 0<ridge<=10 and type(dim)is int and dim>=8,'bounded source residual')
        self.model=DirectionV7(enabled=True,seed=seed);r=self.model.enroll(tuple(srcs));require(r['qualified'],'independent V7 model')
        self.sources={s.source_id:s for s in srcs};self.angle=angle;self.ridge=ridge;self.dim=dim;self.seed=seed;self.fit_sha=None;self.qualified=False
        self.maps=None;self.report=None
    def direction(self,s):
        d=self.model.direction(s.raw)
        return None if d.direction is None else d.direction.astype(np.float64)
    def fit(self,joined):
        require(self.maps is None,'single frozen FIT/CAL qualification')
        rows={'fit':[],'cal':[]};seen=set()
        for j in joined:
            s=j.source;require(s.source_id in self.sources and self.sources[s.source_id]==s and s.source_id not in seen,'exact unique enrolled training source')
            seen.add(s.source_id);t,f=j.validate(self.dim);z=self.direction(s);require(z is not None,'qualified literal source direction')
            rows[s.split].append((s,t,f,z,j))
        for rs in rows.values():rs.sort(key=lambda r:r[0].source_id)
        split_groups={k:{pair_group(x[0].raw)for x in r}for k,r in rows.items()}
        reasons=[]
        if any(len(r)<8 or len(split_groups[k])<2 for k,r in rows.items()):reasons.append('insufficient_independent_eventful_sources')
        if split_groups['fit']&split_groups['cal']:reasons.append('shared_literal_ref_pair_groups')
        if reasons:
            self.report=dict(qualified=False,reasons=reasons,rows={k:len(v)for k,v in rows.items()});self.fit_sha=sha(canon(self.report));self.maps=();return self.report
        fit,cal=rows['fit'],rows['cal'];z=np.stack([r[3]for r in fit]);Y=np.stack([r[2]-r[1]for r in fit]);xm=z.mean(0);ym=Y.mean(0)
        # Exact source-group derangement: match each group cycle to other groups,
        # no response or read values influence the permutation.
        groups=sorted(split_groups['fit']);by={g:[i for i,r in enumerate(fit)if pair_group(r[0].raw)==g]for g in groups}
        # Predictable balance selection from eventful source joins only, sorted source ID
        # before any read/score comparison. All unused FIT evidence reported, never held.
        dropped_fit=[]
        if len({len(v)for v in by.values()})!=1:
            n=min(map(len,by.values()))
            if n<4:
                self.report=dict(qualified=False,reasons=['unbalanced_source_group_insufficient'],rows={k:len(v)for k,v in rows.items()});self.fit_sha=sha(canon(self.report));self.maps=();return self.report
            keep=sorted(i for v in by.values()for i in v[:n]);dropped_fit=[fit[i][0].source_id for i in range(len(fit))if i not in keep]
            fit=[fit[i]for i in keep];z=np.stack([r[3]for r in fit]);Y=np.stack([r[2]-r[1]for r in fit]);xm=z.mean(0);ym=Y.mean(0)
            by={g:[i for i,r in enumerate(fit)if pair_group(r[0].raw)==g]for g in groups}
        perm=np.empty(len(fit),int)
        for g,nxt in zip(groups,groups[1:]+groups[:1]):
            for a,b in zip(by[g],by[nxt]):perm[a]=b
        require(set(perm)==set(range(len(fit)))and all(pair_group(fit[i][0].raw)!=pair_group(fit[j][0].raw)for i,j in enumerate(perm)),'exact source-group derangement')
        C=z-xm
        fitmap=lambda P:np.linalg.solve(P.T@P+self.ridge*np.eye(P.shape[1]),P.T@(Y-ym))
        normal=fitmap(C);sham=fitmap(C[perm]);self.maps=(xm,ym,normal,sham)
        diagnostics=[]
        for s,t,f,q,j in cal:
            guides=(ym+(q-xm)@normal,ym+(q-xm)@sham,ym)
            rr=[tangent_rotation(t,g,self.angle)for g in guides]
            gains=[float(v@f-t@f)for v,_,_ in rr]
            ok=all(p[1]for p in rr)
            diagnostics.append(dict(source=s.source_id,group=pair_group(s.raw),teacher_receipt=j.teacher_receipt,free_receipt=j.free_receipt,
                pre_cos=float(t@f),gains=gains,eligible=ok,teacher_read_sha=sha(j.teacher_read),free_read_sha=sha(j.free_read),source_sha=s.digest))
        # Gate on actual CAL not teacher accuracy. Candidate must improve absolute
        # and against both equal-angle controls independently on EVERY ref group.
        gates={}
        for g in sorted(split_groups['cal']):
            rr=[r for r in diagnostics if tuple(r['group'])==g]
            a=np.asarray([r['gains']for r in rr]);gates[str(g)]=dict(n=len(rr),candidate_gain=float(np.median(a[:,0])),
                vs_deranged=float(np.median(a[:,0]-a[:,1])),vs_shared=float(np.median(a[:,0]-a[:,2])),
                passed=len(rr)>=4 and all(r['eligible']for r in rr)and float(np.median(a[:,0]))>=.01 and
                       float(np.median(a[:,0]-a[:,1]))>=.005 and float(np.median(a[:,0]-a[:,2]))>=.005)
        self.qualified=bool(gates and all(r['passed']for r in gates.values()))
        self.report=dict(qualified=self.qualified,reasons=[]if self.qualified else['CAL_no_independent_teacher_free_gain_over_controls'],
          rows={k:len(v)for k,v in rows.items()},fit_sources=[dict(source=r[0].source_id,source_sha=r[0].digest,
                teacher_receipt=r[4].teacher_receipt,free_receipt=r[4].free_receipt,teacher_read_sha=sha(r[4].teacher_read),free_read_sha=sha(r[4].free_read))for r in fit],
          derangement=[(fit[i][0].source_id,fit[j][0].source_id)for i,j in enumerate(perm)],fit_balance_dropped_sources=dropped_fit,calibration=diagnostics,groups=gates,
          coefficients={'mean_code':enc(np.asarray(xm,dtype='<f8').tobytes()),'mean_residual':enc(np.asarray(ym,dtype='<f8').tobytes()),
                        'candidate':enc(np.asarray(normal,dtype='<f8').tobytes()),'deranged':enc(np.asarray(sham,dtype='<f8').tobytes()),
                        'shape':list(normal.shape),'bytes':sum(x.nbytes for x in self.maps)},angle=self.angle,ridge=self.ridge)
        self.fit_sha=sha(canon(self.report));return self.report
    def propose(self,s,position,read,protected=None,axis=None):
        x=np.asarray(read,dtype=np.float64);ret=lambda st:Proposed(st,x.copy(),x.copy(),x.copy(),0.,{})
        if not self.qualified:return ret('unqualified_CAL_stock')
        if position!=0:return ret('no_same_history_support_stock')
        if s.source_id not in self.sources or s!=self.sources[s.source_id]:return ret('unknown_or_eval_source_stock')
        q=self.direction(s)
        if q is None:return ret('unqualified_literal_source_stock')
        xm,ym,w,sham=self.maps;g=(ym+(q-xm)@w,ym+(q-xm)@sham,ym)
        rr=[tangent_rotation(x,z,self.angle,protected,axis)for z in g]
        if not all(r[1]for r in rr):return ret('candidate_or_control_degenerate_stock')
        # Both candidate and source-deranged controls share the SAME realized global angle,
        # norm, protected span (including decoder axis). Shared is diagnostic.
        require(max(r[2]['global_angle']for r in rr)-min(r[2]['global_angle']for r in rr)<1e-8,'equal realized angular budget')
        return Proposed('qualified_source_residual',rr[0][0],rr[1][0],rr[2][0],rr[0][2]['global_angle'],dict(geometry_receipt=self.model.direction(s.raw).digest,fit_sha=self.fit_sha,guards=[r[2]for r in rr]))

def exact_sgd_expected(weights,read,error,gain):
    """Tile reconstruction of expected rounded native delta, no full W clone.
    The actual native call executes separately; post hash MUST equal expectation.
    """
    require(weights.ndim==2 and weights.device.type=='cpu'and weights.dtype==torch.float32 and read.shape==(weights.shape[0],)and error.shape==(weights.shape[1],),'native CPU projector shape')
    rows=max(1,(4<<20)//(weights.element_size()*weights.size(1)));before=hashlib.sha256();after=hashlib.sha256();delta=hashlib.sha256();applied=[]
    for i in range(0,len(weights),rows):
        old=weights[i:i+rows].detach()
        before.update(vec(old));new=old.clone().add_(torch.outer(read[i:i+len(old)].to(old),error.to(old)),alpha=gain)
        after.update(vec(new));d=old-new;delta.update(vec(new-old));applied.append(d.norm())
    return dict(before=before.hexdigest(),expected_after=after.hexdigest(),rounded_delta_sha=delta.hexdigest(),rounded_norm=float(torch.stack(applied).norm()))

def compile_actual_writer(scope):
    from ziwago.cortex.spiking_language import SpikingLanguageLoop
    from ziwago.organism.trainer_handoff import runtime_source_sha256
    require(runtime_source_sha256()==RUNTIME,'exact native runtime')
    f=SpikingLanguageLoop._learn_token;s=textwrap.dedent(inspect.getsource(f))
    require(sha(s.encode())==SOURCE_SHA and s.count('_update_projector(')==1,'pinned native _learn_token single writer call')
    ns=dict(f.__globals__);original=ns['_update_projector'];ns['_update_projector']=scope.writer
    exec(compile(s,'<exact V12 isolated native teacher writer>','exec'),ns)
    require(ast.dump(ast.parse(s),include_attributes=False)==ast.dump(ast.parse(textwrap.dedent(inspect.getsource(f))),include_attributes=False),'unchanged native source AST')
    return ns[f.__name__],original,sha(s.encode())

class AcquisitionScope:
    """Single exact native training owner, source binding and teacher object.
    Compatible with next_native.acquired_position_runner.train.
    """
    MODES=('stock_observe','stock_matched','source_residual','source_deranged')
    def __init__(self,loop,mode,lesson_sources,*,model=None,cap=None,protected=None):
        require(mode in self.MODES and lesson_sources,'explicit source inventory')
        require((mode=='stock_observe'and cap is None)or(mode!='stock_observe'and type(cap)in(int,float)and 1e-4<=cap<=.05),'explicit matched native dose')
        require(mode not in ('source_residual','source_deranged')or type(model)is ResidualModel,'qualified-or-refusing fitted source model')
        self.loop=loop;self.mode=mode;self.lesson_sources=dict(lesson_sources);self.model=model;self.cap=cap;self.protected=protected
        self.active=False;self.current=None;self.source=None;self.rows=[];self.thread=None;self.patched_sha=None
    def _own(self):require(self.active and self.thread==threading.get_ident(),'active native writer scope thread')
    def prepared(self,s,actual_ids):
        self._own();require(self.current is None and type(s)is Source and s.split in ('fit','cal'),'native exact prepared train-only source')
        require(s in self.lesson_sources.values()and type(actual_ids)is tuple and actual_ids,'actual prepared source BPE')
        self.source=(s,actual_ids)
    def __enter__(self):
        from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit
        require(not self.active and '_learn_token'not in vars(self.loop)and getattr(self.loop._learn_token,'__func__',None)is SpikingLanguageLoop._learn_token,'untouched native owner')
        require_quiescent_prediction_credit(self.loop,'V12 source candidate install')
        fn,self.original,self.patched_sha=compile_actual_writer(self)
        self.active=True;self.thread=threading.get_ident()
        def bind(loop,out,target,ids,task_modulation,modulators,**kw):
            self._own();c=self.current
            require(c is not None and loop is self.loop and c['out']is out and c['target']==target and c['entered']is False,'actual native teacher object')
            c['entered']=True
            co=kw.get('coincidence');pred=kw.get('predicted')
            scores=co[1]if co is not None else pred
            if scores is not None:
                require(isinstance(scores,torch.Tensor)and scores.shape==(len(loop.token_ids),)and torch.isfinite(scores).all(),'actual validated prediction')
                c['scores']=scores.detach()
            return fn(loop,out,target,ids,task_modulation,modulators,**kw)
        self.loop._learn_token=types.MethodType(bind,self.loop);self.bound=self.loop._learn_token;return self
    def __exit__(self,etype,exc,tb):
        self._own();require(self.loop._learn_token is self.bound,'foreign writer mutation')
        delattr(self.loop,'_learn_token');self.active=False;self.thread=None;self.source=None;self.current=None
        return False
    @contextlib.contextmanager
    def teacher(self,out,target,position,lesson_id,mod):
        self._own();s=self.lesson_sources.get(lesson_id);require(self.current is None and self.source is not None and self.source[0]==s,'actual source and lesson join')
        require(type(position)is int and type(target)is int and getattr(out,'language_onset',None)==(position==0),'actual teacher chronology')
        frames=tuple(getattr(out,'zone_event_frames',()));ticks=tuple(f.tick_id for f in frames)
        require(ticks and all(type(t)is int for t in ticks)and all(b>a for a,b in zip(ticks,ticks[1:])),'actual physical teacher frames')
        self.current=dict(out=out,target=target,position=position,lesson=lesson_id,source=s,bpe_sha=sha(canon(self.source[1])),
            ticks=ticks,phase=dict(onset=bool(out.language_onset),position=position,active=[list(f.active_zone_ids)for f in frames]),
            entered=False,writer=False,result=False,scores=None,before=h(self.loop.w_projector),updates=self.loop.total_updates)
        try:
            yield self
            require(self.current['result'],'actual native teacher result missing')
        finally:self.current=None
    def writer(self,weights,read,error,gain,**kw):
        self._own();c=self.current
        require(c is not None and c['entered']and not c['writer']and weights is self.loop.w_projector,'actual one native W writer call')
        c['writer']=True;s=c['source'];scores=c['scores']
        require(scores is not None and scores.dtype==read.dtype==error.dtype==torch.float32 and torch.isfinite(read).all()and torch.isfinite(error).all(),'actual teacher prediction/read/error')
        ix=self.loop.token_to_col[c['target']];expect=-torch.softmax(scores,dim=0);expect[ix]+=1.
        require(torch.equal(error,expect.to(error)),'ordinary actual teacher score→error identity')
        raw_read=read.detach();raw_gain=float(gain);support=kw.get('optimizer','sgd')=='sgd'and float(kw.get('weight_decay',0.))==0. and weights.device.type=='cpu'
        p=None;direction=raw_read;applied_gain=raw_gain
        if self.mode!='stock_observe'and support:
            if self.mode in ('source_residual','source_deranged'):
                axis=getattr(self.loop,'decoder_axis',None)
                p=self.model.propose(s,c['position'],raw_read.cpu().numpy(),self.protected,None if axis is None else axis.detach().cpu().numpy())
                if p.status=='qualified_source_residual':direction=torch.from_numpy((p.candidate if self.mode=='source_residual'else p.sham).astype(np.float32)).to(raw_read)
            require(abs(float(direction.double().norm())-float(raw_read.double().norm()))<=1e-6*max(1.,float(raw_read.double().norm())),'matched actual write read norm')
            raw_dose=raw_gain*float(raw_read.double().norm())*float(error.double().norm())
            applied_gain=min(raw_gain,self.cap/max(1e-30,float(direction.double().norm())*float(error.double().norm())))
        else:raw_dose=raw_gain*float(raw_read.double().norm())*float(error.double().norm())
        predicted=exact_sgd_expected(weights,direction,error,applied_gain)if support else None
        a,b=self.original(weights,direction,error,applied_gain,**kw)
        after=h(weights)
        if predicted:
            require(predicted['before']==c['before'] and predicted['expected_after']==after and abs(predicted['rounded_norm']-float(b))<=2e-6,'actual native W exact rounded tile reconstruction')
        c['receipt']=dict(source=s.source_id,source_sha=s.digest,source_split=s.split,source_group=pair_group(s.raw),bpe_sha=c['bpe_sha'],position=c['position'],actual_phase=c['phase'],ticks=c['ticks'],
              teacher_read_b64=enc(vec(raw_read)),teacher_read_sha=h(raw_read),write_read_b64=enc(vec(direction)),write_read_sha=h(direction),
              scores_b64=enc(vec(scores)),scores_sha=h(scores),error_sha=h(error),teacher_target=c['target'],target_col=ix,target_score=float(scores[ix]),top_score=float(scores.max()),
              target_rank=int((scores>scores[ix]).sum())+1,teacher_error=float(error[ix]),score_count=len(scores),
              raw_gain=raw_gain,actual_gain=applied_gain,raw_dose=raw_dose,requested_norm=float(a),actual_delta_norm=float(b),actual_after=after,
              delta_certificate=predicted,optimizer_supported=support,cap=self.cap,
              candidate_status='passive_exact_stock'if self.mode=='stock_observe'else'unsupported_optimizer_stock'if not support else 'norm_matched_stock'if p is None else p.status,
              source_details={}if p is None else p.details,actual_angle=0. if p is None else p.angle,raw_sufficient=None if self.cap is None else raw_dose>=self.cap)
        return a,b
    def result(self,r):
        self._own();c=self.current;require(c is not None and not c['result'],'actual teacher result once')
        scored=r.get('loss_status')=='scored';require(bool(r.get('updated'))==scored and self.loop.total_updates-c['updates']==int(scored),'actual native update accounting')
        if scored:
            require(c['writer']and abs(float(r['readout_applied_delta_norm'])-c['receipt']['actual_delta_norm'])<2e-6,'actual native applied W norm')
            rec=c['receipt']
        else:
            require(not c['writer']and h(self.loop.w_projector)==c['before'],'eventless no writer allowed')
            rec=dict(source=c['source'].source_id,source_sha=c['source'].digest,source_split=c['source'].split,source_group=pair_group(c['source'].raw),bpe_sha=c['bpe_sha'],position=c['position'],actual_phase=c['phase'],ticks=c['ticks'],teacher_target=c['target'],actual_delta_norm=0.,candidate_status='eventless_stock')
        rec.update(lesson_id=c['lesson'],scored=scored,loss_status=r.get('loss_status'),w_before=c['before'],w_after=h(self.loop.w_projector),w_applied=float(r.get('readout_applied_delta_norm',0.)),
                   temporal_applied=float(r.get('temporal_encoder_applied_delta_norm',0.)),mesh_applied=float(r.get('mesh_update_norm',0.)))
        rec['receipt_sha']=sha(canon(rec));c['result']=True;self.rows.append(rec)
