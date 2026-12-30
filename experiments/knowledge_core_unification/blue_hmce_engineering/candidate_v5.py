"""Opt-in V5 crossed-source candidate. No runtime hook, no native efficacy claim.

Contextual geometry is a pre-CA3 query proposal, V3 is a separate write-direction
proposal. Snapshot is audit only; reconstruct acknowledged observations to use.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import base64,copy,math
from collections import defaultdict
import numpy as np
from typed_geometry import Layout,Observation,canon,sha,require,unit,immutable,vector_sha
from context_chart import ContextChartAtlas
from typed_credit_basis import TypedCreditBasis,NativeReadWitness
from crossed_panel import Source,parse,observations,factors

@dataclass(frozen=True)
class CandidateConfig:
    enabled:bool=False
    allow_shared_fallback:bool=False
    enable_credit:bool=False
    seed:int=0
    angle:float=.25
    total_coefficients:int=2048
    shared_fraction:float=.5
    max_routes:int=4
    min_fit_groups:int=2 # independent literal ref-pair families per route/window, stricter than V2 source count
    min_cal_groups:int=2
    credit_max_bytes:int=4*1024*1024
    max_sources:int=2048
    layout:Layout=Layout()
    def __post_init__(self):
        require(type(self.enabled)is bool and type(self.allow_shared_fallback)is bool and type(self.enable_credit)is bool,
                'explicit opt-in booleans')
        require(type(self.seed)is int and 0<=self.seed<2**32 and type(self.angle)in (float,int)and 0<=self.angle<=math.pi/3,
                'bounded seed and angle')
        require(type(self.credit_max_bytes)is int and 0<=self.credit_max_bytes<=64*1024*1024,'credit budget')
        require(type(self.max_sources)is int and 4<=self.max_sources<=65536,'source ledger bound')
        require(type(self.min_fit_groups)is int and self.min_fit_groups>=2 and type(self.min_cal_groups)is int and self.min_cal_groups>=2,
                'independent identity-family support')
    @property
    def digest(self):return sha(canon(asdict(self)))

class SituationChart(ContextChartAtlas):
    @staticmethod
    def route(obs):
        require(type(obs)is Observation,'exact source observation')
        f=parse(obs.raw)
        require(f is not None,'unwitnessed crossed source')
        return sha(canon(['V5.literal-situation.v1',f.situation.text(obs.raw)]))

@dataclass(frozen=True)
class TransportReceipt:
    vector_bytes:bytes
    base_sha:str
    raw_sha:str
    source_status:str
    mode:str
    actual_chart:str
    chart_sha:str|None
    config_sha:str
    model_sha:str|None
    angle:float
    norm:float
    typed_sha:str|None
    bound_sha:str|None
    participant_receipts:tuple[str,...]
    anchor_sha:tuple[str,...]
    used_coefficient_bytes:int
    digest:str
    @property
    def vector(self):return np.frombuffer(self.vector_bytes,dtype='<f4')

@dataclass(frozen=True)
class CandidateCreditReceipt:
    direction_bytes:bytes
    status:str
    factor:str
    mode:str
    config_sha:str
    model_sha:str|None
    source_sha:str
    credit_sha:str|None
    actual_norm:float
    v3_receipt:tuple
    digest:str
    @property
    def direction(self):return np.frombuffer(self.direction_bytes,dtype='<f4')

def _arr(a):
    x=np.asarray(a,dtype='<f8');b=x.tobytes()
    return dict(shape=list(x.shape),dtype='<f8',sha256=sha(b),b64=base64.b64encode(b).decode())

class CrossedCandidateV5:
    def __init__(self,config=CandidateConfig()):
        require(type(config)is CandidateConfig,'exact candidate config')
        self.config=config
        self._chart=SituationChart(seed=config.seed,layout=config.layout,total_coefficients=config.total_coefficients,
                                   shared_fraction=config.shared_fraction,max_routes=config.max_routes,
                                   min_fit_groups=config.min_fit_groups,min_cal_groups=config.min_cal_groups,
                                   max_sources=config.max_sources,angle=config.angle,unknown_policy='abstain')
        self._ledger={} # source -> exact raw, revision, split, literal pair group, literal route, window
        self._history_raw={} # forever deny duplicate raw under a different source
        self._ref_split={} # lifetime split assignment, cannot leak via revocation or regrouping
        self._source_history={} # lifetime ID -> revision, split, group; revoked records cannot impersonate new
        self._credit=None
        self._window=-1
        self._model_sha=None
        # Both semantic grammatical-role paths are fixed and independent of requested answer.
        # Apply blockwise orthogonal signed permutations; individual stable anchor bytes untouched.
        g=np.random.default_rng(np.random.SeedSequence([config.seed,53933]))
        self._bindings=[]
        for _ in range(2):
            indices=[];signs=[]
            for sl in config.layout.slices().values():
                indices.extend((np.arange(sl.start,sl.stop)[g.permutation(sl.stop-sl.start)]).tolist())
                signs.extend(np.where(g.random(sl.stop-sl.start)<.5,-1.,1.).tolist())
            self._bindings.append((np.asarray(indices,dtype=np.int64),np.asarray(signs,dtype=np.float64)))
        self._sham_perm=g.permutation(64);self._sham_sign=np.where(g.random(64)<.5,-1.,1.)
    def _group(self,raw):
        return next(f.value(raw)for f in factors(raw)if f.name=='identity_set')
    def observe_window(self,rows,window,*,revoke=()):
        """Atomic bounded update. A window is independent source evidence, not extra votes."""
        require(type(window)is int and window>self._window,'strictly increasing source window')
        rows=tuple(rows);revoke=tuple(revoke)
        require(len(rows)<=self.config.max_sources and len(revoke)<=self.config.max_sources and (rows or revoke),'bounded nonempty window')
        chart=copy.deepcopy(self._chart);ledger=dict(self._ledger);history=dict(self._history_raw);ref_split=dict(self._ref_split);source_history=dict(self._source_history)
        support=defaultdict(lambda:{'fit':set(),'cal':set()})
        seen=set()
        for src in rows:
            require(type(src)is Source and src.split in ('fit','cal'),'only FIT/CAL exact Source')
            require(src.source_id not in seen and parse(src.raw)is not None,'duplicate source/window or unknown grammar');seen.add(src.source_id)
            obs=observations(src);group=self._group(src.raw);route=chart.route(obs[0]);digest=sha(src.raw)
            prev=source_history.get(src.source_id)
            if prev is not None:
                require(src.source_id in ledger and src.revision>prev[0] and src.split==prev[1] and group==prev[2],
                        'revision must replace live same-group evidence')
            require(digest not in history,'raw source bytes cannot earn a second evidence vote')
            require(len(history)<4*self.config.max_sources,'lifetime raw history bound')
            history[digest]=src.source_id
            for ref in group:
                require(ref not in ref_split or ref_split[ref]==src.split,'same literal identity cannot span FIT/CAL')
                ref_split[ref]=src.split
            source_history[src.source_id]=(src.revision,src.split,group)
            support[route][src.split].add(group)
            ledger[src.source_id]=(src.raw,src.revision,src.split,group,route,window)
            for o in obs:chart.observe(o,src.split,window)
        for route,s in support.items():
            require(len(s['fit'])>=self.config.min_fit_groups and len(s['cal'])>=self.config.min_cal_groups,
                    'every touched route needs independent FIT and CAL identity families')
        for sid,rev in revoke:
            require(sid in ledger and sid not in seen and ledger[sid][1]==rev,'exact active revision to revoke')
            chart.revoke(sid,rev,window);del ledger[sid]
        require(len(ledger)<=self.config.max_sources,'bounded live source ledger')
        chart.fit(window)
        self._chart=chart;self._ledger=ledger;self._history_raw=history;self._ref_split=ref_split;self._source_history=source_history
        self._window=window;self._credit=None # invalidate all old credit provenance, not silently carry through revised geometry
        self._freeze_digest()
        return self.summary()
    def _freeze_digest(self):
        self._model_sha=sha(canon({'configuration':self.config.digest,'chart':self._chart.summary()['model_sha'],
            'window':self._window,'sources':[(sid,sha(v[0]),*v[1:])for sid,v in sorted(self._ledger.items())],
            'history_raw_count':len(self._history_raw),'history_raw_sha':sha(canon(sorted(self._history_raw.items()))),
            'ref_split':sorted(self._ref_split.items()),'credit':None if self._credit is None else self._credit.summary()['fit_sha'],
            'binding':[(sha(i.astype('<i8').tobytes()),sha(s.astype('<f8').tobytes()))for i,s in self._bindings],
            'sham':[sha(self._sham_perm.astype('<i8').tobytes()),sha(self._sham_sign.astype('<f8').tobytes())]}))
    def _support_status(self,raw):
        if not self.config.enabled:return 'disabled',None,None
        if self._model_sha is None:return 'unfit_stock',None,None
        frame=parse(raw)
        if frame is None:return 'unknown_or_ambiguous_source',None,None
        obs=observations(Source('runtime-'+sha(raw)[:32],0,raw,'heldout',-1,(),'A'))
        route=self._chart.route(obs[0]);state=self._chart._route_state.get(route)
        if state is None:return 'unknown_context',None,None
        if state['quarantined']:return 'stale_context',None,None
        sid=self._history_raw.get(sha(raw))
        if sid is not None and (sid not in self._ledger or self._ledger[sid][0]!=raw):
            return 'revoked_or_superseded_source',None,None
        refs={p.identity.text(raw)for p in frame.participants}
        live_refs={r for v in self._ledger.values()for r in v[3]}
        if not refs<=live_refs:return 'unknown_identity',None,None
        groups={s:{v[3]for v in self._ledger.values()if v[2]==s and v[4]==route}for s in ('fit','cal')}
        if len(groups['fit'])<self.config.min_fit_groups or len(groups['cal'])<self.config.min_cal_groups:
            return 'insufficient_live_route_support',None,None
        model,selected,status,variant=self._chart.choose(obs[0],'contextual')
        if variant=='stock':return status,None,None
        if status!='qualified_context':
            if not self.config.allow_shared_fallback:return 'unqualified_context_stock',None,None
            # A shared fallback is explicit; CAL-qualified bridge count may be zero,
            # raw typed coordinates remain a separate structural candidate.
            status='known_context_shared_fallback'
        return status,obs,(model,selected)
    def _bound(self,obs,model):
        rec=tuple(model.encode(o,None,'adaptive')for o in obs)
        if not all(r.identity_known for r in rec):return None
        terms=[r.typed.astype(np.float64)[indices]*signs for r,(indices,signs)in zip(rec,self._bindings)]
        x=np.mean(terms,axis=0)
        anchor=tuple(vector_sha(r.typed[:self.config.layout.identity])for r in rec)
        return rec,x,anchor
    @staticmethod
    def _used_bytes(model,receipts):
        # Union of actual applied map matrices across the two participant receipts.
        return sum(int(W.nbytes)for dst,items in model._models['adaptive'].items()
                   for srcs,W,_ in items if any(set(srcs)<=set(r.block(dst).active_edges)for r in receipts))
    def transport(self,raw,base_query,mode='candidate'):
        require(type(raw)is bytes and len(raw)<=65536 and mode in ('candidate','norm_angle_sham','route_sham','stock'),'bounded raw bytes and known mode')
        q=np.asarray(base_query);require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact native float32[64]')
        base=q.tobytes();norm=float(np.linalg.norm(q.astype(np.float64)));status,obs,chosen=self._support_status(raw)
        selected='stock';chart_sha=None;typed_sha=None;bound_sha=None;participants=();anchors=();used=0;theta=0.;out=base
        if mode=='stock':status='stock_control'
        elif chosen is not None:
            model,selected=chosen
            bound=self._bound(obs,model)
            if bound is None:status='chart_identity_unsupported';selected='stock'
            else:
                rec,x,anchors=bound
                participants=tuple(r.digest for r in rec)
                typed_sha=sha(b''.join(r.typed_bytes for r in rec));bound_sha=vector_sha(x)
                chart_sha=model.summary()['model_sha']
                if norm<=1e-12 or self.config.angle==0:status='zero_base_or_angle';selected='stock'
                else:
                    u=q.astype(np.float64)/norm
                    tangent=x-float(x@u)*u
                    if np.linalg.norm(tangent)<=1e-10:status='zero_candidate_tangent';selected='stock'
                    else:
                        v=x
                        if mode=='norm_angle_sham':
                            v=x[self._sham_perm]*self._sham_sign
                        elif mode=='route_sham':
                            alt,alt_sel,alt_status,alt_var=self._chart.choose(obs[0],'route_sham')
                            if alt_status!='matched_capacity_wrong_route' or alt_var=='stock':
                                status='no_qualified_route_sham';selected='stock'
                            else:
                                b=self._bound(obs,alt)
                                if b is None:status='route_sham_identity_unsupported';selected='stock'
                                else:
                                    rec,v,anchors=b;selected=alt_sel;model=alt;chart_sha=model.summary()['model_sha']
                                    participants=tuple(r.digest for r in rec);typed_sha=sha(b''.join(r.typed_bytes for r in rec));bound_sha=vector_sha(v)
                                    status='matched_capacity_wrong_route'
                        if selected!='stock':
                            t=v-float(v@u)*u
                            if np.linalg.norm(t)<=1e-10:
                                # Never alter matched applicability: deterministic orthogonal sham fallback only.
                                if mode=='candidate':status='zero_candidate_tangent';selected='stock'
                                else:
                                    e=np.zeros(64);e[int(np.argmin(np.abs(u)))]=1.;t=e-float(e@u)*u
                                    status+=':sham_tangent_fallback'
                            if selected!='stock':
                                y=np.asarray(norm*(math.cos(self.config.angle)*u+math.sin(self.config.angle)*unit(t)),dtype='<f4')
                                d=y.astype(np.float64);theta=math.acos(float(np.clip((u@d)/np.linalg.norm(d),-1.,1.)))
                                require(abs(theta-self.config.angle)<=1e-6 and abs(np.linalg.norm(d)-norm)<=1e-6*max(1.,norm),'64D angle/norm drift')
                                out=y.tobytes();used=self._used_bytes(model,rec)
        actual=float(np.linalg.norm(np.frombuffer(out,dtype='<f4').astype(np.float64)))
        fields=dict(base_sha=sha(base),raw_sha=sha(raw),source_status=status,mode=mode,actual_chart=selected,
                    chart_sha=chart_sha,config_sha=self.config.digest,model_sha=self._model_sha,angle=theta,norm=actual,
                    typed_sha=typed_sha,bound_sha=bound_sha,participant_receipts=participants,anchor_sha=anchors,used_coefficient_bytes=used)
        return TransportReceipt(out,**fields,digest=sha(canon(dict(fields,vector_sha=sha(out)))))
    def _credit_bytes(self,basis):
        return sum(int(a.nbytes)for f in basis._fit.values()for a in (f.q,f.nuisance,f.sham))
    def attach_credit(self,basis):
        require(self.config.enabled and self.config.enable_credit and self._model_sha is not None,'explicit optional credit opt-in')
        require(type(basis)is TypedCreditBasis and basis._frozen and basis._evidence=='archived_native','frozen actual archived-native basis required')
        require(self._credit_bytes(basis)<=self.config.credit_max_bytes,'credit coefficient budget exceeded')
        for w in basis._rows:
            v=self._ledger.get(w.source_id)
            require(v is not None and (w.raw,w.revision,w.split)==v[:3] and w.factors==factors(w.raw)and w.group_axis=='identity_set',
                    'credit basis provenance must match exact enrolled FIT/CAL source and factors')
        require(basis.max_rank<=8 and basis.nuisance_rank<=16 and basis.min_fit_residual>=.08
                and basis.min_cal_capture>=.25 and basis.min_cal_advantage>=.10 and basis.max_cal_unrelated<=.35
                and basis.min_groups>=2 and basis.min_pairs>=2 and basis.blend<=.5 and not basis.allow_unknown_factor_values,
                'credit qualification may not relax V3 preregistered defaults')
        require(all(w.position==0 for w in basis._rows),'V5 onset credit only; no answer-prefix read mixing')
        # Reconstruct from exact read bytes. A mutable supplied matrix or qualification bit is not authority.
        options={k:getattr(basis,k)for k in ('seed','max_rank','nuisance_rank','min_pairs','min_groups','min_fit_residual',
                    'min_cal_capture','min_cal_advantage','max_cal_unrelated','blend','allow_unknown_factor_values')}
        rebuilt=TypedCreditBasis(**options)
        for w in basis._rows:rebuilt.observe(w)
        rebuilt.fit()
        require(rebuilt.summary()==basis.summary() and all(
            rebuilt._fit[k].qualified==basis._fit[k].qualified and all(np.array_equal(a,b)for a,b in
                zip((rebuilt._fit[k].q,rebuilt._fit[k].nuisance,rebuilt._fit[k].sham),(basis._fit[k].q,basis._fit[k].nuisance,basis._fit[k].sham)))
            for k in rebuilt._fit),'credit evidence reconstruction mismatch')
        self._credit=rebuilt;self._freeze_digest();return self.summary()
    def propose_credit(self,w,factor,mode='selective',*,guard=None):
        require(type(w)is NativeReadWitness and mode in ('selective','norm_sham','direction_sham','stock'),'exact read witness and mode')
        values=w.validate();d=w.read_bytes;status='credit_disabled_or_unfitted';credit_sha=None;inner=()
        if self._credit is not None:
            require(w.factors==factors(w.raw)and w.group_axis=='identity_set','exact crossed-source factor witness required')
            support,obs,chosen=self._support_status(w.raw)
            if chosen is None:status=support
            elif factor not in values:status='unwitnessed_factor'
            elif factor not in self._credit._fit or not self._credit._fit[factor].qualified:status='factor_unqualified_abstain'
            else:
                # FIT/CAL source must be exact current enrolled source; held credit does not grant training authority.
                v=self._ledger.get(w.source_id)
                if w.split!='fit' or v is None or (w.raw,w.revision,w.split)!=v[:3]:
                    status='not_enrolled_training_source_abstain'
                else:
                    r=self._credit.propose(w,factor,mode,guard=guard);status=r.status;d=r.direction_bytes
                    inner=tuple(sorted((k,v)for k,v in asdict(r).items()if k!='direction_bytes'))
            credit_sha=self._credit.summary()['fit_sha']
        fields=dict(status=status,factor=factor,mode=mode,config_sha=self.config.digest,model_sha=self._model_sha,
                    source_sha=w.receipt_sha(),credit_sha=credit_sha,v3_receipt=inner,actual_norm=float(np.linalg.norm(np.frombuffer(d,dtype='<f4').astype(np.float64))))
        return CandidateCreditReceipt(d,**fields,digest=sha(canon(dict(fields,direction_sha=sha(d)))))
    def summary(self):
        chart=self._chart.summary()
        cbytes=0 if self._credit is None else self._credit_bytes(self._credit)
        active=0 if self._credit is None else sum(int(a.nbytes)for f in self._credit._fit.values()if f.qualified for a in (f.q,f.nuisance))
        return dict(config_sha=self.config.digest,model_sha=self._model_sha,window=self._window,enabled=self.config.enabled,
            source_count=len(self._ledger),source_groups={s:len({v[3]for v in self._ledger.values()if v[2]==s})for s in ('fit','cal')},
            chart=chart,credit=None if self._credit is None else self._credit.summary(),
            storage=dict(chart_contextual_qualified_bytes=chart['storage']['contextual_active_fp64_bytes'],
                         chart_contextual_active_bytes=chart['storage']['contextual_active_fp64_bytes'] if self.config.enabled else 0,
                         chart_all_allocated_map_bytes=chart['storage']['all_experimental_map_bytes'],
                         credit_all_allocated_bytes=cbytes,credit_qualified_active_bytes=active,
                         bindings_and_sham_bytes=sum(i.nbytes+s.nbytes for i,s in self._bindings)+self._sham_perm.nbytes+self._sham_sign.nbytes,
                         excludes_python_object_overhead=True),
            native_updates=0,inference_answer_steering=False,execution_permitted=False)
    def snapshot(self):
        require(self._model_sha is not None,'no current fitted candidate')
        c=None if self._credit is None else {'summary':self._credit.summary(),'matrices':{k:{'q':_arr(f.q),'nuisance':_arr(f.nuisance),'sham':_arr(f.sham)}for k,f in sorted(self._credit._fit.items())},
                                             'source_receipts':sorted(w.receipt_sha()for w in self._credit._rows)}
        snap=dict(config=asdict(self.config),summary=self.summary(),chart=self._chart.chart_snapshot(),
                  global_control=self._chart.global_model.bridge_snapshot(),credit=c,
                  history_raw_sha=sha(canon(sorted(self._history_raw.items()))),source_history_sha=sha(canon(sorted(self._source_history.items()))),
                  bindings=[{'indices':i.tolist(),'signs':s.tolist()}for i,s in self._bindings],
                  sham={'indices':self._sham_perm.tolist(),'signs':self._sham_sign.tolist()},execution_permitted=False)
        return dict(snap,sha256=sha(canon(snap)))
    def verify_snapshot(self,snapshot):
        return type(snapshot)is dict and self._model_sha is not None and snapshot==self.snapshot()
