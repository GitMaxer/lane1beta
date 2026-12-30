"""V6 opt-in common-coordinate and directed role trajectory proposal.
Source geometry only, not a native Flat hook and not autonomous grammatical inference.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from collections import defaultdict
import math,copy
import numpy as np
from typed_geometry import code,unit,squash,sha,canon,require,vector_sha
from crossed_panel import Source,parse,observations,factors,star
from candidate_v5 import CandidateConfig,CrossedCandidateV5,SituationChart

@dataclass(frozen=True)
class TrajectoryLayout:
    identity_common:int=16
    role_contrast:int=14
    directed_path:int=12
    fact_common:int=8
    fact_role:int=8
    query:int=3
    context:int=3
    def __post_init__(self):
        require(all(type(v)is int and v>0 for v in asdict(self).values()) and sum(asdict(self).values())==64,'positive 64D role layout')
    def slices(self):
        out={};i=0
        for k,n in asdict(self).items():out[k]=slice(i,i+n);i+=n
        return out

@dataclass(frozen=True)
class TrajectoryConfig:
    enabled:bool=False
    allow_transport:bool=False # explicit extra opt-in; sidecar is default
    seed:int=0
    angle:float=.25
    layout:TrajectoryLayout=TrajectoryLayout()
    min_orientation_cos_distance:float=.15
    min_change_norm:float=.001
    min_pairs:int=2
    min_groups:int=2
    local_delta_gain:float=.25
    def __post_init__(self):
        require(type(self.enabled)is bool and type(self.allow_transport)is bool and type(self.seed)is int and 0<=self.seed<2**31,'explicit opt-in seed')
        require(type(self.angle)in(int,float)and 0<=self.angle<=math.pi/3,'bounded angle')
        require(type(self.min_pairs)is int and self.min_pairs>=2 and type(self.min_groups)is int and self.min_groups>=2,'independent evidence')
        require(.15<=self.min_orientation_cos_distance<=1 and .001<=self.min_change_norm<=1,'no relaxed structural gate')
        require(0<=self.local_delta_gain<=.25,'bounded local residual')
    @property
    def digest(self):return sha(canon(asdict(self)))

def balanced_windows(rows):
    """Same predeclared complement pairs across all groups; no measurement selection."""
    reps=sorted({min(x,tuple(1-b for b in x))for x in star()})
    by={p:[x for x in reps if x[0]^x[3]==p]for p in (0,1)}
    require(all(len(v)==6 for v in by.values()),'fixed V4 complement pairs')
    left=set(by[0][:3]+by[1][:3]);right=set(reps)-left
    windows=[[],[]]
    for s in rows:
        k=min(s.bits,tuple(1-b for b in s.bits))
        require(k in left or k in right,'not V4 base panel')
        windows[int(k in right)].append(s)
    return tuple(tuple(w)for w in windows)

class SignedSketch:
    def __init__(self,seed,salt,dim,width):
        g=np.random.default_rng(np.random.SeedSequence([seed,salt]))
        self.index=g.integers(0,width,size=dim,dtype=np.int32)
        self.sign=np.where(g.random(dim)<.5,-1,1).astype(np.int8)
        self.width=width
    def apply(self,x):
        require(x.shape==self.index.shape,'sketch dimension')
        out=np.zeros(self.width,dtype=np.float64)
        np.add.at(out,self.index,x*self.sign)
        return squash(out)
    def receipt(self):return dict(index=self.index.tolist(),sign=self.sign.tolist(),width=self.width,bytes=int(self.index.nbytes+self.sign.nbytes))

class CommonCoordinateChart(SituationChart):
    """Repair V5 chart comparison: same query-only coordinate in common and local.
    Route situation is constant within local map; keep independently varying query
    instead of removing both because they happened to occupy V1.context.
    Train, centered CAL prediction, and inference use identical preprocessing.
    """
    @staticmethod
    def projected_obs(obs):
        f=parse(obs.raw);require(f is not None,'literal crossed source')
        return replace(obs,context=(f.query_marker,))
    def _fit_rows(self,rows,budget,strip_context=False):
        m=self._model(budget)
        for r in rows:m.observe(self.projected_obs(r.obs),r.split)
        m.fit();m._v6_query_only_context=True
        return m
    @staticmethod
    def _prediction(model,row,dest):
        if not getattr(model,'_v6_query_only_context',False):
            return SituationChart._prediction(model,row,dest)
        # Shared/local fits and scoring use the very same query-only representation.
        _,v,c,_=model._raw_blocks(CommonCoordinateChart.projected_obs(row.obs))
        if not c[dest]:return None
        pred=[]
        for srcs,W,_ in model._models['adaptive'].get(dest,[]):
            if all(c[s]for s in srcs):pred.append(np.concatenate([v[s]for s in srcs])@W)
        return np.mean(pred,axis=0)if pred else np.zeros_like(v[dest])
    def summary(self):
        r=super().summary()
        r['local_context_coordinate_excluded_from_bridge_fit']=False
        r['literal_situation_excluded_common_and_local_fit']=True # context coordinate only; observed path retained
        r['situation_excluded_from_context_coordinate_only']=True
        r['literal_query_preserved_in_common_and_local_fit_and_score']=True
        return r

def common_support(seed,angle=.25):
    m=CrossedCandidateV5(CandidateConfig(enabled=True,allow_shared_fallback=True,seed=seed,angle=angle))
    c=m.config
    m._chart=CommonCoordinateChart(seed=c.seed,layout=c.layout,total_coefficients=c.total_coefficients,
         shared_fraction=c.shared_fraction,max_routes=c.max_routes,min_fit_groups=c.min_fit_groups,min_cal_groups=c.min_cal_groups,
         max_sources=c.max_sources,angle=c.angle,unknown_policy='abstain')
    return m

@dataclass(frozen=True)
class TrajectoryReceipt:
    vector_bytes:bytes
    source_status:str
    mode:str
    angle:float
    norm:float
    base_sha:str
    raw_sha:str
    model_sha:str|None
    config_sha:str
    geometry_sha:str|None
    geometry_bytes:bytes|None
    anchor_sha:tuple[str,...]
    block_sha:tuple[tuple[str,str],...]
    chart:str
    digest:str
    @property
    def vector(self):return np.frombuffer(self.vector_bytes,dtype='<f4')
    @property
    def geometry(self):return None if self.geometry_bytes is None else np.frombuffer(self.geometry_bytes,dtype='<f4')

class RoleTrajectoryV6:
    def __init__(self,config=TrajectoryConfig()):
        require(type(config)is TrajectoryConfig,'exact trajectory config')
        self.config=config
        self.support=common_support(config.seed,config.angle)
        L=config.layout
        self.sketch={
            'identity_common':SignedSketch(config.seed,1001,20,L.identity_common),
            'role_contrast':SignedSketch(config.seed,1002,20,L.role_contrast),
            'directed_path':SignedSketch(config.seed,1003,400,L.directed_path),
            'fact_common':SignedSketch(config.seed,1004,20,L.fact_common),
            'fact_role':SignedSketch(config.seed,1005,20,L.fact_role),
        }
        g=np.random.default_rng(np.random.SeedSequence([config.seed,1006]))
        self._perm=g.permutation(64);self._sign=np.where(g.random(64)<.5,-1.,1.)
        self._gate=None;self._local_gate=None;self._model_sha=None
    def _raw(self,raw,local=False):
        frame=parse(raw)
        require(frame is not None,'exact crossed grammar required')
        obs=observations(Source('geom-'+sha(raw)[:32],0,raw,'heldout',-1,(),'A'))
        model=self.support._chart.global_model
        blocks=[]
        local_model=None
        if local:
            alt,_,status,variant=self.support._chart.choose(obs[0],'contextual')
            if status=='qualified_context' and variant=='adaptive'and all(o.identity.text(raw)in alt._known for o in obs):local_model=alt
        for o in obs:
            # Alias remains in source evidence. Canonical A/B facts exclude display-name category.
            stripped=replace(o,b=tuple(b for b in o.b if b.axis!='display'))
            _,v,_,_=model._raw_blocks(stripped)
            if local_model is not None:
                # Only qualified local map's bounded A/B residual, not raw role/path/text overwrite.
                projected=CommonCoordinateChart.projected_obs(stripped)
                orig=local_model.encode(projected,None,'fixed');adapt=local_model.encode(projected,None,'adaptive')
                for n in ('a','b'):
                    sl=local_model.layout.slices()[n]
                    delta=adapt.typed[sl].astype(float)-orig.typed[sl].astype(float)
                    v[n]=squash(v[n]+self.config.local_delta_gain*delta)
            blocks.append(v)
        a,b=[v['identity']for v in blocks]
        f,g=[np.concatenate((v['a'],v['b']))for v in blocks]
        anchors=tuple(vector_sha(v['identity'])for v in blocks)
        # Stable symmetric identity set + antisymmetric role contrast.
        common=(a+b)/math.sqrt(2.);contrast=(a-b)/math.sqrt(2.)
        # Directed relational path, antisymmetric under participant swap, not unordered co-occurrence.
        path=(np.outer(a,b)-np.outer(b,a)).ravel()/math.sqrt(2.)
        fc=(f+g)/math.sqrt(2.);fr=(f-g)/math.sqrt(2.)
        vecs=dict(identity_common=self.sketch['identity_common'].apply(common),
                   role_contrast=self.sketch['role_contrast'].apply(contrast),
                   directed_path=self.sketch['directed_path'].apply(path),
                   fact_common=self.sketch['fact_common'].apply(fc),
                   fact_role=self.sketch['fact_role'].apply(fr),
                   query=.35*code(self.config.seed,'V6.literal-query',[frame.query_marker.text(raw)],self.config.layout.query),
                   context=.20*code(self.config.seed,'V6.literal-situation',[frame.situation.text(raw)],self.config.layout.context))
        x=np.concatenate(list(vecs.values()))
        return x,anchors,vecs
    def diagnostic(self,raw,*,local=False,mode='canonical'):
        """Detached source-only geometry, including unknown sources. Not transport authority."""
        x,anchors,blocks=self._raw(raw,local)
        require(mode in ('canonical','global_sham','source_scramble'),'diagnostic arm')
        if mode=='global_sham':x=x[self._perm]*self._sign
        elif mode=='source_scramble':
            g=np.random.default_rng(np.random.SeedSequence([self.config.seed,int.from_bytes(bytes.fromhex(sha(raw))[:4],'little')]))
            x=x[g.permutation(64)]*np.where(g.random(64)<.5,-1.,1.)
        return x.copy(),anchors,{k:v.copy()for k,v in blocks.items()}
    def _qualify(self,local):
        """Strictly train/cal source-only contrasts. No held rows and no target fields."""
        by=defaultdict(list)
        for sid,(raw,rev,split,group,route,window) in sorted(self.support._ledger.items()):
            vals={f.name:f.value(raw)for f in factors(raw)}
            x,anchors,bs=self._raw(raw,local)
            by[split].append((sid,group,vals,x,anchors,bs))
        results={}
        protected=('identity_common','role_contrast','directed_path')
        for split,rows in by.items():
            axes={}
            for axis in rows[0][2]:
                pairs=[];used=set()
                for i,a in enumerate(rows):
                    for b in rows[i+1:]:
                        if [k for k in a[2]if a[2][k]!=b[2][k]]==[axis]:pairs.append((a,b))
                chosen=[]
                for a,b in sorted(pairs,key=lambda p:(tuple(sorted({p[0][1],p[1][1]})),p[0][0],p[1][0])):
                    if a[0] in used or b[0] in used:continue
                    chosen.append((a,b));used.update((a[0],b[0]))
                metrics=[]
                for a,b in chosen:
                    _,ag,av,x,aa,xb=a;_,bg,bv,y,ba,yb=b
                    d={k:float(np.linalg.norm(xb[k]-yb[k]))for k in xb}
                    cd=float(1-np.clip(unit(x)@unit(y),-1,1))
                    if axis=='orientation':
                        ok=(aa==ba[::-1]and d['identity_common']==0 and cd>=self.config.min_orientation_cos_distance
                            and d['role_contrast']>=self.config.min_change_norm and d['directed_path']>=self.config.min_change_norm
                            and np.array_equal(xb['role_contrast'],-yb['role_contrast']) and np.array_equal(xb['directed_path'],-yb['directed_path']))
                    elif axis in ('template','alias'):
                        ok=aa==ba and np.array_equal(x,y)
                    elif axis in ('query','context'):
                        ok=aa==ba and d[axis]>=self.config.min_change_norm and all(d[k]==0 for k in d if k!=axis)
                    elif axis in ('quantitative','categorical'):
                        ok=aa==ba and all(d[k]==0 for k in (*protected,'query','context')) and max(d['fact_common'],d['fact_role'])>=self.config.min_change_norm
                    elif axis=='identity_set':
                        ok=aa!=ba and d['identity_common']>=self.config.min_change_norm
                    else:ok=False
                    metrics.append(dict(first=a[0],second=b[0],cosine_distance=cd,block_distances=d,passed=bool(ok)))
                groups=len({r[1]for p in chosen for r in p})
                axes[axis]=dict(candidate_pairs=len(pairs),pairs=len(chosen),groups=groups,
                           passed=bool(len(chosen)>=self.config.min_pairs and groups>=self.config.min_groups and all(m['passed']for m in metrics)),metrics=metrics)
            results[split]=axes
        qualified=set(results)=={'fit','cal'}and all(a['passed']for s in results.values()for a in s.values())
        return {'qualified':bool(qualified),'local_delta':local,'splits':results,'scope':'literal source structure only; not native learned knowledge'}
    def observe_window(self,rows,window,*,revoke=()):
        # V5 transactional ledger and qualified V2 support; V6 calibrates only acknowledged bytes.
        old=self.support
        self.support=copy.deepcopy(old)
        try:
            report=self.support.observe_window(rows,window,revoke=revoke)
            gate=self._qualify(False)if self.support._ledger else {'qualified':False,'splits':{}}
            local_gate=self._qualify(True)if report['chart']['active_routes']else {'qualified':False,'reason':'no_v2_admitted_chart'}
            if local_gate.get('qualified'):
                count=sum(bool(np.linalg.norm(self._raw(v[0],True)[0]-self._raw(v[0],False)[0])>1e-10)for v in self.support._ledger.values())
                local_gate['nonzero_local_delta_sources']=count
                if count==0:local_gate['qualified']=False;local_gate['reason']='no_applied_local_delta'
        except Exception:
            self.support=old
            raise
        self._gate=gate;self._local_gate=local_gate
        self._model_sha=sha(canon({'support':self.support.summary()['model_sha'],'configuration':self.config.digest,
                                    'sketch':{k:v.receipt()for k,v in self.sketch.items()},'gate':self._gate,'local_gate':self._local_gate,
                                    'global_sham':[self._perm.tolist(),self._sign.tolist()]}))
        return self.summary()
    def transport(self,raw,base_query,mode='sidecar'):
        require(type(raw)is bytes and mode in ('candidate','global_sham','source_scramble','stock','sidecar'),'exact source and control arm')
        q=np.asarray(base_query)
        require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact native float32[64]')
        base=q.tobytes();norm=float(np.linalg.norm(q.astype(float)));out=base;theta=0.;geo=None;geobytes=None;anchors=();bs=();chart='stock'
        status='disabled'
        if mode=='stock':status='stock_control'
        elif self.config.enabled:
            if self._model_sha is None:status='unqualified_common_stock'
            else:
                status,obs,chosen=self.support._support_status(raw)
                if chosen is not None:
                    if not self._gate['qualified']:status='unqualified_common_stock'
                    else:
                        local=self._local_gate['qualified'] and status=='qualified_context' and all(o.identity.text(raw)in chosen[0]._known for o in obs)
                        x,anchors,blocks=self._raw(raw,local)
                        geo=vector_sha(x);geobytes=np.asarray(x,dtype='<f4').tobytes();bs=tuple((k,vector_sha(v))for k,v in blocks.items())
                        if mode=='sidecar' or not self.config.allow_transport:
                            chart='qualified_local_delta'if local else'qualified_common'
                            status=chart+'_sidecar' if mode=='sidecar' else chart+'_transport_disabled'
                        elif norm<=1e-12 or self.config.angle==0:status='zero_base_or_angle'
                        else:
                            u=q.astype(float)/norm;t=x-(x@u)*u
                            if np.linalg.norm(t)<=1e-10:status='zero_candidate_tangent'
                            else:
                                chart='qualified_local_delta'if local else'qualified_common'
                                status=chart
                                if mode=='global_sham':v=x[self._perm]*self._sign
                                elif mode=='source_scramble':
                                    g=np.random.default_rng(np.random.SeedSequence([self.config.seed,int.from_bytes(bytes.fromhex(sha(raw))[:4],'little')]))
                                    v=x[g.permutation(64)]*np.where(g.random(64)<.5,-1.,1.)
                                else:v=x
                                t=v-(v@u)*u
                                if np.linalg.norm(t)<=1e-10:
                                    e=np.zeros(64);e[int(np.argmin(np.abs(u)))]=1.;t=e-(e@u)*u;status+=':sham_fallback'
                                y=np.asarray(norm*(math.cos(self.config.angle)*u+math.sin(self.config.angle)*unit(t)),dtype='<f4')
                                d=y.astype(float);theta=math.acos(float(np.clip((d@u)/np.linalg.norm(d),-1.,1.)))
                                require(abs(theta-self.config.angle)<=1e-6 and abs(np.linalg.norm(d)-norm)<=1e-6*max(1.,norm),'dose mismatch')
                                out=y.tobytes()
        fields=dict(source_status=status,mode=mode,angle=theta,norm=float(np.linalg.norm(np.frombuffer(out,dtype='<f4').astype(float))),
                    base_sha=sha(base),raw_sha=sha(raw),model_sha=self._model_sha,config_sha=self.config.digest,geometry_sha=geo,anchor_sha=anchors,block_sha=bs,chart=chart)
        return TrajectoryReceipt(out,**fields,geometry_bytes=geobytes,digest=sha(canon(dict(fields,vector_sha=sha(out)))))
    def snapshot(self):
        require(self._model_sha is not None,'current source qualification required')
        payload=dict(config=asdict(self.config),summary=self.summary(),support=self.support.snapshot(),
                     sketches={k:v.receipt()for k,v in self.sketch.items()},
                     global_sham={'indices':self._perm.tolist(),'sign':self._sign.tolist()},execution_permitted=False)
        return dict(payload,sha256=sha(canon(payload)))
    def verify_snapshot(self,snapshot):
        return type(snapshot)is dict and self._model_sha is not None and snapshot==self.snapshot()
    def summary(self):
        return dict(config_sha=self.config.digest,model_sha=self._model_sha,common_gate=self._gate,local_gate=self._local_gate,
                    support=self.support.summary(),sketch_bytes=sum(v.index.nbytes+v.sign.nbytes for v in self.sketch.values()),
                    per_source_directed_path_outer_products=2,per_source_directed_path_scalar_products=800,global_sham_bytes=self._perm.nbytes+self._sign.nbytes,
                    native_updates=0,grammar_declared_not_learned=True,execution_permitted=False)
