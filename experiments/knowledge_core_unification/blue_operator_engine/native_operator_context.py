"""Frozen context-static CAL baseline + conservative native sequence selector.

Prospective source-only calibration on A select-CAL (distinct from source
FIT, ZAP gate CAL, native FIT lessons and native HELD). B context is unseen
by the frozen plan model. All arms install the same operator banks, frozen CAL
predictor, UCB and conservative capacities. Only active routing differs.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import numpy as np
from .selector import Plan,OperatorSelector
from .conservative_selector import BaselineBackedSelector
from .native_operator_bank import PLANS,build,NativeBankProvider,SequenceNativeBankProvider
from .native_operator import run
from ..blue_zone_activation.geometry import ridge,unit
from ..blue_wave17_hypergraph.native_candidate import req

ARMS=('global_fixed','context_static','volatile_token','ucb_sequence','context_conservative','context_conservative_sham')
SEEDS=(12189,12197)
# Source plan calibration identities are absent from actual native lessons
# and free HELD cases, in addition to key-disjoint FIT/CAL/HELD.
NATIVE_OBJECTS=tuple(range(8));CAL_OBJECTS=tuple(range(8,12))

def freeze(x):
    a=np.asarray(x,dtype='<f8')
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)

@dataclass(frozen=True)
class ContextStaticModel:
    weights:np.ndarray
    prototypes:np.ndarray
    frame_digests:tuple
    global_fixed:str
    costs:np.ndarray
    def __post_init__(self):
        w,p,c=(freeze(x)for x in (self.weights,self.prototypes,self.costs))
        if w.shape!=(65,len(PLANS)) or p.ndim!=2 or p.shape[1]!=64 or c.shape!=(len(PLANS),) or self.global_fixed not in PLANS:
            raise ValueError('typed fixed CAL plan model')
        if not all(np.isfinite(x).all()for x in (w,p,c)) or len(self.frame_digests)!=len(p) or len(set(self.frame_digests))!=len(p):
            raise ValueError('finite unique CAL frames')
        object.__setattr__(self,'weights',w);object.__setattr__(self,'prototypes',p);object.__setattr__(self,'costs',c)
        object.__setattr__(self,'frame_digests',tuple(self.frame_digests))
    @classmethod
    def fit(cls,readers,frames,labels,global_fixed,costs):
        Y=np.asarray(labels,int)
        if len(frames)!=len(Y) or len(frames)<8 or not np.isin(Y,[0,1,2]).all():raise ValueError('observed source CAL labels')
        H=np.stack([f.h for f in frames]);qualities=[]
        for plan in PLANS:
            S=np.stack([readers[plan].read(f)[0].sum(0) for f in frames]);P=np.exp(S-S.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
            correct=(S.argmax(1)==Y).astype(float)
            margin=P[np.arange(len(Y)),Y]-np.max(np.where(np.eye(3)[Y].astype(bool),-np.inf,P),axis=1)
            qualities.append(correct+.25*margin)
        Q=np.stack(qualities,axis=1)
        w=ridge(np.c_[H,np.ones(len(H))],Q,.5)
        return cls(w,H,tuple(f.digest for f in frames),global_fixed,np.array([costs[p]for p in PLANS]))
    @property
    def nbytes(self):return self.weights.nbytes+self.prototypes.nbytes+self.costs.nbytes+32*len(self.frame_digests)
    @property
    def pin(self):
        h=sha256()
        for v in (self.weights,self.prototypes,self.costs):h.update(v.tobytes())
        for s in self.frame_digests:h.update(s.encode())
        h.update(self.global_fixed.encode());return h.hexdigest()
    def choose(self,frame):
        before=frame.digest
        # Static baseline sees only immutable h and source CAL predictor.
        x=frame.h;full=float(np.max(unit(self.prototypes)@unit(x)))
        context=float(np.max(unit(self.prototypes[:,48:])@unit(x[48:])))
        context_exact=bool(np.any(np.all(self.prototypes[:,48:]==x[48:],axis=1)))
        values=np.r_[x,1.]@self.weights-.02*self.costs
        order=np.argsort(-values,kind='stable')
        gap=float(values[order[0]]-values[order[1]])
        if context<.75:plan,reason=self.global_fixed,'unseen_context_fallback'
        elif full<.30:plan,reason=self.global_fixed,'unseen_source_fallback'
        elif gap<.02:plan,reason=self.global_fixed,'uncertain_CAL_fallback'
        else:plan,reason=PLANS[int(order[0])],'frozen_CAL_context'
        req(before==frame.digest,'context predictor mutated h')
        return plan,dict(source_support=full,context_support=context,context_exact_observed=context_exact,margin=gap,reason=reason)

class ContextBudgetMixin:
    def install_context_budget(self,model,ucb,conservative):
        self.context_model=model;self.context_pin=model.pin
        self.base_ucb=ucb;self.context_selector=conservative
        # All arms have both selector capacities and context model installed.
        self.nbytes+=model.nbytes+(conservative.nbytes if self.selector is ucb else ucb.nbytes)
    def report(self):
        a=super().report()
        req(self.context_pin==self.context_model.pin,'frozen A-CAL plan predictor mutated')
        a.update(context_model_pin=self.context_pin,context_model_bytes=self.context_model.nbytes,
            context_cal_frames=len(self.context_model.prototypes),baseline_global_fixed=self.context_model.global_fixed,
            installed_ucb_bytes=self.base_ucb.nbytes,installed_conservative_bytes=self.context_selector.nbytes,
            context_model_fit_stage='A_select_CAL_reserved_identity_only',calibration_object_ids=CAL_OBJECTS,native_object_ids=NATIVE_OBJECTS,installed_total_bytes=self.nbytes)
        return a

class GlobalBudgetProvider(ContextBudgetMixin,NativeBankProvider):pass
class UCBSequenceBudgetProvider(ContextBudgetMixin,SequenceNativeBankProvider):pass

class ConservativeContextSequenceProvider(ContextBudgetMixin,SequenceNativeBankProvider):
    @property
    def mode(self):
        return 'baseline' if self.arm=='context_static' else 'sham' if self.arm=='context_conservative_sham' else 'conservative'
    def read(self,frame,atp,ado,pos):
        if not self.training and self.held_start is None:self.held_start=self.selector.summary()
        if self.active_choice is None:
            req(pos==0,'context sequence plan must originate at actual onset')
            baseline,meta=self.context_model.choose(frame)
            # Actual source CAL records never become native lesson/HELD prompts.
            req(frame.digest not in self.context_model.frame_digests,'source CAL geometry leaked into native lesson/HELD')
            override=None
            if self.plan_override is not None:
                req(not self.training and frame.digest in self.plan_override,'held histogram override coverage')
                override=self.plan_override[frame.digest]
            self.active_choice=self.selector.choose(frame.h,context=frame.h[48:],baseline=override if override is not None else baseline,
                atp=max(0.,atp),ado=max(0.,ado),history=self.history,
                budget=max(p.cost for p in self.selector.plans),explore=self.training,
                mode='baseline' if override is not None else self.mode)
            self.onset_baseline=dict(plan=baseline,**meta)
            if self.training:self.pending=self.active_choice
        choice=self.active_choice
        res,idx,g,cost=self.readers[choice.name].read(frame,atp,ado)
        if self.training:
            self.sequence_reads+=1;self.sequence_cost+=cost.counted;self.last_outcome=None;self.last_read=cost
        return res,dict(pages=idx.tolist(),g=g.tolist(),plan=choice.name,operator_bytes=self.nbytes,
                        plan_scope='query_onset_frozen_context_baseline',selector_reason=choice.reason,
                        selector_chart=int(choice.chart),selector_lower=choice.lower,baseline_upper=choice.baseline_upper,
                        static_baseline=self.onset_baseline,selector_declared_cost=choice.cost,
                        operator_cost={k:int(getattr(cost,k))for k in cost.__dataclass_fields__},
                        observed_history=self.history)

def make_context_provider(stage,arm,seed,geo,rows,fr,previous,eos_id):
    # Base builder provides exactly common reader/gate/fixed control. B may
    # refit source banks from observed B FIT/CAL, not the A plan predictor.
    prev=None if previous is None else SimpleNamespace(selector=previous.base_ucb,fixed=previous.fixed,history=previous.history)
    base=build(stage,'strong_fixed',seed,geo,rows,fr,prev,eos_id=eos_id,select_cal_objects=CAL_OBJECTS)
    if previous is None:
        cal=[r for r in rows if r['split']=='cal' and r['stage']=='A']
        select=[];gate=[]
        for c in sorted({r['key'][2]for r in cal}):
            rr=sorted([r for r in cal if r['key'][2]==c],key=lambda r:r['key'])
            gate+=[r for r in rr if r['key'][0]in NATIVE_OBJECTS]
            select+=[r for r in rr if r['key'][0]in CAL_OBJECTS]
        req(set(NATIVE_OBJECTS).isdisjoint(CAL_OBJECTS) and all(r['key'][0]in CAL_OBJECTS for r in select),'source CAL identities must be absent from native lesson/HELD inventory')
        select_keys={tuple(r['key'])for r in select}
        req(not select_keys&{tuple(r['key'])for r in gate} and not select_keys&{tuple(r['key'])for r in rows if r['split']in ('fit','held')},
            'A select CAL source records must be disjoint')
        costs={p.name:p.cost for p in base.selector.plans}
        model=ContextStaticModel.fit(base.readers,[fr[tuple(r['key'])]for r in select],
            np.array([r['y']for r in select]),base.fixed,costs)
        ucb=base.selector
        conservative=BaselineBackedSelector([Plan(p,costs[p])for p in PLANS],input_dim=64,context_dim=16,
            seed=seed+386,capacity=32,similarity=.86,window=24,min_support=4,margin=.03,probe_every=3,adaptive_probes=True)
    else:
        model=previous.context_model;ucb=previous.base_ucb;conservative=previous.context_selector
        req(model.pin==previous.context_pin,'A CAL context plan changed on B')
    args=(base.readers,base.cal_metrics,ucb,('strong_fixed'if arm=='global_fixed'else 'adaptive'if arm=='volatile_token'else arm),
          base.fixed,base.kernel,previous)
    if arm in ('global_fixed','volatile_token'):
        provider=GlobalBudgetProvider(*args)
    elif arm=='ucb_sequence':
        provider=UCBSequenceBudgetProvider(*args,eos_id=eos_id)
    elif arm in ('context_static','context_conservative','context_conservative_sham'):
        provider=ConservativeContextSequenceProvider(base.readers,base.cal_metrics,conservative,arm,base.fixed,base.kernel,previous,eos_id=eos_id)
    else:raise ValueError('unknown prospective context arm')
    provider.install_context_budget(model,ucb,conservative)
    req(provider.nbytes==base.nbytes+model.nbytes+conservative.nbytes,'equal installed context budget')
    return provider

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--histogram-sham',action='store_true');a=p.parse_args()
    req(a.seed in SEEDS,'predeclared fresh context-selector seed')
    run(a.seed,a.assets,a.out,arms=ARMS,a_waves=3,provider_factory=make_context_provider,histogram_sham=a.histogram_sham,
        native_object_ids=NATIVE_OBJECTS,experiment_metadata=dict(kind='frozen_context_CAL_vs_native_conservative',seeds=SEEDS,source_cal_object_ids=CAL_OBJECTS,native_object_ids=NATIVE_OBJECTS,scope='A CAL reserved identities frozen, B context unseen, no held retuning'))
