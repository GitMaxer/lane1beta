"""Combination of common 64D C factor frame + independent ZAP + operator bank.
The numerical source learner sees independently observed state labels, never
lexical teacher IDs. A native selector is trained *after* a real training
prediction/observed reward; held-out generation is frozen, full vocabulary.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from .native_operator import run, WIDTH,K
from .engine import KnowledgeFrame, OperatorBank, Program, Phase, Bind, Cost, ZonePage
from .prepared import PreparedResonator
from .selector import Plan, OperatorSelector
from .tensor_sketch import TensorSketch
from .phasors import PhasePermutation
from ..blue_zone_activation.geometry import unit, ridge, Reader
from ..blue_zone_activation.chem_gate import ChemReader
from ..blue_wave17_hypergraph.native_candidate import req

PLANS=('original','tensor','phasor','hybrid')
ARMS=('static','strong_fixed','adaptive','sham')
SEQUENCE_ARMS=ARMS+('adaptive_seq','sham_seq')
# All programs are statically bounded to width64, 3 selected pages,
# <=4 dense64 convolutions plus local transforms and gates. A loose
# deterministic work cap is separate from the optional statistical latency
# preference. Read-time check is a defensive invariant, not a latency SLO.
DECLARED_WORK_CAP=32768

class OperatorKernel:
    def __init__(self,geometry,seed):
        self.geo=geometry
        rng=np.random.default_rng(seed+183)
        dims=(24,24,16)
        names=('object','relation','context')
        phases={n:PhasePermutation(rng.permutation(w//2),rng.uniform(-np.pi,np.pi,w//2)) for n,w in zip(names,dims)}
        phases['bridge']=PhasePermutation(rng.permutation(32),rng.uniform(-np.pi,np.pi,32))
        pairs=((0,1),(0,2),(1,2))
        sketches={f'p{a}{b}':TensorSketch.create(dims[a],dims[b],64,seed+20*a+3*b) for a,b in pairs}
        sketches['abc']=TensorSketch.create(64,16,64,seed+123)
        self.bank=OperatorBank(phases,sketches)
        self.programs={}
        for p,(a,b) in enumerate(pairs,3):
            x,y=names[a],names[b]
            self.programs['tensor',p]=Program(f'tensor{p}',(Bind(x,y,'out',f'p{a}{b}','dense'),),'out')
            self.programs['hybrid',p]=Program(f'hybrid{p}',(Phase(x,'x1',x),Phase(y,'y1',y),Bind('x1','y1','bound',f'p{a}{b}','dense'),Phase('bound','out','bridge')),'out')
        self.programs['tensor',7]=Program('tensor7',(Bind('object','relation','xy','p01','dense'),Bind('xy','context','out','abc','dense')),'out')
        self.programs['hybrid',7]=Program('hybrid7',(Phase('object','x1','object'),Phase('relation','y1','relation'),Phase('context','c1','context'),
             Bind('x1','y1','xy','p01','dense'),Phase('xy','xy2','bridge'),Bind('xy2','c1','out','abc','dense')),'out')
        # A phasor operator whose phase is a deterministic function of the
        # named, observed partner h; no teacher class in the construction.
        self.phase_perms=tuple(rng.permutation(32) for _ in range(3))
        self.static_bytes=sum(v.nbytes for v in sketches.values())+sum(
            v.phase.nbytes+v.gain.nbytes+v.permutation.nbytes for v in phases.values())+sum(v.nbytes for v in self.phase_perms)
    def lift(self,x,j):
        p,s=self.geo.lift[j];return unit(np.resize(x,64)[p]*s)
    def _phaseop(self,x,j):
        z=x[::2]+1j*x[1::2]
        return PhasePermutation(self.phase_perms[j],np.angle(z))
    def feature(self,frame,page,plan):
        before=frame.digest
        if plan=='original' or page in (0,1,2,6):
            result=self.geo.feature(frame,page,WIDTH)
            # Original geometry cost reported separately: nominal interactions
            # (one Hadamard product/pair, three for triple).
            cost=Cost(products=(64 if page in (3,4,5) else 192 if page==7 else 0))
        elif plan in ('tensor','hybrid'):
            kframe=KnowledgeFrame(frame.h)
            exec=self.bank.execute(kframe,self.programs[(plan,page)])
            # Page retains fixed equal coefficient count; sketch itself lossy.
            result=unit(exec.output[self.geo.width_index[page]])
            cost=exec.cost
        elif plan=='phasor':
            a,b,c=(self.lift(x,j) for j,x in enumerate(np.split(frame.h,[24,48])))
            # Packed-real, role-aware and local. For the triple, applying
            # relation then context is a noncommuting operation in general.
            if page==3:z=self._phaseop(b,1).apply_real(a);cost=Cost(phase_channels=32)
            elif page==4:z=self._phaseop(c,2).apply_real(a);cost=Cost(phase_channels=32)
            elif page==5:z=self._phaseop(c,2).apply_real(b);cost=Cost(phase_channels=32)
            elif page==7:
                z=self._phaseop(b,1).then(self._phaseop(c,2)).apply_real(a);cost=Cost(phase_channels=64)
            else:raise ValueError(page)
            result=unit(z[self.geo.width_index[page]])
        else:raise ValueError(plan)
        req(before==frame.digest,'operator changed immutable knowledge frame')
        return result,cost
    def features(self,frames,plan):
        return np.stack([[self.feature(f,i,plan)[0] for i in range(8)]for f in frames])

class KernelReader:
    def __init__(self,kernel,plan,weights,gate):
        self.kernel=kernel;self.plan=plan
        # ChemReader used solely for matched independent ZAP route.
        self.gate=ChemReader(kernel.geo,'factorized',WIDTH,weights,gate)
        self.bridge_pages=(3,4,5,7)
        self.prepared=None;self.prepared_bytes=0
        if plan in ('tensor','hybrid'):
            pages=tuple(ZonePage(kernel.programs[(plan,i)],self.gate.weights[i],normalize_output=True,output_index=kernel.geo.width_index[i]) for i in self.bridge_pages)
            self.prepared=PreparedResonator(kernel.bank,KnowledgeFrame(np.zeros(64)),pages)
            self.prepared_bytes=self.prepared.compiled_array_bytes+sum(p.memory.nbytes+p.output_index.nbytes for p in pages)
    @property
    def nbytes(self):return self.gate.nbytes+self.prepared_bytes
    @classmethod
    def fit(cls,kernel,plan,fit,y,cal,ycal):
        x=kernel.features(fit,plan);target=np.eye(3)[y]
        w=np.stack([ridge(x[:,i],target) for i in range(8)])
        z=kernel.features(cal,plan);pred=np.einsum('npd,pdc->npc',z,w)
        quality=-np.sum((pred-np.eye(3)[ycal][:,None,:])**2,axis=-1)
        h=np.stack([f.h for f in cal]);g=ridge(np.c_[h,np.ones(len(h))],quality,.5)
        return cls(kernel,plan,w,g)
    def read(self,frame,atp=1.,ado=0.,*,prepared=True):
        idx,g=self.gate.route(frame,K,energy=atp,ado=ado)
        return self.read_selected(frame,idx,g,prepared=prepared)
    def read_selected(self,frame,idx,g,*,prepared=True,bridge_read=None):
        # Opt-in externally selected ZAP; validate all indices and weights
        # before any page work, preserve the common fixed-K budget.
        idx=np.asarray(idx);g=np.asarray(g,dtype=float)
        req(idx.shape==(K,) and idx.dtype.kind in 'iu' and len(set(idx.tolist()))==K
            and np.all((idx>=0)&(idx<8)),'invalid physical ZAP page menu')
        req(g.shape==(K,) and np.isfinite(g).all() and np.all(g>=0) and np.isclose(g.sum(),1,atol=1e-12),'invalid ZAP weights')
        if bridge_read is not None and (not callable(bridge_read) or not prepared or self.prepared is None):
            raise ValueError('optional pure bridge reader requires a prepared operator path')
        res=np.zeros((8,3));cost=Cost(memory_macs=65*8) # base linear gate
        bridge_g=np.zeros(4)
        for i,w in zip(idx,g):
            if prepared and self.prepared is not None and int(i) in self.bridge_pages:
                bridge_g[self.bridge_pages.index(int(i))]=w
                continue
            f,c=self.kernel.feature(frame,int(i),self.plan)
            res[i]=(f@self.gate.weights[i])*w
            cost=cost+c+Cost(memory_macs=f.size*3,weight_muls=3,normalization_terms=128,reindex_terms=64)
        total=float(bridge_g.sum())
        if total>0:
            output=(self.prepared.read(KnowledgeFrame(frame.h),bridge_g/total,trace=False) if bridge_read is None
                    else bridge_read(KnowledgeFrame(frame.h),bridge_g/total))
            res[list(self.bridge_pages)]=output.values*total
            cost=cost+output.costs+Cost(weight_muls=3*len(output.selected))
        req(cost.counted<=DECLARED_WORK_CAP,'operator exceeded declared work cap')
        return res,idx,g,cost

class NativeBankProvider:
    def __init__(self,readers,cal_metrics,selector,arm,fixed,kernel,prior=None):
        self.readers=readers;self.selector=selector;self.arm=arm;self.fixed=fixed;self.kernel=kernel
        self.cal_metrics=cal_metrics
        self.training=False;self.pending=None;self.last_outcome=None;self.history=prior.history if prior else .5
        self.cost_prior_type=getattr(prior,'cost_prior_type','count_proxy') if prior else 'count_proxy'
        self.feedback=[];self.abandoned=0;self.last_read=None;self.held_start=None
        self.nbytes=sum(r.nbytes for r in readers.values())+selector.nbytes+kernel.static_bytes
    def start_query(self):
        pass
    def _drop_pending(self):
        if self.pending is not None:
            self.selector.abandon(self.pending);self.pending=None;self.last_outcome=None;self.abandoned+=1
    @property
    def mode(self):return 'fixed' if self.arm in ('static','strong_fixed') else 'sham' if self.arm=='sham' else 'adaptive'
    @property
    def fixed_plan(self):return 'original' if self.arm=='static' else self.fixed if self.arm=='strong_fixed' else None
    def read(self,frame,atp,ado,pos):
        self._drop_pending()
        if not self.training and self.held_start is None:self.held_start=self.selector.summary()
        choice=self.selector.choose(frame.h,context=(float(pos==0),),atp=max(0.,atp),ado=max(0.,ado),history=self.history,
            budget=max(p.cost for p in self.selector.plans),explore=self.training,mode=self.mode,fixed=self.fixed_plan)
        res,idx,g,cost=self.readers[choice.name].read(frame,atp,ado)
        if self.training:
            self.pending=choice;self.last_outcome=None;self.last_read=cost
        return res,dict(pages=idx.tolist(),g=g.tolist(),plan=choice.name,operator_bytes=self.nbytes,
                        selector_expected=choice.expected_success,selector_uncertainty=choice.uncertainty,
                        selector_declared_cost=choice.cost,operator_cost=asdict(cost),observed_history=self.history)
    def finish(self,scores,eventful):
        if self.training and self.pending is not None:
            # Observer sees the real forward scores before native learning.
            # Index==token ID because complete native vocab explicitly pinned.
            self.last_outcome=(int(scores.argmax()),bool(eventful))
    def observe(self,target,native_result=None):
        if not self.training or self.pending is None:return
        if self.last_outcome is None:
            self._drop_pending();return
        won,event=self.last_outcome
        native_winner=(native_result or {}).get("predicted_before_update")
        if native_winner is not None:req(int(native_winner)==won,"native feedback does not match actual forward")
        success=float(event and won==target)
        self.selector.observe(self.pending,success=success,realized_cost=self.last_read.counted)
        self.history=.95*self.history+.05*success
        self.feedback.append(dict(plan=self.pending.name,success=success,physical_event=event,native_winner_agrees=(int(native_winner)==won) if native_winner is not None else None,realized_work=self.last_read.counted))
        self.pending=None;self.last_outcome=None
    def _selector_pin(self):
        h=sha256()
        for name,value in sorted(vars(self.selector).items()):
            if isinstance(value,np.ndarray):
                h.update(name.encode());h.update(str(value.shape).encode());h.update(value.tobytes())
        h.update(str(self.selector.summary()).encode());h.update(str(self.history).encode())
        return h.hexdigest()
    def begin_eval(self):
        self._drop_pending();self.training=False;self.held_start=self.selector.summary();self.held_pin=self._selector_pin()
    def report(self):
        req(self.pending is None,'unresolved training selection')
        end=self.selector.summary()
        req(self.held_start is None or self.held_start==end,'selector mutated on held generation')
        if hasattr(self,'held_pin'):req(self.held_pin==self._selector_pin(),'numeric selector state mutated during held generation')
        return dict(cal_metrics=self.cal_metrics,chosen_fixed=self.fixed,selector=end,
             selector_frozen_during_held=True,selector_pin=getattr(self,'held_pin',None),cost_prior_type=self.cost_prior_type,
             declared_plan_costs={p.name:p.cost for p in self.selector.plans},declared_work_cap=DECLARED_WORK_CAP,source_banks_bytes=sum(r.nbytes for r in self.readers.values()),
             shared_operator_bytes=self.kernel.static_bytes,installed_total_bytes=self.nbytes,
             feedback=self.feedback,abandoned=self.abandoned,final_history=self.history)



class StableTokenNativeBankProvider(NativeBankProvider):
    """Factorial control: stable per-query plan, feedback after each token.

    Keeps the same onset plan but issues authenticated token-level feedback
    receipts for that plan, separating trajectory stability from strict
    complete-sequence reward.
    """
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.active_plan=None
    def start_query(self):
        self._drop_pending();self.active_plan=None
    def begin_eval(self):
        self.start_query();super().begin_eval()
    def read(self,frame,atp,ado,pos):
        self._drop_pending()
        if not self.training and self.held_start is None:self.held_start=self.selector.summary()
        if self.active_plan is None:req(pos==0,'stable plan requires actual query onset')
        choice=self.selector.choose(frame.h,context=(float(pos==0),),atp=max(0.,atp),ado=max(0.,ado),history=self.history,
            budget=max(p.cost for p in self.selector.plans),explore=self.training,
            mode='adaptive' if self.active_plan is None else 'fixed',fixed=self.active_plan)
        if self.active_plan is None:self.active_plan=choice.name
        req(choice.name==self.active_plan,'stable plan changed within query')
        res,idx,g,cost=self.readers[choice.name].read(frame,atp,ado)
        if self.training:
            self.pending=choice;self.last_outcome=None;self.last_read=cost
        return res,dict(pages=idx.tolist(),g=g.tolist(),plan=choice.name,operator_bytes=self.nbytes,plan_scope='query_onset_token_feedback',
                        selector_expected=choice.expected_success,selector_uncertainty=choice.uncertainty,
                        selector_declared_cost=choice.cost,operator_cost=asdict(cost),observed_history=self.history)
    def report(self):
        p=super().report();p['feedback_scope']='per_token_with_stable_query_plan';return p

class SequenceNativeBankProvider(NativeBankProvider):
    """Choose one plan at native onset; ZAP still re-evaluates each token.

    Strict teacher-forced sequence feedback only after observed training EOS.
    Selector sees scalar after native learning, never the target at selection.
    """
    def __init__(self,*args,eos_id,**kw):
        super().__init__(*args,**kw);self.eos_id=eos_id
        self.active_choice=None;self.sequence_results=[];self.sequence_reads=0;self.sequence_cost=0
        self.plan_override=None
    def set_plan_override(self,mapping):
        req(not self.training,'plan override only on frozen diagnosis')
        if mapping is not None:req(all(v in PLANS for v in mapping.values()),'invalid held plan assignment')
        self.plan_override=None if mapping is None else dict(mapping)
    @property
    def mode(self):return 'sham' if self.arm in ('sham_seq','sham_seq_latency') else 'adaptive'
    @property
    def fixed_plan(self):return None
    def start_query(self):
        self._drop_pending();self.active_choice=None;self.sequence_results=[];self.sequence_reads=0;self.sequence_cost=0
    def read(self,frame,atp,ado,pos):
        if not self.training and self.held_start is None:self.held_start=self.selector.summary()
        if self.active_choice is None:
            req(pos==0,'sequence plan must originate at actual onset')
            override=None
            if self.plan_override is not None:
                req(not self.training and frame.digest in self.plan_override,'held plan override coverage')
                override=self.plan_override[frame.digest]
            self.active_choice=self.selector.choose(frame.h,context=(1.,),atp=max(0.,atp),ado=max(0.,ado),history=self.history,
                budget=max(p.cost for p in self.selector.plans),explore=self.training,
                mode='fixed' if override is not None else self.mode,fixed=override)
            if self.training:self.pending=self.active_choice
        choice=self.active_choice
        res,idx,g,cost=self.readers[choice.name].read(frame,atp,ado)
        if self.training:
            self.sequence_reads+=1;self.sequence_cost+=cost.counted;self.last_outcome=None;self.last_read=cost
        return res,dict(pages=idx.tolist(),g=g.tolist(),plan=choice.name,operator_bytes=self.nbytes,plan_scope='query_onset',
                        selector_expected=choice.expected_success,selector_uncertainty=choice.uncertainty,
                        selector_declared_cost=choice.cost,operator_cost=asdict(cost),observed_history=self.history)
    def observe(self,target,native_result=None):
        if not self.training or self.pending is None:return
        if self.last_outcome is None:
            self._drop_pending();return
        won,event=self.last_outcome
        native_winner=(native_result or {}).get('predicted_before_update')
        if native_winner is not None:req(int(native_winner)==won,'native sequence feedback does not match actual forward')
        self.sequence_results.append(dict(correct=bool(event and won==target),physical_event=event,
            native_winner_agrees=(int(native_winner)==won) if native_winner is not None else None))
        self.last_outcome=None
        if target==self.eos_id:
            if len(self.sequence_results)!=self.sequence_reads:
                self._drop_pending();return
            success=float(all(x['correct']for x in self.sequence_results))
            self.selector.observe(self.pending,success=success,realized_cost=self.sequence_cost)
            self.history=.95*self.history+.05*success
            self.feedback.append(dict(plan=self.pending.name,success=success,scope='observed_teacher_forced_sequence',
                n_tokens=len(self.sequence_results),physical_event=all(x['physical_event']for x in self.sequence_results),
                native_winner_agrees=all(x['native_winner_agrees'] is True for x in self.sequence_results),
                token_outcomes=list(self.sequence_results),realized_work=self.sequence_cost))
            self.pending=None
    def begin_eval(self):
        self.start_query();super().begin_eval()
    def report(self):
        p=super().report();p['feedback_scope']='strict_sequence_including_observed_eos';return p

def build(stage,arm,seed,geo,rows,fr,previous,eos_id=50256,cost_prior=None,select_cal_objects=None):
    if arm.endswith('_latency') and previous is None and (cost_prior is None or set(cost_prior)!=set(PLANS) or any(not np.isfinite(v) or v<=0 for v in cost_prior.values())):
        raise ValueError('explicit qualified independent CPU latency prior required')
    kernel=OperatorKernel(geo,seed+278)
    fit=[r for r in rows if r['split']=='fit' and (stage=='B' or r['stage']=='A')]
    # Gate learning and fixed control selection use disjoint CAL rows.
    cal=[r for r in rows if r['split']=='cal' and (stage=='B' or r['stage']=='A')]
    # Per-context parity of deterministic order balances across each stratum.
    gate=[];select=[]
    for c in sorted({r['key'][2] for r in cal}):
        rr=sorted([r for r in cal if r['key'][2]==c],key=lambda r:r['key'])
        if select_cal_objects is None:
            gate+=rr[::2];select+=rr[1::2]
        else:
            gate+=[r for r in rr if r['key'][0]not in select_cal_objects]
            select+=[r for r in rr if r['key'][0]in select_cal_objects]
    req(bool(gate) and bool(select),'source CAL gate/selector partitions')
    frame=lambda r:fr[tuple(r['key'])]
    readers={p:KernelReader.fit(kernel,p,[frame(r)for r in fit],np.array([r['y']for r in fit]),[frame(r)for r in gate],np.array([r['y']for r in gate])) for p in PLANS}
    cal_metrics={}
    for p,r in readers.items():
        parity=0.;parity_count=0;products_prepared=0;products_reference=0
        if r.prepared is not None:
            # CAL-only parity qualification, including chemistry extremes.
            for x in gate+select:
                for atp,ado in ((1.,0.),(.3,.7)):
                    a=r.read(frame(x),atp,ado,prepared=False);b=r.read(frame(x),atp,ado,prepared=True)
                    req(np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2]),'prepared route changed')
                    parity=max(parity,float(np.max(abs(a[0]-b[0]))));parity_count+=1
                    products_reference+=a[3].products;products_prepared+=b[3].products
            req(parity<2e-14,'prepared resonance parity')
        scores=[r.read(frame(x)) for x in select]
        hit=sum(int(a[0].sum(axis=0).argmax())==x['y'] for a,x in zip(scores,select))
        cal_metrics[p]=dict(correct=int(hit),n=len(select),mean_cost=float(np.mean([x[3].counted for x in scores])),prepared_parity=parity,prepared_parity_cases=parity_count,products_reference=products_reference,products_prepared=products_prepared,prepared_bytes=r.prepared_bytes)
    # Tie-break on observed CAL work then declared plan list order, never held.
    fixed=max(PLANS,key=lambda p:(cal_metrics[p]['correct'],-cal_metrics[p]['mean_cost'])) if previous is None else previous.fixed
    use_latency=arm.endswith('_latency')
    if previous is None:
        maxcost=max(v['mean_cost'] for v in cal_metrics.values())
        costs={p:cal_metrics[p]['mean_cost']/maxcost for p in PLANS}
        if use_latency:
            if cost_prior is None or set(cost_prior)!=set(PLANS) or any(not np.isfinite(v) or v<=0 for v in cost_prior.values()):
                raise ValueError('explicit qualified independent CPU latency prior required')
            costs=dict(cost_prior)
        selector=OperatorSelector([Plan(p,costs[p]) for p in PLANS],
            input_dim=64,context_dim=1,seed=seed+386,sketch_dim=16,exploration=.65,cost_weight=.02)
    else:selector=previous.selector
    if arm in ('adaptive_seq','sham_seq','adaptive_seq_latency','sham_seq_latency'):
        provider=SequenceNativeBankProvider(readers,cal_metrics,selector,arm,fixed,kernel,previous,eos_id=eos_id)
    elif arm in ('stable_token','stable_token_latency'):
        provider=StableTokenNativeBankProvider(readers,cal_metrics,selector,arm,fixed,kernel,previous)
    else:provider=NativeBankProvider(readers,cal_metrics,selector,arm,fixed,kernel,previous)
    provider.cost_prior_type='independent_cpu_latency' if use_latency else 'count_proxy'
    return provider

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arms',nargs='+',default=ARMS);p.add_argument('--full',action='store_true');p.add_argument('--a-waves',type=int,choices=(2,3,4),default=2);p.add_argument('--causal',action='store_true');a=p.parse_args()
    run(a.seed,a.assets,a.out,arms=a.arms,compact=not a.full,provider_factory=build,a_waves=a.a_waves,causal=a.causal)
