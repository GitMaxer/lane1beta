"""Bounded delayed-feedback discovery of ordered operator paths.

The selector is agnostic to tensors, hidden targets and oracle path identity.
Only context, observable chemistry/budget, and delayed scalar feedback enter
choice. A separate executor applies the chosen learned chart operations.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict, defaultdict, deque
from itertools import product
from time import perf_counter_ns
from typing import Hashable
import math
import numpy as np


@dataclass(frozen=True)
class Chemistry:
    atp: float
    ado: float

    def __post_init__(self):
        if not math.isfinite(self.atp)or not math.isfinite(self.ado)or self.atp<0 or self.ado<0:
            raise ValueError("finite nonnegative observed chemistry")

    def depth(self,max_depth=3):
        q=self.atp/(1+self.ado)
        return min(max_depth,1 if q<.45 else 2 if q<.8 else 3)


@dataclass(frozen=True)
class DecisionTicket:
    id: int
    context: tuple[int,...]
    depth_cap: int
    path: tuple[str,...]
    feedback_units: int


@dataclass(frozen=True)
class ScalarFeedback:
    ticket_id: int
    terminal: float
    intermediate: tuple[float,...]=()


class Evidence:
    """Context-specific, per-observed-factor and global-cap summaries.

    No assumption about which context factor determines which depth. Transfer
    uses empirical same-cap shared factors, not supplied hidden role labels.
    """
    def __init__(self):
        self.exact=defaultdict(lambda:[0,0.])
        self.factor=defaultdict(lambda:[0,0.])
        self.global_cap=defaultdict(lambda:[0,0.])

    @staticmethod
    def _add(store,key,value):
        n,s=store[key];store[key]=[n+1,s+value]

    def observe(self,context,cap,path,value):
        self._add(self.exact,(context,cap,path),value)
        for i,v in enumerate(context):self._add(self.factor,(i,v,cap,path),value)
        self._add(self.global_cap,(cap,path),value)

    def estimate(self,context,cap,path):
        n,s=self.exact.get((context,cap,path),(0,0.))
        gn,gs=self.global_cap.get((cap,path),(0,0.))
        # Leave exact observations out of the empirical transfer prior,
        # since they were counted in all factor bins as well.
        means=[];supports=[]
        for i,v in enumerate(context):
            fn,fs=self.factor.get((i,v,cap,path),(0,0.))
            if fn>n:
                means.append((fs-s)/(fn-n));supports.append(fn-n)
        if not means and gn>n:
            means.append((gs-s)/(gn-n));supports.append(gn-n)
        prior=float(np.mean(means))if means else .5
        # Bound cross-context pseudo-evidence to two observations, not the
        # sum of overlapping factor counts.
        pn=min(2.,float(max(supports,default=0))*.25)
        posterior=(s+pn*prior+.25)/(n+pn+.5)
        return posterior,n,pn

    @property
    def records(self):
        return len(self.exact)+len(self.factor)+len(self.global_cap)


class ConditionalEdgeEvidence:
    """Bayesian factor-family comparison from actually observed scalar edges.

    Candidate models: global, each observed context factor, chemistry cap.
    Each model predicts binary edge success conditional on operator and
    depth, with a Beta(1,1) prior. Sequential predictive likelihood gives
    a data-driven mixture; selector never knows the hidden factor mapping.
    """
    def __init__(self):
        self.count=defaultdict(lambda:[0,0.])
        self.logz=defaultdict(float);self.depth_counts=CounterLike()
        self.nfeatures=None;self.observations=0
        self._weights_cache={};self._estimate_cache={}

    def _values(self,c,cap):
        return (None,)+tuple(c)+(cap,)

    def observe(self,c,cap,depth,op,val):
        values=self._values(c,cap)
        if self.nfeatures is None:self.nfeatures=len(values)
        if len(values)!=self.nfeatures:raise ValueError("context dimensionality changed")
        for i,v in enumerate(values):
            key=(depth,i,v,op);n,s=self.count[key]
            p=(s+1)/(n+2)
            self.logz[(depth,i)]+=math.log(p if val>.5 else 1-p)
            self.count[key]=[n+1,s+float(val>.5)]
        self.depth_counts.add(depth)
        self.observations+=1
        self._weights_cache.pop(depth,None);self._estimate_cache.clear()

    def weights(self,depth):
        if self.nfeatures is None:return []
        if depth in self._weights_cache:return self._weights_cache[depth]
        raw=np.array([self.logz.get((depth,i),0.)for i in range(self.nfeatures)])
        v=np.exp(raw-raw.max())
        value=(v/v.sum()).tolist();self._weights_cache[depth]=value
        return value

    def estimate(self,c,cap,depth,op):
        key=(tuple(c),cap,depth,op)
        if key in self._estimate_cache:return self._estimate_cache[key]
        ws=self.weights(depth)
        if not ws:return .5,0.
        values=self._values(c,cap)
        probs=[];counts=[];positives=[]
        for i,v in enumerate(values):
            n,s=self.count.get((depth,i,v,op),(0,0.))
            probs.append((s+1)/(n+2));counts.append(n);positives.append(s)
        # Support is transferred only from measured bins, weighted by
        # model posterior, not from shared path labels.
        result=float(np.dot(ws,probs)),float(np.dot(ws,counts));self._estimate_cache[key]=result
        return result

    def best(self,c,cap,depth,names):
        vals=[(self.estimate(c,cap,depth,op),op)for op in names]
        return max(vals,key=lambda v:(v[0][0],v[0][1],v[1]))


class CounterLike:
    def __init__(self):self.data={}
    def add(self,k):self.data[k]=self.data.get(k,0)+1


class SuccessfulProgramEvidence:
    """Categorical template factors from observed terminal successes only.

    This is weaker/different evidence from conditional edge efficacy:
    a successful program may have equivalent internal realizations. We
    do not label a prefix correct and do not use terminal failures as edges.
    """
    def __init__(self,names):
        self.names=tuple(names);self.count=defaultdict(lambda:defaultdict(int))
        self.logz=defaultdict(float);self.nfeatures=None;self.observations=0
        self._weights_cache={};self._cache={}
    def _values(self,c,cap):return (None,)+tuple(c)+(cap,)
    def observe(self,c,cap,path):
        vals=self._values(c,cap)
        if self.nfeatures is None:self.nfeatures=len(vals)
        for depth,op in enumerate(path,1):
            for i,v in enumerate(vals):
                counts=self.count[(depth,i,v)]
                q=(counts[op]+1)/(sum(counts.values())+len(self.names))
                self.logz[(depth,i)]+=math.log(q)
                counts[op]+=1
            self.observations+=1
        self._weights_cache.clear();self._cache.clear()
    def weights(self,depth):
        if self.nfeatures is None:return []
        if depth in self._weights_cache:return self._weights_cache[depth]
        r=np.array([self.logz.get((depth,i),0.)for i in range(self.nfeatures)])
        v=np.exp(r-r.max());w=(v/v.sum()).tolist();self._weights_cache[depth]=w
        return w
    def estimate(self,c,cap,depth,op):
        key=(tuple(c),cap,depth,op)
        if key in self._cache:return self._cache[key]
        ws=self.weights(depth)
        if not ws:return 1/len(self.names),0.
        probs=[];supports=[]
        for i,v in enumerate(self._values(c,cap)):
            counts=self.count.get((depth,i,v),{});n=sum(counts.values())
            probs.append((counts.get(op,0)+1)/(n+len(self.names)));supports.append(n)
        r=float(np.dot(ws,probs)),float(np.dot(ws,supports));self._cache[key]=r
        return r
    def best(self,c,cap,depth,names):
        return max(((self.estimate(c,cap,depth,op),op)for op in names),key=lambda v:(v[0][0],v[0][1],v[1]))


class SuccessfulLengthEvidence:
    """Only successful terminal paths reveal a feasible completed length."""
    def __init__(self):
        self.count=defaultdict(lambda:defaultdict(int))
        self.logz=defaultdict(float);self.nfeatures=None;self.observations=0
        self._cache={}
    def _values(self,c):return (None,)+tuple(c)
    def observe(self,c,cap,length):
        vals=self._values(c)
        if self.nfeatures is None:self.nfeatures=len(vals)
        for i,v in enumerate(vals):
            counts=self.count[(cap,i,v)]
            p=(counts[length]+1)/(sum(counts.values())+cap)
            self.logz[(cap,i)]+=math.log(p)
            counts[length]+=1
        self.observations+=1;self._cache.clear()
    def estimate(self,c,cap,length):
        if self.nfeatures is None:return 1/cap,0.
        key=(tuple(c),cap,length)
        if key in self._cache:return self._cache[key]
        vals=self._values(c)
        raw=np.array([self.logz.get((cap,i),0.)for i in range(len(vals))])
        w=np.exp(raw-raw.max());w/=w.sum()
        probs=[];counts=[]
        for i,v in enumerate(vals):
            obs=self.count.get((cap,i,v),{});n=sum(obs.values())
            probs.append((obs.get(length,0)+1)/(n+cap));counts.append(n)
        result=float(np.dot(w,probs)),float(np.dot(w,counts));self._cache[key]=result
        return result


class PathPolicy:
    """Incremental bounded graph expansion or flat full-library UCB.

    Terminal-only feedback never supplies fake per-prefix truth. A child path
    may be explored after its parent receives a scalar feedback, including a
    failure whose reason is unknown. Intermediate observed feedback is a
    distinct modality, recorded only for actual emitted prefix scalars.
    """
    def __init__(self,names,*,max_depth=3,mode="terminal",strategy="incremental",seed=0,
                 max_candidates=None,max_new=2,exploration=.35,prefix_weight=.55,sham=False,factor_model=False,
                 novel_composition=True,program_model=False,retention_guard=False):
        names=tuple(names)
        if len(set(names))!=len(names)or not names or any(not isinstance(k,str)or not k for k in names):
            raise ValueError("unique operator names")
        if not isinstance(max_depth,int)or not 1<=max_depth<=5 or len(names)**max_depth>10000:
            raise ValueError("bounded path search required")
        if mode not in ("terminal","intermediate")or strategy not in ("incremental","flat","random","round_robin"):
            raise ValueError("unknown feedback modality or strategy")
        self.names=names;self.max_depth=max_depth;self.mode=mode;self.strategy=strategy
        self.max_candidates=sum(len(names)**j for j in range(1,max_depth+1))if max_candidates is None else int(max_candidates)
        if self.max_candidates<len(names)or self.max_candidates>sum(len(names)**j for j in range(1,max_depth+1))or max_new<1:
            raise ValueError("invalid candidate/admission cap")
        self.max_new=int(max_new);self.exploration=float(exploration);self.prefix_weight=float(prefix_weight)
        self.rng=np.random.default_rng(seed);self.sham=bool(sham)
        self.paths=set((k,)for k in names)
        if strategy!="incremental":
            self.paths=set(tuple(p)for j in range(1,max_depth+1)for p in product(names,repeat=j))
            if len(self.paths)>self.max_candidates:raise ValueError("flat comparator requires same declared library cap")
        self.terminal=Evidence();self.prefix=Evidence()
        self.factor_model=bool(factor_model); self.program_model=bool(program_model)
        if self.factor_model and self.program_model:raise ValueError("separate evidence variants required")
        self.novel_composition=bool(novel_composition);self.retention_guard=bool(retention_guard)
        self.recent_terminal=defaultdict(lambda:deque(maxlen=8))
        self.edges=ConditionalEdgeEvidence();self.programs=SuccessfulProgramEvidence(self.names)
        self.lengths=SuccessfulLengthEvidence()
        self.context_domains=[];self.observed_caps=set()
        self.last_synth_edges=0
        self.exposed_context_caps=set()
        self.pending={};self.completed=set();self.next_id=0
        self.feedback_count=0;self.terminal_count=0;self.intermediate_count=0
        self.admissions=[];self.admitted_from={p:None for p in self.paths}
        self.choose_ns=0;self.observe_ns=0

    def _context(self,context):
        c=tuple(context)
        if not c or any(not isinstance(v,(int,np.integer))for v in c):
            raise ValueError("finite discrete observed context required")
        return tuple(int(v)for v in c)

    def _cap(self,chem,remaining):
        if not isinstance(chem,Chemistry)or not isinstance(remaining,int)or remaining<1:
            raise ValueError("positive available feedback budget required")
        d=chem.depth(self.max_depth)
        if self.mode=="intermediate":
            # Never spend more observed scalar slots than remaining.
            return d,min(d,remaining)
        return d,d

    def _score(self,c,cap,p,explore):
        mean,n,pn=self.terminal.estimate(c,cap,p)
        # Evidence from actual proper-prefix observations, never a hidden
        # prefix label. Neutral if no intermediate was observed at all.
        pm=0.
        if self.mode=="intermediate"and len(p)>1:
            ps=[self.prefix.estimate(c,cap,p[:j])[0] for j in range(1,len(p))]
            pm=self.prefix_weight*(float(np.mean(ps))-.5)
        # Pending outcomes are not evidence; only reserve exploration slots
        # to avoid needless repeats during delayed feedback.
        pending_n=sum(t.context==c and t.depth_cap==cap and t.path==p for t in self.pending.values())if explore else 0
        bonus=self.exploration*math.sqrt(math.log(2+self.terminal_count)/(1+n+pn+pending_n))if explore else 0.
        edge=0.;length_bonus=0.
        if self.factor_model or self.program_model:
            terms=[]
            evidence=self.programs if self.program_model else self.edges
            neutral=1/len(self.names)if self.program_model else .5
            for j,k in enumerate(p,1):
                q,support=evidence.estimate(c,cap,j,k)
                terms.append((q-neutral)*min(1.,support/3))
            # High exact-path confidence takes precedence over noisy edge
            # credit; transfer is strongest for unseen combinations.
            edge=(1.35 if n<3 else .65)*float(np.mean(terms))
            lp,ln=self.lengths.estimate(c,cap,len(p))
            length_bonus=.65*(lp-1/cap)*min(1.,ln/3)
        return mean+pm+bonus+edge+length_bonus

    def _eligible(self,context,chem,remaining):
        c=self._context(context);depth,limit=self._cap(chem,remaining)
        paths=[p for p in sorted(self.paths)if len(p)<=limit]
        if not paths:raise RuntimeError("no feasible admitted path")
        return c,depth,paths

    def _composition_score(self,c,cap,p):
        # Programs are licensed only when each edge and completed-length
        # model have actual evidence. No terminal compound failure is used
        # as an unobserved prefix label.
        lp,ln=self.lengths.estimate(c,cap,len(p))
        if ln<2 or lp<1/cap-.02:return None
        evidence=self.programs if self.program_model else self.edges
        threshold=.40 if self.program_model else .55
        estimates=[evidence.estimate(c,cap,j,k)for j,k in enumerate(p,1)]
        if any(q<=threshold or support<2. for q,support in estimates):return None
        return math.log(max(lp,1e-12))+sum(math.log(max(q,1e-12))for q,_ in estimates)

    def _new_context_program(self,c,cap,paths):
        if not((self.factor_model or self.program_model)and self.novel_composition)or(c,cap)in self.exposed_context_caps:
            return None
        qualified=[]
        for p in paths:
            val=self._composition_score(c,cap,p)
            if val is not None:qualified.append((val,p))
        return max(qualified,key=lambda t:(t[0],t[1]))[1]if qualified else None

    def _verified_program(self,c,cap,paths):
        """Keep recent directly verified exact-context programs available.

        This is a local observation-backed memory policy, not a frozen
        response rule: any new terminal failure immediately removes the
        consecutive-success license until re-confirmed.
        """
        if not self.retention_guard:return None
        candidates=[]
        for p in paths:
            history=self.recent_terminal.get((c,cap,p),())
            if len(history)>=2 and all(v>.5 for v in tuple(history)[-min(3,len(history)):]):
                candidates.append((sum(history)/len(history),len(history),-len(p),p))
        return max(candidates)[-1]if candidates else None

    def select_greedy(self,context,chem):
        """Frozen, no feedback/state change. Random baseline uses a supplied
        external deterministic choice in evaluation harness instead."""
        c,cap,paths=self._eligible(context,chem,self.max_depth)
        verified=self._verified_program(c,cap,paths)
        if verified is not None:return verified
        composed=self._new_context_program(c,cap,paths)
        return composed if composed is not None else max(paths,key=lambda p:(self._score(c,cap,p,False),-len(p),p))

    def choose(self,context,chem,remaining):
        st=perf_counter_ns()
        c,cap,paths=self._eligible(context,chem,remaining)
        if self.strategy=="random":
            p=paths[int(self.rng.integers(len(paths)))]
        elif self.strategy=="round_robin":
            # Strong uniform exposure control: least-observed feasible path
            # in this exact context, random tie independent of hidden law.
            n=[self.terminal.estimate(c,cap,p)[1]for p in paths]
            options=[p for p,k in zip(paths,n)if k==min(n)]
            p=options[int(self.rng.integers(len(options)))]
        else:
            composed=self._new_context_program(c,cap,paths)
            scores=np.array([self._score(c,cap,p,True)+(1. if p==composed else 0.)for p in paths])
            best=scores.max()
            options=np.flatnonzero(abs(scores-best)<=1e-12)
            p=paths[int(options[int(self.rng.integers(len(options)))])]
        units=1 if self.mode=="terminal"else len(p)
        ticket=DecisionTicket(self.next_id,c,cap,p,units);self.next_id+=1
        self.pending[ticket.id]=ticket
        self.choose_ns+=perf_counter_ns()-st
        return ticket

    def force_observation_ticket(self,context,chem,path,remaining):
        """Calibration comparator: choose predetermined path, no hidden label."""
        c,cap,paths=self._eligible(context,chem,remaining)
        path=tuple(path)
        if path not in paths:raise ValueError("not a feasible admitted calibration path")
        units=1 if self.mode=="terminal"else len(path)
        t=DecisionTicket(self.next_id,c,cap,path,units);self.next_id+=1
        self.pending[t.id]=t
        return t

    def _expand(self,context,cap,path,ticket_id,reason):
        if len(path)>=self.max_depth or len(self.paths)>=self.max_candidates:return
        children=[path+(k,)for k in self.names if path+(k,)not in self.paths]
        if not children:return
        # Candidate priority uses the same previously observed evidence as
        # choice. Random tie-break keeps fixed operator indices from leaking
        # a preference into expansion.
        r=self.rng.permutation(len(children))
        order=sorted(r,key=lambda i:self._score(context,cap,children[int(i)],True),reverse=True)
        for i in order[:self.max_new]:
            if len(self.paths)>=self.max_candidates:break
            child=children[int(i)];self.paths.add(child)
            self.admitted_from[child]=ticket_id
            self.admissions.append({"path":child,"parent":path,"ticket":ticket_id,"reason":reason})

    def _synthesize(self,t,c):
        if self.strategy!="incremental"or not(self.factor_model or self.program_model):return
        evidence=self.programs if self.program_model else self.edges
        if evidence.observations-self.last_synth_edges<4:return
        self.last_synth_edges=evidence.observations
        if not self.context_domains or np.prod([len(s)for s in self.context_domains])>32:
            return
        proposed={}
        for ctx in product(*[sorted(s)for s in self.context_domains]):
            for cap in sorted(self.observed_caps):
                for length in range(1,cap+1):
                    best=[evidence.best(ctx,cap,j,self.names)for j in range(1,length+1)]
                    threshold=.40 if self.program_model else .55
                    if not all(prob>threshold and support>=1. for (prob,support),op in best):continue
                    p=tuple(op for _,op in best)
                    if p in self.paths:continue
                    composed=self._composition_score(ctx,cap,p)
                    if self.novel_composition and composed is None:continue
                    score=composed if composed is not None else self._score(ctx,cap,p,False)
                    proposed[p]=max(proposed.get(p,-np.inf),score)
        for p in sorted(proposed,key=lambda k:(proposed[k],k),reverse=True)[:self.max_new]:
            if len(self.paths)>=self.max_candidates:break
            self.paths.add(p);self.admitted_from[p]=t.id
            self.admissions.append({"path":p,"parent":p[:-1],"ticket":t.id,"reason":
                "observed_successful_program_composition"if self.program_model else"observed_conditional_edge_composition"})

    def observe(self,feedback):
        st=perf_counter_ns()
        if not isinstance(feedback,ScalarFeedback)or feedback.ticket_id not in self.pending:
            raise ValueError("unknown, duplicate or unissued delayed feedback")
        t=self.pending[feedback.ticket_id]
        vals=(feedback.terminal,)+tuple(feedback.intermediate)
        if any(not isinstance(v,(int,float,np.number))or not math.isfinite(float(v))or not 0<=v<=1 for v in vals):
            raise ValueError("bounded scalar feedback only")
        expected=0 if self.mode=="terminal"else len(t.path)-1
        if len(feedback.intermediate)!=expected:
            raise ValueError("feedback modality mismatch; no invented prefix labels")
        del self.pending[t.id];self.completed.add(t.id)
        c=t.context
        if self.sham:
            # Flip one observed context factor ONLY during credit assignment.
            # Same path executions/energy and feedback count still charged.
            c=(1-c[0],)+c[1:]
        self.terminal.observe(c,t.depth_cap,t.path,float(feedback.terminal))
        self.recent_terminal[(c,t.depth_cap,t.path)].append(float(feedback.terminal))
        self.exposed_context_caps.add((c,t.depth_cap))
        self.terminal_count+=1
        if self.factor_model or self.program_model:
            if not self.context_domains:self.context_domains=[set()for _ in c]
            if len(self.context_domains)!=len(c):raise ValueError("context dimensionality changed")
            for domain,v in zip(self.context_domains,c):domain.add(v)
            self.observed_caps.add(t.depth_cap)
            previous_ok=True
            for j,v in enumerate(feedback.intermediate,1):
                if previous_ok and self.factor_model:
                    # Only when prior observed prefix was successful.
                    self.edges.observe(c,t.depth_cap,j,t.path[j-1],float(v))
                previous_ok=previous_ok and v>.5
            if feedback.terminal>.5:
                self.lengths.observe(c,t.depth_cap,len(t.path))
                # Terminal success at one step, or a terminal success following
                # all actual successful intermediate states, licenses a positive
                # conditional last-edge observation. Terminal failure NEVER
                # becomes a fabricated per-edge negative.
                if self.factor_model and (len(t.path)==1 or (self.mode=="intermediate"and previous_ok)):
                    self.edges.observe(c,t.depth_cap,len(t.path),t.path[-1],float(feedback.terminal))
                if self.program_model:self.programs.observe(c,t.depth_cap,t.path)
        for j,v in enumerate(feedback.intermediate,1):
            p=t.path[:j];self.prefix.observe(c,t.depth_cap,p,float(v))
            self.intermediate_count+=1
            if self.strategy=="incremental"and v>.5:
                self._expand(c,t.depth_cap,p,t.id,"observed_prefix_success")
        self._synthesize(t,c)
        if self.strategy=="incremental"and(not(self.factor_model or self.program_model)or feedback.terminal<.5):
            # Terminal zero alone does not identify a wrong prefix or a
            # completed program. Admit bounded exploration after observation.
            self._expand(c,t.depth_cap,t.path,t.id,"observed_terminal_exploration")
        self.feedback_count+=len(vals);self.observe_ns+=perf_counter_ns()-st

    def metrics(self):
        return {"admitted_paths":len(self.paths),"admissions":len(self.admissions),
                "feedback_scalars":self.feedback_count,"terminal_scalars":self.terminal_count,
                "intermediate_scalars":self.intermediate_count,"pending":len(self.pending),
                "completed":len(self.completed),"evidence_records":self.terminal.records+self.prefix.records,
                "choose_ms":self.choose_ns/1e6,"observe_ms":self.observe_ns/1e6,
                "conditional_edge_observations":self.edges.observations,
                "successful_length_observations":self.lengths.observations,
                "edge_factor_model_weights":{str(j):self.edges.weights(j)for j in range(1,self.max_depth+1)},
                "synthesized_paths":sum(a["reason"]in ("observed_conditional_edge_composition","observed_successful_program_composition")for a in self.admissions),
                "successful_program_position_observations":self.programs.observations,
                "program_factor_model_weights":{str(j):self.programs.weights(j)for j in range(1,self.max_depth+1)},
                "retention_guard":self.retention_guard}


class PathExecutor:
    """LRU compiled local paths from a learned shared chart.

    Cache only actual attempted paths. Prefix computations charged separately
    when actual intermediate feedback requires prefix states. No label use.
    """
    def __init__(self,chart,cache_limit=16):
        if not isinstance(cache_limit,int)or cache_limit<0:
            raise ValueError("nonnegative cache limit")
        self.chart=chart;self.cache_limit=cache_limit
        self.cache=OrderedDict();self.hit=0;self.miss=0;self.evicted=0;self.operations=0
        self.exec_ns=0;self.compilation_ns=0;self.peak_bytes=0

    def run(self,x,path):
        path=tuple(path)
        st=perf_counter_ns()
        if path in self.cache:
            self.hit+=1;compiled=self.cache.pop(path);self.cache[path]=compiled
            # precompiled local map + entry/exit dense chart
            self.operations+=2*self.chart.width**2+2*self.chart.width
        else:
            self.miss+=1;cs=perf_counter_ns();compiled=self.chart.compile_path(path);self.compilation_ns+=perf_counter_ns()-cs
            self.operations+=self.chart.fused_products(path)
            if self.cache_limit:
                if len(self.cache)>=self.cache_limit:
                    self.cache.popitem(last=False);self.evicted+=1
                self.cache[path]=compiled
                self.peak_bytes=max(self.peak_bytes,sum(c.additional_bytes for c in self.cache.values()))
        out=compiled.apply(x);self.exec_ns+=perf_counter_ns()-st
        return out

    def metrics(self):
        return {"cache_hit":self.hit,"cache_miss":self.miss,"cache_evicted":self.evicted,
          "peak_compiled_bytes":self.peak_bytes,"bank_bytes":self.chart.parameter_nbytes,
          "complex_products":self.operations,"actual_path_exec_ms":self.exec_ns/1e6,
          "actual_compile_ms":self.compilation_ns/1e6}
