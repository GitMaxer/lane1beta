"""RFC12: ordered, sparse role-fiber memory and evidence-calibrated distillation.

An address belongs to the geometry, not a node ID. World-balanced samples
are retained in a bounded window. A route is an executable hypothesis only
after current-world rebind and integration; memory never writes the ledger.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
import math
import numpy as np
from event_epistemic import DeferredEventPlanner
from experience_acquisition import TicketRiskPlanner
from mission_foraging import _prob
from recurrent_planning import SearchBudget, SearchResult, PathHypothesis, integrate_path

HISTORY=64
MAX_WORLDS=4096
MAX_ROWS=224
MAX_ROUTE=6
MAX_CANDIDATES=6
MIN_WORLDS=4


def _unit(x):
    x=np.asarray(x,dtype=float)
    return x/max(1e-12,float(np.linalg.norm(x)))


def _dot(a,b):
    return float(np.clip(np.dot(a,b),-1.,1.))


def _bin(x,step=.25):
    return int(math.floor((float(x)+1e-9)/step+.5))


@dataclass(frozen=True)
class RoleGeometry:
    """Sparse selected interactions among arbitrary named, ordered roles.
    Vectors themselves remain in their original shared coordinate frame.
    Gram entries are rotation-invariant and role order is part of the schema.
    """
    roles:tuple
    pairs:tuple
    values:tuple

    @classmethod
    def encode(cls,roles,pairs):
        names=tuple(roles)
        pairs=tuple(pairs)
        if not names or len(set(names))!=len(names) or len(set(pairs))!=len(pairs):
            raise ValueError("invalid role schema")
        vectors={k:_unit(v) for k,v in roles.items()}
        if (len({v.shape for v in vectors.values()})!=1 or
                any(v.ndim!=1 or not np.isfinite(v).all() for v in vectors.values()) or
                any(a not in vectors or b not in vectors for a,b in pairs)):
            raise ValueError("invalid role coordinates")
        return cls(names,pairs,tuple(_dot(vectors[a],vectors[b]) for a,b in pairs))

    def address(self,*,step=.125,pairs=None):
        """Project the same binding into a sparse relational facet.
        Pair names are retained; omitted interactions do not change anchors.
        Collisions are candidates, never proof of semantic equivalence.
        """
        if not math.isfinite(step) or step<=0:raise ValueError("invalid address scale")
        select=self.pairs if pairs is None else tuple(pairs)
        if len(set(select))!=len(select) or any(p not in self.pairs for p in select):
            raise ValueError("unknown or duplicate role facet")
        lookup=dict(zip(self.pairs,self.values))
        return tuple((a,b,_bin(lookup[a,b],step)) for a,b in select)



@dataclass(frozen=True)
class RoleFiber:
    """Ordered Gram coordinates of source, destination, contextual cue.
    The displacement is represented by (s·t, t·c - s·c). The ordered
    roles and noncommuting relation label are never sorted or averaged.
    """
    relation:str
    st:float
    sc:float
    tc:float

    @classmethod
    def encode(cls,relation,source,target,cue):
        a,b,c=map(_unit,(source,target,cue))
        return cls(relation,_dot(a,b),_dot(a,c),_dot(b,c))

    @property
    def address(self):
        return ("link",self.relation,_bin(self.sc),_bin(self.tc),_bin(self.st))

    @property
    def parent(self):
        return ("link_parent",self.relation,_bin(self.sc,.5))

    @property
    def displacement(self):
        return self.tc-self.sc


def link_code(t,k):
    c=t.catalog;p=c.proposals[k]
    if p.target is None:return None
    return RoleFiber.encode(k[1],c.anchor(k[0]),c.anchor(p.target),t.cue)


def route_code(t,s,g):
    a,b,c=map(_unit,(t.catalog.anchor(s),t.catalog.anchor(g),t.cue))
    return (_bin(_dot(a,b),.25),_dot(a,c),_dot(b,c))


def _posterior(rows,prior,shrink=8.):
    if not rows:return prior,0
    n=len(rows)
    return (sum(rows)+shrink*prior)/(n+shrink),n


def _group(rows):
    by=defaultdict(list)
    for k,v in rows:by[k].append(v)
    return {k:tuple(sum(x[i] for x in vs)/len(vs) for i in range(len(vs[0]))) for k,vs in by.items()}


class FiberMemory:
    """Immutable previous-world index during a mission; single commit at finish.
    Channels: link=(nominal,available,redirect,error,cost), compute=(switch,
    relative integration work), route=(witnessed nominal traversal geometry),
    trial=(actual first-edge nominal). Never confuse the four labels.
    """
    def __init__(self,bank_snapshot):
        self.bank_snapshot=bank_snapshot
        self.worlds=set();self.batches=deque(maxlen=HISTORY);self.pending=None

    def begin(self,ticket,ledger):
        c=ticket.catalog
        if (self.pending is not None or ledger.catalog is not c or ledger.receipts
                or c.world in self.worlds or len(self.worlds)>=MAX_WORLDS
                or c.bank.snapshot!=self.bank_snapshot):
            raise ValueError("fresh same-bank fiber world required")
        index=defaultdict(list);routes=defaultdict(list);work=0
        for batch in self.batches:
            for k,v in batch.items():
                index[k].append(v);work+=1
                if k[0]=="route" and len(k)>5:routes[k[1]].append(k)
        # Exact dedup; ranking is done from previous-world support.
        route_index={}
        for cell,keys in routes.items():
            unique=set(keys)
            route_index[cell]=tuple(sorted(unique,key=lambda k:(-len(index[k]),len(k[4:]),k))[:MAX_CANDIDATES])
        self.pending=(ticket,ledger)
        return FiberSnapshot(MappingProxyType({k:tuple(v) for k,v in index.items()}),
                             MappingProxyType(route_index),work)

    def finish(self,session,planner):
        if self.pending is None:raise ValueError("no open fiber world")
        t,l=self.pending;c=t.catalog
        if session.ledger is not l or session.ticket is not t or session.pending is not None:
            raise ValueError("fiber feedback scope mismatch")
        if planner is not session.planner:raise ValueError("invalid planner")
        actual={r.observation_event:(r.request.request_id,r.request.source,r.request.relation,r.actual,r.outcome)
                for r in session.history}
        traversals=[e for e in l.receipts if e.kind=="traversal"]
        if len(actual)!=len(traversals) or any(
            actual.get(e.event_id)!=(e.request_id,e.source,e.relation,e.destination,e.outcome) for e in traversals):
            raise ValueError("unmatched physical receipts")
        rows=[];seen=set();raw=corrected=guard_raw=guard_corrected=guard_shadow=0.;n=0;cal=guard_used=0;route_rows=route_nominal=compute_action_rows=compute_action_nominal=0
        hist=session.history
        for f in hist:
            q=f.request;k=q.source,q.relation;code=planner.link_codes.get(k)
            if code is None or k in seen or l.edge(*k).status=="conflict":continue
            seen.add(k);nominal=int(f.outcome=="traversed" and f.actual==c.proposals[k].target)
            avail=int(f.outcome=="traversed")
            v=(nominal,avail,avail-nominal,min(4.,f.prediction_error),c.costs[k[1]])
            rows.extend(((code.address,v),(code.parent,v)))
            a,b,s=planner.link_predictions.get(k,(_prob(t,k)[0],_prob(t,k)[0],0))
            raw+=(a-nominal)**2;corrected+=(b-nominal)**2;n+=1;cal+=int(s>=MIN_WORLDS)
            candidates=planner.guard_predictions[k]
            chosen=next((v for v in candidates if v[3]),None)
            guard_q=chosen[1] if chosen else a
            guard_raw+=(a-nominal)**2
            guard_corrected+=(guard_q-nominal)**2;guard_used+=int(chosen is not None)
            guard_shadow+=(candidates[0][1]-nominal)**2
            for key,estimate,_,_ in candidates:
                # Match every address to its own prediction issued before any
                # feedback. No in-sample calibration or cross-cell credit.
                rows.append((key,(nominal-a,(a-nominal)**2-(estimate-nominal)**2)))
        by_version={f.request.ledger_version:f for f in hist}
        for key,p,prior,sw,ratio,version,source,relation in planner.compute_receipts:
            # Switch is a computation outcome, not a physical success label.
            rows.extend(((key,(sw,ratio)),(("compute_parent",key[1]),(sw,ratio)),(("compute_global",),(sw,ratio))))
            f=by_version.get(version)
            if f is not None and (f.request.source,f.request.relation)==(source,relation) and l.edge(source,relation).status!="conflict":
                target=c.proposals[source,relation].target
                nom=int(f.outcome=="traversed" and f.actual==target)
                rows.append((("compute_action",)+key[1:],(nom,)));compute_action_rows+=1;compute_action_nominal+=nom
        for key,accepted in planner.route_probes:
            rows.append((("route_probe",)+key[1:],(accepted,)))
        for key,version,source,relation in planner.route_receipts:
            f=by_version.get(version)
            if f is not None and (f.request.source,f.request.relation)==(source,relation) and l.edge(source,relation).status!="conflict":
                nom=int(f.outcome=="traversed" and f.actual==c.proposals[source,relation].target)
                rows.append((("trial",)+key[1:],(nom,)));route_rows+=1;route_nominal+=nom
        # Nominal, observed, contiguous final suffixes only. No blocked,
        # redirected, simulated or merely planned steps enter a route engram.
        end=session.goal_attempts
        if end is not None and end>0:
            suffix=[];dest=session.goal;nodes={dest}
            for f in reversed(hist[:end]):
                q=f.request;k=q.source,q.relation
                if (f.outcome!="traversed" or f.actual!=dest or f.actual!=c.proposals[k].target
                        or q.source in nodes or l.edge(*k).status!="observed"):break
                suffix.insert(0,q.relation);nodes.add(q.source)
                rc=route_code(t,q.source,session.goal)
                key=("route",rc[0],0,0)+tuple(suffix)
                # Structural parameters of each ordered edge, stored separately
                # from contextual route address; no global node IDs.
                path=hist[end-len(suffix):end]
                goal=_unit(c.anchor(session.goal))
                signature=tuple(v for x in path for v in
                    (_dot(_unit(c.anchor(x.request.source)),_unit(c.anchor(x.actual))),
                     _dot(_unit(c.anchor(x.request.source)),goal),_dot(_unit(c.anchor(x.actual)),goal)))
                rows.append((key,rc[1:]+signature))
                dest=q.source
                if len(suffix)>=MAX_ROUTE:break
        batch=_group(rows)
        if len(batch)>MAX_ROWS:raise ValueError("fiber row quota")
        self.batches.append(batch);self.worlds.add(c.world);self.pending=None
        return dict(fiber_rows=n,fiber_raw=raw,fiber_corrected=corrected,fiber_supported=cal,
                    fiber_cells=len(batch),fiber_index_rows=planner.fiber.work,
                    route_feedback=route_rows,route_nominal=route_nominal,compute_action_rows=compute_action_rows,compute_action_nominal=compute_action_nominal,
                    guard_raw=guard_raw,guard_corrected=guard_corrected,guard_shadow=guard_shadow,guard_used=guard_used,
                    credit_labels=len(planner.compute_receipts),
                    credit_brier=sum((p-sw)**2 for _,p,_,sw,*_ in planner.compute_receipts),
                    credit_prior_brier=sum((p-sw)**2 for _,_,p,sw,*_ in planner.compute_receipts))


@dataclass(frozen=True)
class LinkEstimate:
    address:tuple
    worlds:int
    nominal:float
    available:float
    redirect:float
    error:float
    energy:float
    uncertainty:float


@dataclass(frozen=True)
class FiberSnapshot:
    index:object
    routes:object
    work:int

    def estimate(self,code,prior):
        for key in (code.address,code.parent):
            a=self.index.get(key,())
            if len(a)>=MIN_WORLDS:
                # Weakly regularized, bounded correction; actual observations
                # outrank this on-policy marginal, never a path probability.
                p,n=_posterior([v[0] for v in a],prior)
                q=min(1.,max(0.,prior+max(-.20,min(.20,p-prior))))
                mean=tuple(sum(v[i] for v in a)/n for i in range(5))
                # Descriptive between-world standard error (not IID receipts).
                spread=math.sqrt(sum((v[0]-mean[0])**2 for v in a)/max(1,n-1)/n)
                return LinkEstimate(key,n,q,mean[1],mean[2],mean[3],mean[4],spread)
        return None

    def link(self,code,prior):
        e=self.estimate(code,prior)
        return (prior,0) if e is None else (e.nominal,e.worlds)

    def residuals(self,code,prior,supported):
        # Condition on the frozen predictor, not just geometric similarity.
        # Unobserved change of causal law can map identical geometry to
        # incompatible outcomes. Residuals are separated by probability bin.
        b=min(3,int(prior*4));supported=int(supported)
        keys=(("residual",code.relation,_bin(code.sc,.5),_bin(code.tc,.5),b,supported),
              ("residual_parent",code.relation,b,supported))
        out=[]
        for key in keys:
            rows=self.index.get(key,());n=len(rows)
            delta=sum(v[0] for v in rows)/(n+8.)
            q=min(1.,max(0.,prior+max(-.15,min(.15,delta))))
            gains=[v[1] for v in rows];mean=sum(gains)/max(1,n)
            se=math.sqrt(sum((x-mean)**2 for x in gains)/max(1,n-1)/max(1,n))
            # Descriptive, prequential promotion rule, not a significance
            # test or a guarantee of mission-level causal improvement.
            promoted=n>=8 and mean-se>.005
            out.append((key,q,n,promoted))
        return tuple(out)

    def credit(self,key):
        g=self.index.get(("compute_global",),())
        prior,_=_posterior([v[0] for v in g],.15)
        parent=self.index.get(("compute_parent",key[1]),())
        p0,np0=_posterior([v[0] for v in parent],prior)
        a=self.index.get(key,())
        if len(a)<MIN_WORLDS:
            a=parent;p0=prior
        p,n=_posterior([v[0] for v in a],p0)
        ratio,_=_posterior([v[1] for v in a],1.)
        return p,prior,n,ratio


class GeometryCreditPlanner(DeferredEventPlanner):
    def __init__(self,catalog,ticket,snapshot,fiber,*,credit=False,route=False,link=False,guard=True,**kw):
        super().__init__(catalog,ticket,snapshot,**kw)
        self.fiber=fiber;self.credit_enabled=credit;self.route_enabled=route;self.link_enabled=link
        self.link_predictions={};self.link_codes={};self.guard_predictions={};self.compute_receipts=[];self.route_receipts=[]
        self.route_lookups=self.route_candidates=self.route_edges=self.route_hits=0
        self.route_integration_macs=self.route_rejections=self.route_scans=self.route_context_checks=0
        self.route_prefilter_checks=self.route_suppressed=0;self.route_probes=[]
        self.credit_checks=self.credit_suppressed=self.credit_explored=0
        self.fiber_dimensions=0
        # Compute on the frozen ticket, before any real-world feedback.
        risks=dict(self.risks)
        for k in catalog.proposals:
            code=link_code(ticket,k)
            if code is None:continue
            self.link_codes[k]=code
            self.fiber_dimensions+=catalog.bank.dim*6
            p,supported=_prob(ticket,k);q,n=fiber.link(code,p)
            self.link_predictions[k]=(p,q,n)
            candidates=fiber.residuals(code,p,supported);self.guard_predictions[k]=candidates
            if guard:
                promoted=next((v for v in candidates if v[3]),None)
                q,n=(promoted[1],promoted[2]) if promoted else (p,0)
            if link and n>=MIN_WORLDS:
                risks[k]=max(0.,risks[k]+self.risk_weight*math.log(max(.05,p)/max(.05,q)))
        if link:self.risks=MappingProxyType(risks)
        self._credit_pending=None

    def _after_baseline(self,ledger,start,goal,remaining,base):
        why=super()._after_baseline(ledger,start,goal,remaining,base)
        self._credit_pending=None
        if why!="trigger":
            if not (self.credit_enabled and why=="low_value" and
                    int(sha256(f"{self.ticket.scope}:{ledger.version}:probe".encode()).hexdigest()[:8],16)%32==0):
                return why
            self.credit_explored+=1
        a=base.hypotheses[0];e=a.edges[0]
        code=self.link_codes.get((e.source,e.relation))
        if code is None:return why
        rc=route_code(self.ticket,start,goal);self.fiber_dimensions+=self.catalog.bank.dim*12
        # Relative role geometry, first operator, planning depth and risk:
        # never world ID, physical outcome or future hidden graph.
        key=("compute",e.relation,_bin(code.sc,.5),rc[0],min(3,len(a.edges)//2))
        p,prior,n,ratio=self.fiber.credit(key);self.credit_checks+=1
        self._credit_pending=(key,p,prior)
        if self.credit_enabled and why=="trigger" and n>=MIN_WORLDS and p/max(.5,ratio)<.15:
            # Bounded deterministic exploration among eligible opportunities.
            token=f"{self.ticket.scope}:{ledger.version}:rfc12"
            if int(sha256(token.encode()).hexdigest()[:8],16)%8==0:
                self.credit_explored+=1
            else:
                self.credit_suppressed+=1;return "learned_low_credit"
        return "trigger"

    def _route_bound(self,ledger,start,goal,scan_budget,use_potential,energy,unknown,cost,unknown_penalty):
        h,scans,hit=self._potential(ledger,goal,scan_budget,use_potential)
        return start in h and abs(energy-h[start])<=1e-9,scans,hit

    def _recall(self,ledger,start,goal,budget,state,start_radius,unknown_penalty,use_potential):
        c=self.catalog;self.route_lookups+=1
        rc=route_code(self.ticket,start,goal);self.fiber_dimensions+=c.bank.dim*6
        # Address uses invariant source-to-goal relation, contextual projections
        # select within the bounded bucket. No scan over nodes or global memory.
        keys=self.fiber.routes.get(rc[0],())
        selected=[]
        for k in keys:
            vals=self.fiber.index[k];self.route_context_checks+=len(vals)
            # Context remains a separate continuous fiber, not an address
            # that fragments the stable route representation.
            near=tuple(v for v in vals if abs(v[0]-rc[1])+abs(v[1]-rc[2])<=1.)
            if len(near)<3:continue
            word=k[4:]
            trials=self.fiber.index.get(("route_probe",)+k[1:],())
            if (len(trials)>=4 and sum(v[0] for v in trials)/len(trials)<.35 and
                    int(sha256(f"{self.ticket.scope}:{ledger.version}:{k}:route".encode()).hexdigest()[:8],16)%8!=0):
                self.route_suppressed+=1;continue
            self.route_prefilter_checks+=1
            q=c.proposals[start,word[0]]
            ev=ledger.edge(start,word[0])
            if q.target is None or (ev is not None and (ev.status!="observed" or ev.destination!=q.target)):continue
            progress=_dot(_unit(c.anchor(q.target)),_unit(c.anchor(goal)))
            self.fiber_dimensions+=c.bank.dim*3
            error=abs(progress-sum(v[4] for v in near)/len(near))
            if error>.12:continue
            selected.append((k,near,error))
        # One structurally promising route per decision, then baseline. This
        # prevents many cache misses from becoming a second expensive planner.
        selected.sort(key=lambda kv:(kv[2],-len(kv[1]),len(kv[0]),kv[0]))
        used=generated=expansions=scans=0;hit=False
        for key,vals,_ in selected[:1]:
            word=key[4:]
            trials=self.fiber.index.get(("trial",)+key[1:],())
            if (len(vals)<3
                    or len(word)>budget.max_steps or len(word)<2
                    or (len(trials)>=2 and sum(x[0] for x in trials)/len(trials)<.75)):continue
            self.route_candidates+=1
            if expansions+len(word)>budget.max_expansions or generated+len(word)+1>budget.max_generated:break
            edges=[];node=start;seen={node};energy=risk=cost=0.;unknown=0
            generated+=1
            for i,r in enumerate(word):
                generated+=1;expansions+=1;self.route_edges+=1
                # Lookup only one relation; no fabricated graph arcs.
                ev=ledger.edge(node,r);p=c.proposals[node,r]
                if ev is not None:
                    if ev.status!="observed":break
                    dest=ev.destination;observed=True;events=ev.event_ids
                else:
                    dest=p.target;observed=False;events=()
                if dest is None or dest in seen or dest!=p.target:break
                from recurrent_planning import PlanEdge
                code=self.link_codes[node,r]
                signature=(code.st,_dot(_unit(c.anchor(node)),_unit(c.anchor(goal))),
                           _dot(_unit(c.anchor(dest)),_unit(c.anchor(goal))))
                self.fiber_dimensions+=c.bank.dim*4
                if any(abs(x-sum(v[2+3*i+j] for v in vals)/len(vals))>.20 for j,x in enumerate(signature)):break
                energy+=c.costs[r];unknown+=int(not observed)
                if unknown>budget.max_unknown or energy>budget.max_energy:break
                if not observed:
                    prior=self.snapshot.failure(self.ticket,(node,r),calibrate=self.calibrate)[0]
                    q,n=self.fiber.link(code,1-prior)
                    # Evidence is conservative: never lower the memory-free
                    # risk for bypass; increased risk can veto this route.
                    risk+=max(prior,1-q);cost+=self.risks[node,r]
                edges.append(PlanEdge(node,r,dest,"observed" if observed else "geometric_candidate",events))
                node=dest;seen.add(node)
            if len(edges)!=len(word) or node!=goal or risk>.85:
                self.route_rejections+=1;self.route_probes.append((key,0));continue
            # Relaxed directed energy lower bound from RFC05. This certifies
            # energy optimality in the current hypothesis graph, not safety or
            # optimal risk-weighted cost. Charge even rejected potential work.
            certified,s,hc=self._route_bound(ledger,start,goal,budget.max_potential_scans-scans,
                                               use_potential,energy,unknown,cost,unknown_penalty)
            scans+=s;hit|=hc
            if not certified:
                self.route_rejections+=1;self.route_probes.append((key,0));continue
            integ=integrate_path(c,state,start_radius,edges,budget.max_integration_macs-used)
            used+=integ.macs
            if integ.prefix!=len(edges):self.route_rejections+=1;self.route_probes.append((key,0));continue
            path=PathHypothesis(tuple(edges),energy+unknown_penalty*unknown+cost,energy,unknown,integ,
                                "evidence_path" if not unknown else "geometric_candidate",c.scope,ledger.version)
            self.route_hits+=1;self.route_probes.append((key,1));self.route_receipts.append((key,ledger.version,start,word[0]))
            self.route_integration_macs+=used;self.route_scans+=scans
            return SearchResult("plan",(path,),expansions,generated,scans,hit,used,False,1)
        self.route_integration_macs+=used;self.route_scans+=scans
        return SearchResult("no_candidate",(),expansions,generated,scans,hit,used,False,0)

    def search(self,ledger,start,goal,*,alternatives=2,allow_unknown=True,**kw):
        if alternatives!=1 or not allow_unknown:
            return TicketRiskPlanner.search(self,ledger,start,goal,alternatives=alternatives,allow_unknown=allow_unknown,**kw)
        budget=kw.pop("budget",SearchBudget());c=self.catalog
        self._check(ledger)
        if start not in c.positions or goal not in c.positions:raise ValueError("invalid endpoints")
        state=np.asarray(kw.get("state",c.anchor(start)) if kw.get("state") is not None else c.anchor(start),dtype=float)
        radius=kw.get("start_radius",0.);penalty=kw.get("unknown_penalty",.75)
        # Preserve base planner input checks even on shortcut.
        if (state.shape!=(c.bank.dim,) or not np.isfinite(state).all() or not math.isfinite(radius) or radius<0
                or not math.isfinite(penalty) or penalty<0 or np.linalg.norm(state-c.anchor(start))>radius+c.slack):
            raise ValueError("invalid planning state")
        memo=None
        if self.route_enabled and start!=goal and not self.monitor.update(ledger):
            memo=self._recall(ledger,start,goal,budget,state,radius,penalty,kw.get("use_potential",True))
            if memo.hypotheses:return memo
            budget=_remaining(budget,memo)
        base=TicketRiskPlanner.search(self,ledger,start,goal,alternatives=1,allow_unknown=True,budget=budget,**kw)
        remaining=_remaining(budget,base)
        why=self._after_baseline(ledger,start,goal,remaining,base);self.event_reasons[why]+=1
        if why!="trigger":return _merge(base,memo)
        self.events+=1;self._last_event_version=ledger.version
        more=TicketRiskPlanner.search(self,ledger,start,goal,alternatives=2,allow_unknown=True,budget=remaining,**kw)
        self.event_expansions+=more.expansions;self.event_macs+=more.integration_macs
        a=base.hypotheses[0];selected=None
        if len(more.hypotheses)>=2:self.opportunities+=1
        for b in more.hypotheses:
            if not b.edges or b.edges[0].relation==a.edges[0].relation or b.integration.prefix!=len(b.edges):continue
            extra=max(0.,b.energy-a.energy)
            if (self.planned_extra+extra>self.extra_energy+1e-10 or b.cost>a.cost+.75+1e-10
                    or b.unknown>a.unknown+1):continue
            if self.ticket.snapshot.expert_id is None and extra>1e-10:continue
            if self._path_risk(b)>self._path_risk(a)+self.risk_slack:
                self.risk_rejections+=1;continue
            self.scored+=2
            if self._value(ledger,b)<=self._value(ledger,a)+self.min_gain:continue
            selected=b;self.switches+=1;self.event_switches+=1;self.planned_extra+=extra;break
        if self._credit_pending is not None:
            key,p,prior=self._credit_pending
            choice=(selected or a).edges[0]
            self.compute_receipts.append((key,p,prior,int(selected is not None),
                                          min(16.,more.integration_macs/max(1,base.integration_macs)),
                                          ledger.version,choice.source,choice.relation))
        result=_merge(replace(base,hypotheses=(selected,a) if selected is not None else base.hypotheses),more)
        return _merge(result,memo)


def _remaining(b,r):
    return replace(b,max_expansions=max(0,b.max_expansions-r.expansions),
                   max_generated=max(0,b.max_generated-r.generated),
                   max_potential_scans=max(0,b.max_potential_scans-r.potential_scans),
                   max_integration_macs=max(0,b.max_integration_macs-r.integration_macs))


def _merge(a,b):
    if b is None:return a
    return replace(a,expansions=a.expansions+b.expansions,generated=a.generated+b.generated,
                   potential_scans=a.potential_scans+b.potential_scans,
                   integration_macs=a.integration_macs+b.integration_macs,
                   bounded=a.bounded or b.bounded,potential_cache_hit=a.potential_cache_hit or b.potential_cache_hit,
                   frontier_peak=max(a.frontier_peak,b.frontier_peak))
