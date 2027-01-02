"""Experimental causal event lattice, no persistent HKB or stock mutations.

The requested quantum is frozen from FIT. Live refusal is mandatory; neither
control doses nor future branch outcomes are inputs to the candidate.
"""
from collections import Counter, defaultdict
import numpy as np
from agn10d_eligibility import EventEpisode, MATCH_TOL, MAX_GAP
from agn10c_temporal import zero_report, ACTION_TICKS, HORIZON, DOSE
from agn10_manifold import EPS, TURNS
from agn10b_transport import activation, metric_step
from schedule_lock import exact_chord, EventDoseSchedule

TRAIN=(1,2)
CHECK=(7,22)
LEVELS=(.025,.05)
PROBE_DOSE=.10
ARMS=("base","temporal","local_trace","no_trace","spread","pulse","pullback","metric")
SAME_TIME=("local_trace","no_trace","spread","pullback","metric")

def cosine(a,b):
    return float(a@b/max(EPS,np.linalg.norm(a)*np.linalg.norm(b)))

def confidence(q):
    return abs(q)>max(EPS,.05*np.max(abs(q),initial=0.))

class Samples:
    """Isolated source pulse, strictly later, paired physical measurements.

    Signed destination cells are kept separate. No significance claim from
    correlated cells; training and validation phase strata must each support
    a positive lower envelope. Observed harm is retained even on failed fits.
    """
    def __init__(self):
        self.rows=defaultdict(list);self.harm={};self.pulses=0;self.pairs=0
    def observe(self,phase,source,base,other,receipt,atoms):
        events=[r for r in receipt["actions"] if r["dose"]>EPS]
        if not events:return
        if len(events)!=1 or events[0]["zone"]!=source:raise RuntimeError("non-isolated probe")
        r=events[0];t=r["step"];dose=r["dose"];self.pulses+=1
        src=base[t]["events"].get(source)
        if src is None:return
        for lag in range(1,min(MAX_GAP,HORIZON-1-t)+1):
            for dest,x in base[t+lag]["events"].items():
                if dest==source:continue
                y=other[t+lag]["events"].get(dest)
                if y is None:continue
                px,py=x.get("point"),y.get("point")
                if px is None or py is None:continue
                q=atoms[dest].receiver.respond(x["feature"])
                qy=atoms[dest].receiver.respond(y["feature"])
                if min(cosine(x["feature"],y["feature"]),cosine(src["feature"],x["feature"]))<=.8:continue
                self.pairs+=1
                width=px.width
                delta=(y["margin"]-x["margin"])/width/dose
                shared=x["open"]&y["open"]&px.cert&py.cert
                valid=shared&confidence(q)&(q*qy>0)
                for i in np.flatnonzero(valid):
                    k=(source,dest,lag,int(i),int(np.sign(q[i])))
                    self.rows[k].append((phase,float(np.sign(q[i])*delta[i])))
                protected=atoms[dest].risk|(atoms[dest].role&(~confidence(q)|(q*x["margin"]>=0)))
                # Do not discard observed erosion merely because a contact
                # later closed. Harm is an empirical envelope, not a proof.
                harm=np.where(protected,np.maximum(0.,-np.sign(x["margin"])*delta),0.)
                k=(source,dest);self.harm[k]=np.maximum(self.harm.get(k,np.zeros_like(q)),harm)
    def fit(self):
        edges={}
        for (src,dst,lag,cell,sign),rows in self.rows.items():
            strata={ph:[v for p,v in rows if p==ph] for ph in TRAIN+CHECK}
            if not all(strata.values()):continue
            lower=min(float(np.quantile(v,.2)) for v in strata.values())
            if lower>1e-5:edges[(src,dst,lag,cell,sign)]=min(.50,lower*PROBE_DOSE)
        return Graph(edges,self.harm),dict(isolated_pulses=self.pulses,paired_remote_events=self.pairs,
            observed_signed_cells=len(self.rows),qualified_signed_cells=len(edges),
            qualified_edges=len({k[:2] for k in edges}),hazard_edges=sum(bool(np.any(v>1e-8)) for v in self.harm.values()),
            hazard_cells=sum(int((v>1e-8).sum()) for v in self.harm.values()))

class Graph:
    def __init__(self,edges=None,harm=None):
        self.edges=dict(edges or {});self.harm={k:np.asarray(v,float).copy() for k,v in (harm or {}).items() if np.any(v>1e-8)}
        self.by_dest=defaultdict(list)
        for k,v in self.edges.items():self.by_dest[k[1]].append((k,v))
    def modulation(self,z,step,q,feature,active,settled):
        bonus=np.zeros_like(q)
        for (src,dst,lag,i,sign),weight in self.by_dest[z]:
            past=settled.get((src,step-lag))
            if past is None or not 1<=lag<=MAX_GAP or step-lag<0:continue
            dose,f=past
            if dose<=EPS or cosine(f,feature)<=.8 or not active[i] or np.sign(q[i])!=sign:continue
            bonus[i]=max(bonus[i],weight*min(1.,dose/PROBE_DOSE))
        return bonus

class RemoteReserve:
    """Shared across controls. Cumulative predicted erosion is not refunded.
    Remote values are updated only from actually settled previous ticks.
    Unseen measured hazard is a veto, not a fabricated infinite reserve.
    """
    def __init__(self,graph):
        self.graph=graph;self.available={};self.spent={}
    def settle(self,z,margin,width,protect):
        reserve=np.where(protect,.5*np.maximum(0.,abs(margin)-2e-6)/width,np.inf)
        self.available[z]=np.minimum(self.available.get(z,np.full_like(reserve,np.inf)),reserve)
    def prepare(self,source,dose):
        debits={}
        for (s,z),rate in self.graph.harm.items():
            if s!=source:continue
            harm=rate*dose
            if z not in self.available:return None
            spent=self.spent.get(z,np.zeros_like(harm))
            if np.any(spent+harm>self.available[z]+1e-8):return None
            debits[z]=harm
        return debits
    def commit(self,debits):
        for z,h in debits.items():self.spent[z]=self.spent.get(z,np.zeros_like(h))+h

class LatticeEpisode(EventEpisode):
    def __init__(self,specs,arm,quantum,graph=None,operator="pullback"):
        if quantum not in LEVELS and quantum!=PROBE_DOSE:raise ValueError("unregistered lattice")
        if operator not in ("pullback","metric"):raise ValueError("operator")
        # This research has no persistent admission path. Existing skills
        # are not silently reinterpreted with a new scheduling contract.
        if any(s.stable.atoms for s in specs):raise ValueError("single-skill research only")
        super().__init__(specs,arm,reach_scale=0.)
        self.graph=graph or Graph();self.remote=RemoteReserve(self.graph)
        self.quantum=quantum;self.operator=operator
        self.settled={};self.remote_pending={}
        self.probe=int(arm[5:]) if arm.startswith("probe") else None
        if arm not in ARMS and self.probe is None:raise ValueError("arm")
        for row in self.traces:
            for t in row:t.enabled=arm in ("temporal","local_trace","pullback","metric")
    def transport(self,p,z,step,kernel):
        s=self.specs[z];a=s.atom
        if a is None:return p,[]
        t=self.traces[z][0];q=a.receiver.respond(p.feature);act=activation(q)
        carry=t.antecedent(q,p.feature,step,p.opened&p.cert)
        # IMPORTANT: all schedules, even a zero/off/release event, exercise
        # the same protection transition before any early return.
        ledger=self.ledgers[z];tube=ledger.prepare(p,q,a.risk,a.role)
        self.pending.append((z,p.width,p.opened&p.cert))
        self.remote_pending[z]=(step,p.feature.copy(),p.width.copy(),ledger.protected.copy())
        report=zero_report("inactive")|t.stats|dict(risk_debit=0.,remote_risk_debit=0.,protected=int(ledger.protected.sum()),
            guard_updated=True,trace_active=int(np.count_nonzero(carry)),target_dose=0.,graph_used=0,matched=True)
        def done(reason,**kw):
            r=report|dict(reason=reason)|kw
            self.records.append(dict(zone=z,atom=0,step=step,mode=self.arm,**r))
            return p,[r]
        if step>=ACTION_TICKS:return done("release")
        if not a.receiver.rank:return done("zero_rank")
        if act<=EPS:return done("zero_response")
        if p.metabolic<.05:return done("metabolic")
        pulse=self.arm=="pulse" or self.probe is not None
        if (pulse and t.calls) or (not pulse and t.calls>=2) or (self.probe is not None and z!=self.probe):return done("schedule_off")
        target_dose=self.quantum*(1 if self.probe is not None or not pulse else 2)
        report.update(target_dose=target_dose,matched=False,offered=target_dose)
        f=tube.fiber;j=p.jacobian();remain=t.remaining
        if not f.active or p.scale<=EPS:return done("support")
        if remain<target_dose+2e-6:return done("budget")
        mean=tube.mean;gap=np.maximum(0.,-np.sign(q)*mean)/p.width
        target=confidence(q)&f.free&(j>EPS)&(gap>0)
        if not target.any():return done("aligned_or_closed")
        max_chord=min(tube.max_chord(TURNS[0],act),(remain-2e-6)/p.scale)
        diag=np.zeros(len(q));diag[f.ids]=np.maximum(0.,1-np.sum(f.U**2,axis=1)-f.axis[f.ids]**2)
        reach=j*max_chord*np.sqrt(diag)
        peak=np.max(np.asarray(kernel,float)[:HORIZON-step],axis=0)
        if peak.shape!=q.shape or not np.isfinite(peak).all() or np.any(peak<1-1e-9):raise ValueError("carry envelope")
        report.update(target=int(target.sum()),one_tick_reachable=int((target&(gap<=reach)).sum()),
                      temporal_reachable=int((target&(gap<=reach)).sum()))
        temporal=self.arm in ("temporal","local_trace","no_trace","pullback","metric")
        bonus=self.graph.modulation(z,step,q,p.feature,target,self.settled) if self.arm in ("temporal","pullback","metric") else np.zeros_like(q)
        report["graph_used"]=int(np.count_nonzero(bonus))
        near=np.exp(-.5*(gap/(reach+1.))**2)
        mod=np.where(target,(.2+.8*near)*(1.+.5*carry+bonus),.10) if temporal else np.ones_like(q)
        eff=q*p.weights*mod
        solver=self.operator if self.arm in ("temporal","local_trace","no_trace") else ("metric" if self.arm=="metric" else "pullback")
        # Raw geometric controls are strong direct constrained optimization.
        if self.arm in ("spread","pulse") or self.probe is not None:solver="metric"
        if solver=="metric":x,info=metric_step(f,j,eff);w=f.steer(x);report["max_constraint_error"]=info["constraint_error"]
        else:w=f.steer(j*eff)
        report["solver"]=solver
        if w is None:return done("direction")
        debit=self.remote.prepare(z,target_dose+MATCH_TOL)
        if debit is None:return done("remote_risk")
        veto=False
        def accept(d,y,cost):
            nonlocal veto
            delta=(np.asarray(p.expected(y),float)-mean)/p.width
            utility=float((q*p.weights)@delta)
            if utility<=1e-10 or float((q*p.weights*target)@delta)<=1e-10:return None
            harm=ledger.debit(tube,y,peak)
            if harm is None:veto=True;return None
            return utility,harm
        best=exact_chord(tube,w,target_dose,max_chord,remain,accept)
        if best is None:return done("trajectory_risk" if veto else "unmatched_feasible_dose")
        cost=best["cost"];utility,harm=best["evidence"]
        t.charge(cost);ledger.commit(harm);self.remote.commit(debit)
        p=p.with_direction(best["direction"])
        return done("active",dose=cost,matched=True,utility=utility,risk_debit=float(harm.sum()),
                    remote_risk_debit=sum(float(h.sum()) for h in debit.values()))
    def settle(self,events):
        super().settle(events)
        for z,(step,feature,width,protect) in self.remote_pending.items():
            e=events[z]
            self.remote.settle(z,e["margin"],width,protect)
            r=next(r for r in reversed(self.records) if r["zone"]==z)
            if r["dose"]>EPS:self.settled[(z,step)]=(r["dose"],feature)
        self.remote_pending.clear()

def match(a,b,timing):
    x,y=EventDoseSchedule.from_receipt(a),EventDoseSchedule.from_receipt(b)
    if set(x.atom_totals)!=set(y.atom_totals):raise ValueError("atom identities")
    atom=max((abs(x.atom_totals[k]-y.atom_totals[k]) for k in x.atom_totals),default=0.)
    event=max((abs(x.entries.get(k,0.)-y.entries.get(k,0.)) for k in set(x.entries)|set(y.entries)),default=0.)
    total=abs(a["total_dose"]-b["total_dose"])
    positive=min(a["total_dose"],b["total_dose"])>MATCH_TOL
    return dict(exact=bool(max(atom,total)<=MATCH_TOL and (not timing or event<=MATCH_TOL)),
        positive=bool(positive),atom_error=atom,event_error=event,total_error=total)

def comparison(panel,reference="temporal"):
    controls=[a for a in ARMS[1:] if a!=reference]
    totals={a:dict(pairs=0,exact=0,positive=0,exact_positive=0,max_event_error=0.,max_atom_error=0.) for a in controls}
    groups=[];active=0;positive_paths=0
    for s in panel["sessions"]:
        all_exact=True;any_positive=False
        for i,ref in enumerate(s["costs"][reference]):
            live=ref["total_dose"]>MATCH_TOL;any_positive|=live;positive_paths+=int(live)
            for a in controls:
                d=match(ref,s["costs"][a][i],a!="pulse" and reference!="pulse");b=totals[a]
                b["pairs"]+=1;b["exact"]+=int(d["exact"]);b["positive"]+=int(d["positive"])
                b["exact_positive"]+=int(d["positive"] and d["exact"])
                for key in ("event","atom"):b["max_"+key+"_error"]=max(b["max_"+key+"_error"],d[key+"_error"])
                all_exact&=d["exact"]
        active+=int(any_positive)
        if all_exact and any_positive:groups.append((s["phase"],s["group"]))
    return dict(arms=totals,active_groups=active,matched_groups=len(groups),positive_paths=positive_paths,
        phases=len({ph for ph,_ in groups}),all_exact=bool(active and all(x["exact"]==x["pairs"] for x in totals.values())))
