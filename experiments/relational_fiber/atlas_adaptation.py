"""RFC13: frozen structural facets, independently calibrated contextual
operators and previous-world arbitration. Evidence never changes a live ticket.
"""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from emergent_roles import _frozen
from semantic_atlas import _data,fit_fixed,restore_atlas,_json,_unique,MAX_RECORDS,_id,_stats,_ridge,FacetModel

MAX_EXPERTS=4
MAX_WORLDS=4096
MAX_EVENTS=65536
MAX_CHECKPOINT_BYTES=16*1024*1024


@dataclass(frozen=True)
class RefitResult:
    model:object
    parent_digest:str
    accepted:bool
    parent_loss:float
    candidate_loss:float
    null_loss:float
    train_worlds:int
    calibration_worlds:int


def refit_operator(parent,train,calibration,*,margin=.10,reg=.02):
    """Reuse exact facets; learn only contextual predictor parameters.
    Distinct train/calibration worlds. A refit is a competing snapshot;
    rejection preserves parent. No evaluation-world updates or forced switch.
    """
    s=parent.schema
    if not 0<margin<1:raise ValueError("invalid calibration margin")
    _,y,w,tw,te=_data(s,train);_,cy,cw,aw,ae=_data(s,calibration)
    if tw&aw or te&ae or y.shape[1]!=cy.shape[1] or y.shape[1]!=len(parent.target_center):
        raise ValueError("overlapping or incompatible calibration")
    model=fit_fixed(s,parent.role_snapshot,train,parent.facets,reg=reg)
    def score(m):
        p=np.asarray([m.predict_code(tuple(r.code[i] for i in m.facets)) for r in calibration])
        return float(cw@np.mean((p-cy)**2,axis=1))
    old,new=score(parent),score(model)
    null=float(cw@np.mean((cy-(w@y))**2,axis=1))
    ok=bool(new<(1-margin)*old and new<(1-margin)*null)
    return RefitResult(model,parent.checkpoint()[1],ok,old,new,null,len(tw),len(aw))


@dataclass(frozen=True)
class AtlasTicket:
    world:str
    store_digest:str
    events:tuple
    active:int|None
    snapshots:tuple
    predictions:tuple
    pair_products:int
    facets:tuple
    codes:np.ndarray

    @property
    def prediction(self):
        return None if self.active is None else self.predictions[self.active]


class AtlasPortfolio:
    """Bounded immutable operators; shared union of facets. Shadow evaluation
    from genuine post-issue evidence per event; one vote per closed world.
    Promotion confirms on two recent independent worlds, not one row.
    """
    def __init__(self,parent,*,margin=.10,confirmation=2):
        if not 0<margin<1 or type(confirmation) is not int or not 2<=confirmation<=8:
            raise ValueError("invalid arbitration configuration")
        self.models=(parent,);self.digests=(parent.checkpoint()[1],)
        self.active=0;self.margin=margin;self.confirmation=confirmation
        self.votes=deque(maxlen=confirmation);self.worlds=set();self.events=set()
        self.pending=None;self.suspended=False

    def add(self,result):
        if self.pending is not None:raise ValueError("cannot add to live ticket")
        if (not isinstance(result,RefitResult) or not result.accepted or result.parent_digest not in self.digests
                or result.train_worlds<3 or result.calibration_worlds<3 or not 0<=result.candidate_loss<min(result.parent_loss,result.null_loss)):
            raise ValueError("uncalibrated operator")
        model=result.model;parent=self.models[self.digests.index(result.parent_digest)]
        if (len(self.models)>=MAX_EXPERTS or model.schema!=parent.schema or model.role_snapshot!=parent.role_snapshot
                or model.facets!=parent.facets or len(model.target_center)!=len(parent.target_center)):
            raise ValueError("incompatible refit")
        digest=model.checkpoint()[1]
        if digest in self.digests:raise ValueError("duplicate operator")
        self.models=self.models+(model,);self.digests=self.digests+(digest,);self.votes.clear()
        return digest

    def issue(self,store,bindings):
        bindings=tuple(bindings);world=store.world
        events=tuple(b.event for b in bindings)
        if (self.pending is not None or world in self.worlds or len(self.worlds)>=MAX_WORLDS
                or not 1<=len(events)<=MAX_RECORDS or len(set(events))!=len(events) or set(events)&self.events
                or len(self.events)+len(events)>MAX_EVENTS):
            raise ValueError("fresh nonempty portfolio world required")
        schema=self.models[0].schema;common=tuple(sorted({i for m in self.models for i in m.facets}))
        column={f:j for j,f in enumerate(common)}
        ix=schema.indices(common)
        codes=np.asarray([schema._encode_indices(store,b,ix) for b in bindings],dtype=float)
        predictions=[]
        for m in self.models:
            x=codes[:,[column[i] for i in m.facets]]
            p=((x*schema.step-m.center)/m.scale@m.weights)*m.target_scale+m.target_center
            predictions.append(_frozen(p))
        t=AtlasTicket(world,store.digest,events,None if self.suspended else self.active,
                      self.digests,tuple(predictions),len(bindings)*len(common),common,_frozen(codes))
        self.pending=t
        return t

    def observe(self,ticket,outcomes):
        if ticket is not self.pending or set(outcomes)!=set(ticket.events):raise ValueError("unmatched portfolio receipts")
        y=np.asarray([outcomes[e] for e in ticket.events],dtype=float)
        if y.shape!=ticket.predictions[0].shape or not np.isfinite(y).all():raise ValueError("invalid actual future")
        losses=tuple(float(np.mean((p-y)**2)) for p in ticket.predictions)
        # Compare with each expert's frozen null; suspension only if every
        # expert is worse than its own null. One failed world isn't enough.
        nulls=tuple(float(np.mean((y-m.target_center)**2)) for m in self.models)
        best=min(range(len(losses)),key=lambda i:(losses[i],i))
        preferred=best if best!=self.active and losses[best]<(1-self.margin)*losses[self.active] else self.active
        failed=all(l>=n for l,n in zip(losses,nulls))
        self.votes.append((preferred,failed))
        if len(self.votes)==self.confirmation:
            if len({v for v,_ in self.votes})==1:self.active=self.votes[-1][0]
            if all(f for _,f in self.votes):self.suspended=True
            elif not any(f for _,f in self.votes):self.suspended=False
        self.worlds.add(ticket.world);self.events.update(ticket.events);self.pending=None
        return dict(world=ticket.world,issued=ticket.active,losses=losses,nulls=nulls,
                    next=self.active,suspended=self.suspended,pair_products=ticket.pair_products)

    def checkpoint(self):
        if self.pending is not None:raise ValueError("live atlas ticket")
        p=dict(version=1,role_snapshot=self.models[0].role_snapshot,models=[json.loads(m.checkpoint()[0]) for m in self.models],
               active=self.active,suspended=self.suspended,margin=self.margin,confirmation=self.confirmation,
               votes=[list(v) for v in self.votes],worlds=sorted(self.worlds),events=sorted(self.events))
        digest=sha256(_json(p)).hexdigest();blob=_json(dict(payload=p,sha256=digest))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("atlas portfolio checkpoint budget")
        return blob,digest


def restore_portfolio(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("portfolio checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("portfolio envelope")
    p=env["payload"];digest=sha256(_json(p)).hexdigest()
    keys={"version","role_snapshot","models","active","suspended","margin","confirmation","votes","worlds","events"}
    if (type(p) is not dict or set(p)!=keys or expected_digest!=digest or env["sha256"]!=digest
            or type(p["version"]) is not int or p["version"]!=1 or p["role_snapshot"]!=role_snapshot
            or type(p["models"]) is not list or not 1<=len(p["models"])<=MAX_EXPERTS):
        raise ValueError("portfolio scope or digest mismatch")
    models=tuple(restore_atlas(_json(m),expected_digest=m["sha256"],role_snapshot=role_snapshot) for m in p["models"])
    m=models[0];portfolio=AtlasPortfolio(m,margin=p["margin"],confirmation=p["confirmation"])
    digests=tuple(x.checkpoint()[1] for x in models)
    if (len(set(digests))!=len(models) or any(x.schema!=m.schema or x.facets!=m.facets or
            len(x.target_center)!=len(m.target_center) for x in models)
            or type(p["active"]) is not int or not 0<=p["active"]<len(models)
            or type(p["suspended"]) is not bool or type(p["votes"]) is not list or len(p["votes"])>portfolio.confirmation):
        raise ValueError("portfolio state mismatch")
    def ids(values,maximum):
        if (type(values) is not list or len(values)>maximum or not all(_id(x) for x in values)
                or len(set(values))!=len(values)):raise ValueError("invalid portfolio replay guard")
        return set(values)
    portfolio.models=models;portfolio.digests=digests
    portfolio.active=p["active"];portfolio.suspended=p["suspended"]
    portfolio.worlds=ids(p["worlds"],MAX_WORLDS);portfolio.events=ids(p["events"],MAX_EVENTS)
    if len(portfolio.events)<len(portfolio.worlds):raise ValueError("invalid replay counts")
    for v in p["votes"]:
        if (type(v) is not list or len(v)!=2 or type(v[0]) is not int
                or not 0<=v[0]<len(models) or type(v[1]) is not bool):raise ValueError("invalid vote")
        portfolio.votes.append(tuple(v))
    if len(portfolio.votes)>len(portfolio.worlds) or portfolio.checkpoint()!=(blob,digest):
        raise ValueError("noncanonical portfolio")
    return portfolio


class CompactAtlasPlasticity:
    """Autonomous, bounded refit after actual all-expert failure.
    Store compact quantized facets + observed futures, not recalc dense Gram.
    Candidate fit and confirmation use disjoint failed world groups; discard
    the block after every proposal (accepted or rejected), so calibration
    worlds never repeatedly promote new proposals.
    """
    def __init__(self,portfolio,*,train_worlds=4,cal_worlds=3,max_rows=256,margin=.10,reg=.02):
        if (type(train_worlds) is not int or type(cal_worlds) is not int
                or not 3<=train_worlds<=16 or not 3<=cal_worlds<=8
                or type(max_rows) is not int or not 1<=max_rows<=MAX_RECORDS
                or not 0<margin<1 or not math.isfinite(reg) or reg<=0):
            raise ValueError("invalid bounded compact plasticity")
        self.portfolio=portfolio;self.train_worlds=train_worlds;self.cal_worlds=cal_worlds
        self.max_rows=max_rows;self.margin=margin;self.reg=reg;self.failed=[];self.proposals=0;self.births=0

    def issue(self,store,bindings):return self.portfolio.issue(store,bindings)

    def observe(self,ticket,outcomes):
        rec=self.portfolio.observe(ticket,outcomes)
        failed=all(l>=n for l,n in zip(rec["losses"],rec["nulls"]))
        proposal=None
        if not failed or len(self.portfolio.models)>=MAX_EXPERTS:
            self.failed.clear()
        else:
            parent=self.portfolio.models[0]
            col={f:j for j,f in enumerate(ticket.facets)}
            ix=[col[i] for i in parent.facets]
            n=min(self.max_rows,len(ticket.events))
            # Explicit bound; deterministic prefix chosen without outcome.
            x=ticket.codes[:n,ix];y=np.asarray([outcomes[e] for e in ticket.events[:n]],dtype=float)
            self.failed.append((ticket.world,_frozen(x),_frozen(y)))
            if len(self.failed)==self.train_worlds+self.cal_worlds:
                proposal=self._propose(parent)
                self.failed.clear();self.proposals+=1
                if proposal.accepted:self.portfolio.add(proposal);self.births+=1
        return {**rec,"failed_all":failed,"refit_proposed":proposal is not None,
                "refit_promoted":bool(proposal and proposal.accepted),
                "refit_parent_loss":proposal.parent_loss if proposal else None,
                "refit_candidate_loss":proposal.candidate_loss if proposal else None,
                "experts":len(self.portfolio.models),"buffered_worlds":len(self.failed)}

    def _propose(self,parent):
        tr=self.failed[:self.train_worlds];ca=self.failed[self.train_worlds:]
        if len({w for w,_,_ in tr+ca})!=len(tr)+len(ca):raise RuntimeError("replayed compact world")
        def data(rows):
            x=np.vstack([q for _,q,_ in rows])*parent.schema.step
            y=np.vstack([v for _,_,v in rows])
            w=np.concatenate([np.full(len(q),1/(len(rows)*len(q))) for _,q,_ in rows])
            return x,y,w
        x,y,w=data(tr);v,z,u=data(ca)
        xm,xs=_stats(x,w);ym,ys=_stats(y,w)
        coef=_ridge((x-xm)/xs,(y-ym)/ys,w,tuple(range(len(parent.facets))),self.reg)
        candidate=FacetModel(parent.schema,parent.role_snapshot,parent.facets,xm,xs,ym,ys,coef,0.,0.,0.,False)
        def loss(m):
            p=((v-m.center)/m.scale@m.weights)*m.target_scale+m.target_center
            return float(u@np.mean((p-z)**2,axis=1))
        old=min(loss(m) for m in self.portfolio.models)
        new=loss(candidate);null=float(u@np.mean((z-ym)**2,axis=1));ok=bool(new<(1-self.margin)*min(old,null))
        return RefitResult(candidate,parent.checkpoint()[1],ok,old,new,null,len(tr),len(ca))

    def checkpoint(self):
        blob,_=self.portfolio.checkpoint()
        p=dict(version=1,portfolio=json.loads(blob),train_worlds=self.train_worlds,cal_worlds=self.cal_worlds,
               max_rows=self.max_rows,margin=self.margin,reg=self.reg,proposals=self.proposals,births=self.births,
               failed=[[w,x.tolist(),y.tolist()] for w,x,y in self.failed])
        digest=sha256(_json(p)).hexdigest();blob=_json(dict(payload=p,sha256=digest))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("compact plasticity checkpoint bound")
        return blob,digest


def restore_compact_plasticity(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("compact checkpoint bound")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("compact checkpoint envelope")
    p=env["payload"];digest=sha256(_json(p)).hexdigest()
    keys={"version","portfolio","train_worlds","cal_worlds","max_rows","margin","reg","proposals","births","failed"}
    if (type(p) is not dict or set(p)!=keys or expected_digest!=digest or env["sha256"]!=digest
            or type(p["version"]) is not int or p["version"]!=1):
        raise ValueError("compact checkpoint digest/schema")
    q=p["portfolio"];portfolio=restore_portfolio(_json(q),expected_digest=q["sha256"],role_snapshot=role_snapshot)
    model=CompactAtlasPlasticity(portfolio,train_worlds=p["train_worlds"],cal_worlds=p["cal_worlds"],
                                  max_rows=p["max_rows"],margin=p["margin"],reg=p["reg"])
    if (type(p["proposals"]) is not int or type(p["births"]) is not int or not 0<=p["births"]<=p["proposals"]<=len(portfolio.worlds)
            or p["births"]>=len(portfolio.models) or type(p["failed"]) is not list
            or len(p["failed"])>=model.train_worlds+model.cal_worlds):
        raise ValueError("invalid compact calibration state")
    model.proposals=p["proposals"];model.births=p["births"];seen=set();parent=portfolio.models[0]
    for row in p["failed"]:
        if type(row) is not list or len(row)!=3:raise ValueError("invalid compact evidence")
        w,x,y=row;x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if (not _id(w) or w not in portfolio.worlds or w in seen or x.ndim!=2 or not 1<=len(x)<=model.max_rows
                or x.shape[1]!=len(parent.facets) or y.shape!=(len(x),len(parent.target_center))
                or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(x!=np.floor(x))
                or np.any(np.abs(x*parent.schema.step)>1+parent.schema.step/2+1e-9)):
            raise ValueError("invalid compact evidence")
        seen.add(w);model.failed.append((w,_frozen(x),_frozen(y)))
    if model.checkpoint()!=(blob,digest):raise ValueError("noncanonical compact checkpoint")
    return model
