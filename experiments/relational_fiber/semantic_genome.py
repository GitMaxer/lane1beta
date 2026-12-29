"""RFC15: compositional semantic genome, bounded resident wiring, and causal recall.

A gene is a frozen vector-valued contribution on a sparse relational feature
set. Charts reference genes and learn scalar gains + intercept. The archive is
not the resident calculation graph. Future receipts never select the issued
prediction; novelty probes are authorized by previous resident failure.
"""
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
import numpy as np

from semantic_atlas import PairSchema, _id, _json, _unique, _stats, _ridge, MAX_RECORDS, MAX_TARGETS
from emergent_roles import _frozen
from morphogenesis import (Wiring, Evidence, pair_codes, primitives, design,
                            validate_features, motif_catalog, _frozen_codes,
                            MAX_FEATURES, MAX_PRIMITIVES)
from atlas_adaptation import MAX_WORLDS, MAX_EVENTS, MAX_CHECKPOINT_BYTES

MAX_CHARTS=16
MAX_GENES=48
MAX_EXTENDED_CHARTS=32
MAX_EXTENDED_GENES=96
MAX_RESIDENTS=2
MAX_CELL_COUNT=64
MAX_GENES_PER_CHART=8
PROBE_ROWS=12
DENSE_PROBE_ROWS=64
FIT, SELECT, CAL=2,2,3
BLOCK=FIT+SELECT+CAL
REG=.015
MARGIN=.10


def digest(obj):return sha256(_json(obj)).hexdigest()
def hex_id(x):return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def capacity_limits(limits):
    # RFC15 default remains the original bound. Explicit extended limits
    # are supplied by RFC16 and pinned in its outer checkpoint.
    if limits is None:return MAX_CHARTS,MAX_GENES
    if (type(limits) is not tuple or len(limits)!=2 or any(type(v) is not int for v in limits)
            or not 1<=limits[0]<=MAX_EXTENDED_CHARTS or not 1<=limits[1]<=MAX_EXTENDED_GENES):
        raise ValueError("invalid explicit archive limits")
    return limits


@dataclass(frozen=True)
class Gene:
    schema: PairSchema
    pin: str
    features: tuple
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    _id: str=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        validate_features(self.schema,self.features)
        k=len(self.features)
        if (not _id(self.pin) or self.center.shape!=(k,) or self.scale.shape!=(k,)
                or self.weights.ndim!=2 or self.weights.shape[0]!=k
                or not 1<=self.weights.shape[1]<=MAX_TARGETS or np.any(self.scale<=0)
                or not all(np.isfinite(v).all() for v in (self.center,self.scale,self.weights))):
            raise ValueError("invalid gene")
        for key in ("center","scale","weights"):object.__setattr__(self,key,_frozen(getattr(self,key)))
        object.__setattr__(self,"_id",digest([self.schema.digest,self.pin,self.payload()]))

    def payload(self):
        return dict(features=self.features,center=self.center.tolist(),scale=self.scale.tolist(),weights=self.weights.tolist())

    @property
    def id(self):return self._id

    def contribute(self,x):return ((x-self.center)/self.scale)@self.weights


@dataclass(frozen=True)
class Chart:
    schema: PairSchema
    pin: str
    genes: tuple
    gains: np.ndarray
    bias: np.ndarray
    cal_loss: float
    cal_null: float
    parents: tuple
    kind: str
    _id: str=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if (not _id(self.pin) or type(self.genes) is not tuple or not 1<=len(self.genes)<=MAX_GENES_PER_CHART
                or self.genes!=tuple(sorted(set(self.genes))) or not all(hex_id(g) for g in self.genes)
                or self.gains.shape!=(len(self.genes),) or self.bias.ndim!=1 or not 1<=len(self.bias)<=MAX_TARGETS
                or not all(np.isfinite(x).all() for x in (self.gains,self.bias))
                or not all(math.isfinite(v) and v>=0 for v in (self.cal_loss,self.cal_null))
                or type(self.parents) is not tuple or self.parents!=tuple(sorted(set(self.parents)))
                or not all(hex_id(x) for x in self.parents) or self.kind not in ("import","recombine","flat","mutation")
                or (self.kind=="import")!= (not self.parents)):
            raise ValueError("invalid chart")
        for k in ("gains","bias"):object.__setattr__(self,k,_frozen(getattr(self,k)))
        object.__setattr__(self,"_id",digest([self.schema.digest,self.pin,self.payload()]))

    def payload(self):
        return dict(genes=self.genes,gains=self.gains.tolist(),bias=self.bias.tolist(),
                    cal_loss=self.cal_loss,cal_null=self.cal_null,parents=self.parents,kind=self.kind)

    @property
    def id(self):return self._id

    def predict(self,contributions):
        return self.bias+sum(g*contributions[k] for k,g in zip(self.genes,self.gains))


def components(schema,features):
    """Deterministic partition by connected role endpoints, no truth labels.
    Large connected components stay intact; never manufacture role labels.
    """
    touched=[{r for p in f for r in schema.pairs[p]} for f in features]
    keep=set(range(len(features)));groups=[]
    while keep:
        group={min(keep)};roles=set(touched[min(keep)]);keep-=group
        while True:
            add={j for j in keep if touched[j]&roles}
            if not add:break
            roles.update(set.union(*(touched[j] for j in add)));group|=add;keep-=add
        groups.append(tuple(sorted(group)))
    # Bound references even for many isolated components. Preserve algebra.
    while len(groups)>MAX_GENES_PER_CHART:
        a=groups.pop();b=groups.pop();groups.append(tuple(sorted(a+b)))
    return tuple(groups)


def split_wiring(w):
    out=[]
    for group in components(w.schema,w.features):
        ix=list(group)
        out.append(Gene(w.schema,w.role_snapshot,tuple(w.features[i] for i in ix),
                        w.center[ix],w.scale[ix],w.weights[ix]))
    return tuple(sorted(out,key=lambda g:g.id))


def chart_features(chart,genes):
    return tuple(sorted({f for key in chart.genes for f in genes[key].features}))


def validate_chart(chart,genes):
    if any(k not in genes or genes[k].schema!=chart.schema or genes[k].pin!=chart.pin
           or genes[k].weights.shape[1]!=len(chart.bias) for k in chart.genes):
        raise ValueError("unbound gene/chart scope")
    validate_features(chart.schema,chart_features(chart,genes))


def cue_cell(cue):
    """Bounded, noisy observational prefix. Not a regime identifier.
    2 normalized measurements, with missing treated separately.
    """
    if cue is None:return None
    x=np.asarray(cue,dtype=float)
    if x.shape!=(2,) or not np.isfinite(x).all() or np.any(np.abs(x)>1):raise ValueError("invalid context cue")
    return tuple(int(np.clip(np.floor((v+1)*2.5),0,4)) for v in x)


class ContextIndex:
    """Past full-world success/failure counts for evaluated charts only.
    Fixed 25 cells + bounded rolling counts; no confidence on unseen cells.
    Counts are heuristic support, not calibrated probabilities.
    """
    def __init__(self):self.cells={}

    def rank(self,cell,available):
        if cell is None:return ()
        votes=self.cells.get(cell,{})
        return tuple(sorted((k for k in available if k in votes and votes[k][0]>=3
                             and votes[k][0]/sum(votes[k])>=.75),
                            key=lambda k:(-votes[k][0]/sum(votes[k]),-votes[k][0],k)))

    def observe(self,cell,result):
        if cell is None:return
        votes=self.cells.setdefault(cell,{})
        for key,good in result.items():
            a,b=votes.get(key,(0,0))
            if a+b>=MAX_CELL_COUNT:a//=2;b//=2
            votes[key]=(a+int(good),b+int(not good))

    def payload(self):
        return [[list(cell),[[k,*v] for k,v in sorted(rows.items())]] for cell,rows in sorted(self.cells.items())]


@dataclass(frozen=True)
class GenomeTicket:
    world: str
    store_digest: str
    events: tuple
    cell: tuple|None
    issued: str|None
    residents: tuple
    predictions: tuple
    probe_ids: tuple
    probe_predictions: tuple
    probe_cols: tuple
    probe_codes: np.ndarray
    mode: str|None
    pair_products: int
    motif_products: int
    full_gene_rows: int
    probe_gene_rows: int
    routed: bool

    @property
    def prediction(self):
        return None if self.issued is None else self.predictions[self.residents.index(self.issued)]


def _loss(y,p,w):return float(w@np.mean((y-p)**2,axis=1))
def _good(loss,null,chart):return loss<=max(4*chart.cal_loss,.20*null,1e-12)


def partition(rows,features,step):
    q=np.vstack([r.codes for r in rows]);y=np.vstack([r.future for r in rows])
    w=np.concatenate([np.full(len(r.events),1/(len(rows)*len(r.events))) for r in rows])
    return design(q,rows[0].cols,features,step),y,w


def fit_flat(schema,pin,bank,tr,sv,*,parent,stats=None):
    """Matched-observation train-only ridge pursuit on individual features.
    Selection fixes topology; no calibration data in this function.
    """
    x,y,w=partition(tr,bank,schema.step);v,z,u=partition(sv,bank,schema.step)
    xm,xs=_stats(x,w);a=(x-xm)/xs;target=w@y;b=y-target;vv=(v-xm)/xs
    null=_loss(z,target,u);res=b.copy();chosen=[];best=None;rounds=0
    for _ in range(min(MAX_FEATURES,len(bank))):
        rounds+=1
        scores=np.sum((a.T@(w[:,None]*res))**2,axis=1)
        if chosen:scores[chosen]=-np.inf
        pick=None
        for i in np.argsort(-scores,kind="stable"):
            if not np.isfinite(scores[i]):break
            fs=tuple(sorted(bank[j] for j in chosen+[int(i)]))
            if len(primitives(fs))<=MAX_PRIMITIVES:pick=int(i);break
        if pick is None:break
        chosen.append(pick);cols=tuple(sorted(chosen));coef=_ridge(a,b,w,cols,REG)
        features=tuple(bank[i] for i in cols);loss=_loss(z,vv[:,cols]@coef+target,u)
        objective=loss+.003*null*(len(cols)+.25*len(primitives(features)))
        item=(objective,features,loss,Wiring(schema,pin,features,xm[list(cols)],xs[list(cols)],target,coef,0.,0.,parent))
        if best is None or item[:2]<best[:2]:best=item
        res=b-a[:,cols]@coef
    if best is None:raise ValueError("empty flat fit")
    if stats is not None:stats.update(scores=rounds*len(bank),feature_rows=(len(x)+len(v))*len(bank),fits=len(chosen))
    return best[3],best[2]


def fit_recombination(genes,charts,tr,sv,schema,pin,stats=None):
    """Sparse pursuit over *frozen vector contributions*, not coordinates.
    One scalar gain per chosen module and per-output offset. The direction
    and relative weights inside each gene are unchanged.
    """
    ids=tuple(sorted(genes));features=tuple(sorted({f for g in genes.values() for f in g.features}))
    x,y,w=partition(tr,features,schema.step);v,z,u=partition(sv,features,schema.step)
    pos={f:i for i,f in enumerate(features)}
    def stack(a):
        return np.stack([genes[k].contribute(a[:,[pos[f] for f in genes[k].features]]) for k in ids],axis=1)
    raw=stack(x);vr=stack(v)  # events x genes x output channels
    mean=np.einsum("n,ngd->gd",w,raw);centered=raw-mean[None,:,:]
    norm=np.maximum(np.sqrt(np.einsum("n,ngd,ngd->g",w,centered,centered)/y.shape[1]),1e-8)
    a=centered/norm[None,:,None];target=w@y;b=y-target;vv=(vr-mean[None,:,:])/norm[None,:,None]
    res=b.copy();chosen=[];best=None;null=_loss(z,target,u);rounds=0
    # Weighted inner products across events and target channels.
    d=y.shape[1]
    for _ in range(min(MAX_GENES_PER_CHART,len(ids))):
        rounds+=1
        scores=np.abs(np.einsum("n,ngd,nd->g",w,a,res))/d
        if chosen:scores[chosen]=-np.inf
        pick=None
        for i in np.argsort(-scores,kind="stable"):
            if not np.isfinite(scores[i]):break
            fs=tuple(sorted({f for j in chosen+[int(i)] for f in genes[ids[j]].features}))
            if len(fs)<=MAX_FEATURES and len(primitives(fs))<=MAX_PRIMITIVES:pick=int(i);break
        if pick is None:break
        chosen.append(pick);ix=tuple(sorted(chosen));ztr=a[:,ix,:]
        gram=np.einsum("n,nid,njd->ij",w,ztr,ztr)/d
        rhs=np.einsum("n,nid,nd->i",w,ztr,b)/d
        coef=np.linalg.solve(gram+REG*np.eye(len(ix)),rhs)
        gain=coef/norm[list(ix)];bias=target-gain@mean[list(ix)]
        pred=target+np.einsum("ngd,g->nd",vv[:,ix,:],coef)
        loss=_loss(z,pred,u);keys=tuple(ids[j] for j in ix)
        # One oldest owner per inherited gene; parent edges only point backward.
        parents=tuple(sorted({next(c.id for c in charts if k in c.genes) for k in keys}))
        m=Chart(schema,pin,keys,gain,bias,0.,0.,parents,"recombine")
        objective=loss+.003*null*len(ix)
        item=(objective,keys,loss,m)
        if best is None or item[:2]<best[:2]:best=item
        res=b-np.einsum("ngd,g->nd",ztr,coef)
    if stats is not None:stats.update(scores=rounds*len(ids),gene_rows=(len(x)+len(v))*len(ids),fits=len(chosen))
    return best[3],best[2]


class SemanticGenome:
    """A bounded archive with a small resident working set.
    mode='genome' combines inherited modules, then attempts a fresh sparse
    mutation only after a rejected compact block. 'inherited_flat' controls
    parameter sharing at identical geometry/rows; 'dense_flat' controls the
    cost of measuring the full geometry.
    """
    def __init__(self,schema,pin,genes,charts,imports,*,mode="genome",routing=True,archive_limits=None):
        if mode not in ("genome","inherited_flat","dense_flat") or type(routing) is not bool:
            raise ValueError("invalid genome configuration")
        self.archive_limits=archive_limits
        chart_limit,gene_limit=capacity_limits(archive_limits)
        if not 1<=len(charts)<=chart_limit or not 1<=len(genes)<=gene_limit:raise ValueError("genome capacity")
        self.schema=schema;self.pin=pin;self.genes=dict(genes);self.charts=tuple(charts)
        self.imports=tuple(imports);self.mode=mode;self.routing=routing
        self.receipts=();self.worlds=set();self.events=set();self.context=ContextIndex()
        self.active=self.charts[0].id;self.suspended=False;self.last_failed=False;self.dense_next=mode=="dense_flat"
        self.residents=();self.ever_resident=set();self.cursor=0;self.buffer=[];self.pending=None;self.proposals=0
        self._compile()

    @classmethod
    def from_morphogenesis(cls,morph,*,mode="genome",routing=True):
        if morph.pending is not None or morph.buffer:raise ValueError("source must be quiescent")
        bank={};charts=[];imports=[]
        for i,w in enumerate(morph.models):
            genes=split_wiring(w)
            bank.update((g.id,g) for g in genes)
            c=Chart(w.schema,w.role_snapshot,tuple(g.id for g in genes),np.ones(len(genes)),w.target,
                    w.cal_loss,w.cal_null,(),"import")
            # Identical computational charts may merge exactly. Source
            # lineage still retains all distinct imported receipts.
            if c.id not in {x.id for x in charts}:charts.append(c)
            imports.append(dict(chart=c.id,source=w.digest,source_parent=w.parent,
                                source_receipt=None if i==0 else sha256(morph.birth_receipts[i-1]).hexdigest()))
        obj=cls(morph.models[0].schema,morph.models[0].role_snapshot,bank,charts,imports,mode=mode,routing=routing)
        obj.worlds=set(morph.worlds);obj.events=set(morph.events)
        return obj

    def _compile(self):
        self.by_id={c.id:c for c in self.charts}
        if len(self.by_id)!=len(self.charts) or any(k!=g.id for k,g in self.genes.items()):raise ValueError("duplicate or misaddressed genome")
        for c in self.charts:
            if c.schema!=self.schema or c.pin!=self.pin:raise ValueError("chart schema mismatch")
            validate_chart(c,self.genes)
        if len({len(c.bias) for c in self.charts})!=1:raise ValueError("target shape mismatch")
        self.features=tuple(sorted({f for g in self.genes.values() for f in g.features}))
        self.cols=primitives(self.features)
        self.catalog=motif_catalog(self.schema)
        self._plans={}

    def _select(self,cell):
        rank=self.context.rank(cell,self.by_id) if self.routing else ()
        primary=rank[0] if rank else self.active
        # Rotate a bounded shadow across dormant charts, even when a hint
        # is confidently wrong. No current feedback enters this decision.
        other=[c.id for c in self.charts if c.id!=primary]
        if primary!=self.active:secondary=self.active
        elif other:secondary=other[self.cursor%len(other)]
        else:secondary=None
        residents=(primary,) if secondary is None else (primary,secondary)
        issued=None if self.suspended and not rank else primary
        return residents,issued,bool(rank)

    def _plan(self,ids):
        ids=tuple(sorted(ids))
        if ids in self._plans:return self._plans[ids]
        keys=tuple(sorted({g for k in ids for g in self.by_id[k].genes}))
        features=tuple(sorted({f for key in keys for f in self.genes[key].features}))
        cols=primitives(features)
        if len(self._plans)>=256:self._plans.pop(next(iter(self._plans)))
        self._plans[ids]=(keys,features,cols)
        return self._plans[ids]

    def _contributions(self,q,cols,keys,features):
        x=design(q,cols,features,self.schema.step);pos={f:i for i,f in enumerate(features)}
        g={k:self.genes[k].contribute(x[:,[pos[f] for f in self.genes[k].features]]) for k in keys}
        return g,{f:x[:,i] for f,i in pos.items()}

    def issue(self,store,bindings,cue=None):
        bindings=tuple(bindings);events=tuple(b.event for b in bindings)
        if (self.pending is not None or store.world in self.worlds or len(self.worlds)>=MAX_WORLDS
                or not 1<=len(events)<=MAX_RECORDS or len(events)+len(self.events)>MAX_EVENTS
                or len(set(events))!=len(events) or set(events)&self.events):
            raise ValueError("fresh nonempty genome world required")
        cell=cue_cell(cue);residents,issued,routed=self._select(cell)
        keys,features,cols=self._plan(residents);ix=self.schema.indices(cols)
        q=np.asarray([pair_codes(self.schema,store,b,ix) for b in bindings],dtype=np.int16)
        g,values=self._contributions(q,cols,keys,features)
        p=tuple(_frozen(self.by_id[k].predict(g)) for k in residents)
        pc=();pi=();pp=();pq=np.empty((0,0),dtype=np.int16);extra=0;probe_motifs=0;probe_genes=0;mode=None
        # A previous resident miss authorizes a bounded archive scan.
        # Probe known charts even at archive capacity, to enable revival.
        if self.last_failed:
            pi=tuple(c.id for c in self.charts)
            pk,pf,old_cols=self._plan(pi)
            mode="dense" if self.dense_next and len(self.charts)<capacity_limits(self.archive_limits)[0] else "inherited"
            n=min(DENSE_PROBE_ROWS if mode=="dense" else PROBE_ROWS,len(events))
            pc=tuple(range(self.schema.count)) if mode=="dense" else old_cols
            missing=tuple(j for j in pc if j not in cols);pi_pos={j:i for i,j in enumerate(pc)}
            pq=np.empty((n,len(pc)),dtype=np.int16)
            pq[:,[pi_pos[j] for j in cols]]=q[:n]
            if missing:
                m_ix=self.schema.indices(missing)
                pq[:,[pi_pos[j] for j in missing]]=[pair_codes(self.schema,store,b,m_ix) for b in bindings[:n]]
            # Resident predictions already exist; do not re-evaluate them.
            dormant=tuple(k for k in pi if k not in residents)
            dmap={k:v[:n] for k,v in zip(residents,p)}
            if dormant:
                dk,df,_=self._plan(dormant)
                missing_keys=tuple(k for k in dk if k not in g)
                needed=tuple(sorted({f for k in missing_keys for f in self.genes[k].features if f not in values}))
                pv={f:v[:n] for f,v in values.items()}
                if needed:
                    extra_values=design(pq,pc,needed,self.schema.step)
                    pv.update((f,extra_values[:,j]) for j,f in enumerate(needed))
                pg={k:v[:n] for k,v in g.items()}
                for k in missing_keys:pg[k]=self.genes[k].contribute(np.column_stack([pv[f] for f in self.genes[k].features]))
                dmap.update((k,self.by_id[k].predict(pg)) for k in dormant)
                probe_motifs=n*sum(len(f)-1 for f in needed);probe_genes=n*len(missing_keys)
            pp=tuple(_frozen(dmap[k]) for k in pi);extra=n*len(missing)
        if not all(np.isfinite(v).all() for v in p+pp):raise ValueError("nonfinite prediction")
        t=GenomeTicket(store.world,store.digest,events,cell,issued,residents,p,pi,pp,pc,
                       _frozen_codes(pq),mode,len(events)*len(cols)+extra,
                       len(events)*sum(len(f)-1 for f in features)+probe_motifs,
                       len(events)*len(keys),probe_genes,routed)
        self.pending=t
        return t

    def _probe_reliable(self,loss,null,chart):
        return _good(loss,null,chart)

    def _retain_on_provisional_recall(self):
        return False

    def observe(self,ticket,outcomes):
        if ticket is not self.pending or set(outcomes)!=set(ticket.events):raise ValueError("unmatched genome receipt")
        y=np.asarray([outcomes[e] for e in ticket.events],dtype=float)
        if y.shape!=ticket.predictions[0].shape or not np.isfinite(y).all():raise ValueError("invalid future")
        losses={k:float(np.mean((p-y)**2)) for k,p in zip(ticket.residents,ticket.predictions)}
        nulls={k:float(np.mean((self.by_id[k].bias-y)**2)) for k in ticket.residents}
        fallback=float(np.mean((self.charts[0].bias-y)**2))
        if not all(math.isfinite(v) for v in (*losses.values(),*nulls.values(),fallback)):raise ValueError("overflowed future loss")
        good={k:_good(l,nulls[k],self.by_id[k]) for k,l in losses.items()}
        best=min((k for k in good if good[k]),key=lambda k:(losses[k],k),default=None)
        probe_good={};probe_losses={}
        if ticket.probe_ids:
            n=len(ticket.probe_codes);py=y[:n]
            for k,p in zip(ticket.probe_ids,ticket.probe_predictions):
                l=float(np.mean((p-py)**2));null=float(np.mean((self.by_id[k].bias-py)**2))
                if not math.isfinite(l) or not math.isfinite(null):raise ValueError("overflowed probe loss")
                probe_losses[k]=l;probe_good[k]=self._probe_reliable(l,null,self.by_id[k])
        recalled=None
        if best is None and probe_good:
            # Never let a favorable prefix override an observed FULL
            # resident failure. Only dormant candidates can be revived.
            recalled=min((k for k in probe_good if probe_good[k] and k not in ticket.residents),
                         key=lambda k:(probe_losses[k],k),default=None)
        # Complete replay/feedback checks before mutating state.
        self.pending=None;self.worlds.add(ticket.world);self.events.update(ticket.events);self.cursor+=1
        if self.routing:self.context.observe(ticket.cell,good)
        retired=tuple(k for k in self.residents if k not in ticket.residents)
        revived=tuple(k for k in ticket.residents if k not in self.residents and k in self.ever_resident)
        self.residents=ticket.residents;self.ever_resident.update(self.residents)
        failed=best is None;self.last_failed=failed;proposal=None
        if best is not None or recalled is not None:
            self.active=best if best is not None else recalled
            self.suspended=False
            if recalled is not None and best is None and self._retain_on_provisional_recall():
                # This world is a FULL miss. Preserve the earlier failure
                # block but do not append the provisionally familiar prefix.
                # A verified full success, not a short prefix, clears it.
                # Keep the prior probe authorization for the next world.
                self.last_failed=True
            else:
                self.buffer.clear();self.dense_next=self.mode=="dense_flat"
                self.last_failed=False
        else:
            self.suspended=True
            if ticket.probe_cols and len(self.charts)<capacity_limits(self.archive_limits)[0]:
                n=len(ticket.probe_codes)
                self.buffer.append(Evidence(ticket.world,ticket.store_digest,ticket.events[:n],ticket.probe_cols,ticket.probe_codes,_frozen(y[:n])))
                if len(self.buffer)==BLOCK:
                    candidate,genes,proposal=self._propose(ticket.mode)
                    self.proposals+=1;self.buffer.clear()
                    if candidate is not None:
                        self.genes.update((g.id,g) for g in genes);self.charts+=(candidate,)
                        self.receipts+=(_json(proposal),);self._compile()
                        self.active=candidate.id;self.suspended=False;self.last_failed=False;self.dense_next=self.mode=="dense_flat"
                    else:
                        # Independent NEW block, not retroactive dense
                        # measurements or calibration retry.
                        self.dense_next=self.mode in ("genome","dense_flat")
            elif len(self.charts)>=capacity_limits(self.archive_limits)[0]:self.buffer.clear()
        return dict(world=ticket.world,issued=ticket.issued,issued_loss=fallback if ticket.issued is None else losses[ticket.issued],
                    losses=losses,fallback_loss=fallback,routed=ticket.routed,residents=ticket.residents,
                    archive=len(self.charts),genes=len(self.genes),retired=retired,revived=revived,recall=recalled,
                    next=None if self.suspended else self.active,probe_mode=ticket.mode,probe_rows=len(ticket.probe_codes),
                    pair_products=ticket.pair_products,motif_products=ticket.motif_products,
                    gene_rows=ticket.full_gene_rows+ticket.probe_gene_rows,proposal=proposal,
                    buffer=len(self.buffer))

    def _refine_proposal(self,candidate,selection,new_genes,tr,sv,flat,flat_selection,mode):
        # Optional research policy. Only fit/selection worlds have been
        # exposed here; the independent calibration gate stays below.
        return candidate,selection,new_genes,None

    def _propose(self,mode):
        rows=self.buffer
        if len(rows)!=BLOCK or len({r.world for r in rows})!=BLOCK or any(r.cols!=rows[0].cols for r in rows):
            raise RuntimeError("invalid genomic evidence block")
        tr,sv,ca=rows[:FIT],rows[FIT:FIT+SELECT],rows[-CAL:]
        old_features=self.features
        bank=tuple(sorted(set(old_features)|({(i,) for i in rows[0].cols}|set(self.catalog) if mode=="dense" else set())))
        parent=self.active
        flat_stats={};recombination_stats={}
        flat,flat_selection=fit_flat(self.schema,self.pin,bank,tr,sv,parent=parent,stats=flat_stats)
        if self.mode=="genome" and mode=="inherited":
            candidate,selection=fit_recombination(self.genes,self.charts,tr,sv,self.schema,self.pin,stats=recombination_stats);new_genes=()
        else:
            new_genes=split_wiring(flat);keys=tuple(g.id for g in new_genes)
            candidate=Chart(self.schema,self.pin,keys,np.ones(len(keys)),flat.target,0.,0.,(parent,),
                            "mutation" if mode=="dense" else "flat")
            selection=flat_selection
        candidate,selection,new_genes,abstraction=self._refine_proposal(
            candidate,selection,new_genes,tr,sv,flat,flat_selection,mode)
        combined={**self.genes,**{g.id:g for g in new_genes}}
        validate_chart(candidate,combined)
        cal_features=tuple(sorted(set(old_features)|set(flat.features)|set(chart_features(candidate,combined))))
        x,y,w=partition(ca,cal_features,self.schema.step);pos={f:i for i,f in enumerate(cal_features)}
        keys=tuple(sorted({*self.genes.keys(),*candidate.genes}))
        contributions={k:combined[k].contribute(x[:,[pos[f] for f in combined[k].features]]) for k in keys}
        pred=candidate.predict(contributions);new=_loss(y,pred,w)
        old=min(_loss(y,c.predict(contributions),w) for c in self.charts)
        fp=flat.predict_design(x[:,[pos[f] for f in flat.features]])
        flat_loss=_loss(y,fp,w)
        y_train=np.vstack([r.future for r in tr]);weights=np.concatenate([np.full(len(r.events),1/(len(tr)*len(r.events))) for r in tr])
        null_target=weights@y_train;null=_loss(y,null_target,w)
        per=[];offset=0
        for r in ca:
            n=len(r.events);v=y[offset:offset+n];p=pred[offset:offset+n];offset+=n
            per.append([float(np.mean((p-v)**2)),float(np.mean((v-null_target)**2))])
        capacity=len(combined)<=capacity_limits(self.archive_limits)[1] and len(self.charts)<capacity_limits(self.archive_limits)[0]
        # Frozen-module transfer must be competitive with a freshly fitted
        # free coordinate model on the SAME measured geometry and worlds.
        transfer_ok=(candidate.kind!="recombine" and abstraction is None) or new<=flat_loss+.03*null
        candidate=Chart(self.schema,self.pin,candidate.genes,candidate.gains,candidate.bias,new,null,candidate.parents,candidate.kind)
        accepted=bool(capacity and transfer_ok and candidate.id not in self.by_id
                      and new<(1-MARGIN)*min(old,null) and all(l<(1-MARGIN)*n for l,n in per))
        receipt=dict(accepted=accepted,kind=candidate.kind,mode=mode,chart=candidate.id,parents=candidate.parents,
                     genes=candidate.genes,new_genes=tuple(g.id for g in new_genes if g.id not in self.genes),
                     features=chart_features(candidate,combined),selection_loss=selection,flat_selection=flat_selection,
                     calibration_loss=new,flat_loss=flat_loss,old_loss=old,null_loss=null,per_world=per,
                     fit_worlds=[r.world for r in tr],select_worlds=[r.world for r in sv],cal_worlds=[r.world for r in ca],
                     evidence_sha256=[digest([r.world,r.store_digest,r.events,r.cols,r.codes.tolist(),r.future.tolist()]) for r in rows],
                     capacity=capacity,transfer_ok=transfer_ok,feature_bank=len(bank),gene_bank=len(self.genes),
                     flat_work=flat_stats,recombination_work=recombination_stats,
                     calibration_feature_rows=len(x)*len(cal_features),
                     probe_payload_bytes=sum(r.codes.nbytes+r.future.nbytes for r in rows),
                     fit_coefficients=(len(candidate.genes)+len(candidate.bias) if candidate.kind=="recombine"
                                       else sum(g.weights.size for g in new_genes)+len(candidate.bias)),
                     new_parameters=(len(candidate.genes)+len(candidate.bias) if candidate.kind=="recombine"
                                     else sum(g.weights.size+g.center.size+g.scale.size for g in new_genes)+len(candidate.bias)+len(candidate.genes)))
        if abstraction is not None:
            receipt["abstraction"]=abstraction
            receipt["fit_coefficients"]=abstraction["coefficients"]
        return (candidate if accepted else None),new_genes,receipt

    def checkpoint(self):
        if self.pending is not None:raise ValueError("live genome ticket")
        p=dict(version=1,roles=self.schema.roles,step=self.schema.step,pin=self.pin,mode=self.mode,routing=self.routing,
               genes=[[k,g.payload()] for k,g in sorted(self.genes.items())],charts=[c.payload() for c in self.charts],
               imports=self.imports,receipts=[json.loads(r) for r in self.receipts],worlds=sorted(self.worlds),events=sorted(self.events),
               context=self.context.payload(),active=self.active,suspended=self.suspended,last_failed=self.last_failed,
               dense_next=self.dense_next,residents=self.residents,ever_resident=sorted(self.ever_resident),cursor=self.cursor,
               proposals=self.proposals,buffer=[dict(world=r.world,store_digest=r.store_digest,events=r.events,cols=r.cols,
                  codes=r.codes.tolist(),future=r.future.tolist()) for r in self.buffer])
        h=digest(p);blob=_json(dict(payload=p,sha256=h))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("genome checkpoint budget")
        return blob,h


def restore(blob,*,expected_digest,role_snapshot,archive_limits=None):
    """Canonical bounded restoration, including resident/cache history,
    cue support, lineage, calibration receipts and in-flight evidence block.
    No live issue ticket can be restored.
    """
    chart_limit,gene_limit=capacity_limits(archive_limits)
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("genome checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("genome envelope")
    p=env["payload"];h=digest(p)
    required={"version","roles","step","pin","mode","routing","genes","charts","imports","receipts","worlds","events",
              "context","active","suspended","last_failed","dense_next","residents","ever_resident","cursor","proposals","buffer"}
    if (type(p) is not dict or set(p)!=required or h!=expected_digest or h!=env["sha256"]
            or p["pin"]!=role_snapshot or type(p["version"]) is not int or p["version"]!=1
            or type(p["genes"]) is not list or not 1<=len(p["genes"])<=gene_limit
            or type(p["charts"]) is not list or not 1<=len(p["charts"])<=chart_limit):
        raise ValueError("genome checkpoint scope")
    schema=PairSchema(tuple(p["roles"]),p["step"]);genes={}
    for k,g in p["genes"]:
        if type(g) is not dict or set(g)!={"features","center","scale","weights"}:raise ValueError("gene payload")
        gene=Gene(schema,role_snapshot,tuple(tuple(f) for f in g["features"]),
                  *(np.asarray(g[v],dtype=float) for v in ("center","scale","weights")))
        if k!=gene.id or k in genes:raise ValueError("gene content address")
        genes[k]=gene
    charts=[];seen=set()
    for c in p["charts"]:
        if type(c) is not dict or set(c)!={"genes","gains","bias","cal_loss","cal_null","parents","kind"}:raise ValueError("chart payload")
        chart=Chart(schema,role_snapshot,tuple(c["genes"]),np.asarray(c["gains"],dtype=float),np.asarray(c["bias"],dtype=float),
                    c["cal_loss"],c["cal_null"],tuple(c["parents"]),c["kind"])
        if chart.id in seen or not set(chart.parents)<=seen:raise ValueError("chart ancestry")
        validate_chart(chart,genes);seen.add(chart.id);charts.append(chart)
    imports=p["imports"]
    roots=tuple(c.id for c in charts if c.kind=="import")
    if (not roots or tuple(c.id for c in charts[:len(roots)])!=roots
            or type(imports) is not list or not 1<=len(imports)<=4
            or set(roots)!={r.get("chart") for r in imports if type(r) is dict}):
        raise ValueError("import scope")
    sources=set()
    for i,r in enumerate(imports):
        if (type(r) is not dict or set(r)!={"chart","source","source_parent","source_receipt"} or r["chart"] not in roots
                or not hex_id(r["source"]) or r["source"] in sources
                or (i==0 and (r["source_parent"] is not None or r["source_receipt"] is not None))
                or (i>0 and (r["source_parent"] not in sources or not hex_id(r["source_receipt"])))):
            raise ValueError("invalid import receipt")
        sources.add(r["source"])
    m=SemanticGenome(schema,role_snapshot,genes,charts,imports,mode=p["mode"],routing=p["routing"],archive_limits=archive_limits)
    def ids(values,maximum):
        if type(values) is not list or len(values)>maximum or not all(_id(x) for x in values) or len(set(values))!=len(values):
            raise ValueError("invalid replay history")
        return set(values)
    m.worlds=ids(p["worlds"],MAX_WORLDS);m.events=ids(p["events"],MAX_EVENTS)
    if (len(m.events)<len(m.worlds) or p["active"] not in seen or type(p["suspended"]) is not bool
            or type(p["last_failed"]) is not bool or type(p["dense_next"]) is not bool
            or type(p["cursor"]) is not int or not 0<=p["cursor"]<=len(m.worlds)
            or type(p["proposals"]) is not int or not len(charts)-len(roots)<=p["proposals"]<=p["cursor"]//BLOCK
            or type(p["residents"]) is not list or len(p["residents"])>MAX_RESIDENTS
            or len(set(p["residents"]))!=len(p["residents"]) or not set(p["residents"])<=seen
            or type(p["buffer"]) is not list or len(p["buffer"])>=BLOCK):
        raise ValueError("invalid genome state")
    m.active=p["active"];m.suspended=p["suspended"];m.last_failed=p["last_failed"];m.dense_next=p["dense_next"]
    m.cursor=p["cursor"];m.proposals=p["proposals"];m.residents=tuple(p["residents"])
    m.ever_resident=ids(p["ever_resident"],chart_limit)
    if not set(m.residents)<=m.ever_resident<=seen:raise ValueError("invalid resident history")
    if (m.mode=="dense_flat" and not m.dense_next) or (m.mode=="inherited_flat" and m.dense_next):raise ValueError("invalid probing mode")
    # Chart births: accepted-only, independent partitions, exact parent and
    # gene references, and a fresh compact/dense evidence hash per world.
    receipts=p["receipts"];children=charts[len(roots):]
    if type(receipts) is not list or len(receipts)!=len(children):raise ValueError("birth receipt count")
    prior_charts={c.id for c in charts[:len(roots)]}
    prior_genes={k for c in charts[:len(roots)] for k in c.genes}
    certified=set()
    for c,r in zip(children,receipts):
        if (type(r) is not dict or r.get("accepted") is not True or r.get("chart")!=c.id or r.get("kind")!=c.kind
                or r.get("parents")!=list(c.parents) or r.get("genes")!=list(c.genes)
                or r.get("features")!=[list(f) for f in chart_features(c,genes)]
                or r.get("calibration_loss")!=c.cal_loss or r.get("null_loss")!=c.cal_null
                or r.get("capacity") is not True or r.get("transfer_ok") is not True
                or r.get("mode") not in ("inherited","dense") or not set(c.parents)<=prior_charts):
            raise ValueError("invalid birth receipt")
        declared=r.get("new_genes");new=set(c.genes)-prior_genes
        if type(declared) is not list or len(set(declared))!=len(declared) or set(declared)!=new:
            raise ValueError("invalid genetic novelty")
        if c.kind=="recombine":
            known=[k for parent in charts if parent.id in c.parents for k in parent.genes]
            if new or not set(c.genes)<=set(known) or r["mode"]!="inherited":raise ValueError("invalid recombination ancestry")
        elif c.kind=="mutation" and r["mode"]!="dense":raise ValueError("invalid mutation ancestry")
        elif c.kind=="flat" and r["mode"]!="inherited":raise ValueError("invalid flat ancestry")
        parts=[r.get(k) for k in ("fit_worlds","select_worlds","cal_worlds")]
        if any(type(g) is not list or len(g)!=n or not all(_id(w) for w in g) for g,n in zip(parts,(FIT,SELECT,CAL))):
            raise ValueError("invalid evidence partitions")
        all_worlds={w for g in parts for w in g};hashes=r.get("evidence_sha256")
        if (len(all_worlds)!=BLOCK or not all_worlds<=m.worlds or all_worlds&certified
                or type(hashes) is not list or len(hashes)!=BLOCK or not all(hex_id(v) for v in hashes)):
            raise ValueError("invalid evidence history")
        old,flat=r.get("old_loss"),r.get("flat_loss");per=r.get("per_world")
        if (not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (old,flat))
                or c.cal_loss>=(1-MARGIN)*min(old,c.cal_null)
                or ((c.kind=="recombine" or "abstraction" in r) and c.cal_loss>flat+.03*c.cal_null)
                or type(per) is not list or len(per)!=CAL or any(type(v) is not list or len(v)!=2
                   or not all(type(a) in (int,float) and math.isfinite(a) and a>=0 for a in v)
                   or v[0]>=(1-MARGIN)*v[1] for v in per)):
            raise ValueError("invalid calibration")
        certified.update(all_worlds);prior_charts.add(c.id);prior_genes.update(c.genes)
    if prior_genes!=set(genes):raise ValueError("unreferenced gene")
    m.receipts=tuple(_json(r) for r in receipts)
    if type(p["context"]) is not list or len(p["context"])>25 or (not m.routing and p["context"]):raise ValueError("context budget")
    for cell,rows in p["context"]:
        key=tuple(cell)
        if (len(key)!=2 or any(type(v) is not int or not 0<=v<=4 for v in key) or key in m.context.cells
                or type(rows) is not list or not 1<=len(rows)<=chart_limit):raise ValueError("invalid context cell")
        table={}
        for k,a,b in rows:
            if k not in seen or k in table or any(type(v) is not int or v<0 for v in (a,b)) or not 1<=a+b<=MAX_CELL_COUNT:
                raise ValueError("invalid context support")
            table[k]=(a,b)
        m.context.cells[key]=table
    if p["buffer"] and (not m.last_failed or len(charts)>=chart_limit):raise ValueError("invalid probe state")
    used=set();buffer_worlds=set()
    expected_cols=tuple(range(schema.count)) if m.dense_next else m.cols
    limit=DENSE_PROBE_ROWS if m.dense_next else PROBE_ROWS
    for v in p["buffer"]:
        if type(v) is not dict or set(v)!={"world","store_digest","events","cols","codes","future"}:raise ValueError("invalid evidence row")
        ev=tuple(v["events"]);cols=tuple(v["cols"]);q=np.asarray(v["codes"],dtype=float);y=np.asarray(v["future"],dtype=float)
        if (v["world"] not in m.worlds or v["world"] in certified or v["world"] in buffer_worlds or not _id(v["store_digest"])
                or not 1<=len(ev)<=limit or len(set(ev))!=len(ev) or not set(ev)<=m.events or set(ev)&used
                or cols!=expected_cols or q.shape!=(len(ev),len(cols)) or y.shape!=(len(ev),len(charts[0].bias))
                or not np.isfinite(q).all() or not np.isfinite(y).all() or np.any(q!=np.floor(q))
                or np.any(np.abs(q*schema.step)>1+schema.step/2+1e-9)):
            raise ValueError("invalid pending genome evidence")
        buffer_worlds.add(v["world"]);used.update(ev)
        m.buffer.append(Evidence(v["world"],v["store_digest"],ev,cols,_frozen_codes(q),_frozen(y)))
    if m.checkpoint()!=(blob,h):raise ValueError("noncanonical genome checkpoint")
    return m
