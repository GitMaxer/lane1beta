"""Conservative learned partial/nonbijective directional maps over inferred charts.

Each cue has a set of surviving observed-data-consistent gate and coordinate
hypotheses. Missing/conflicting evidence never becomes a categorical answer.
No native model or semantic grammar. Exact graph and dense sensory baselines
consume the identical observed transitions and lexical planner.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from types import SimpleNamespace
import numpy as np
from relation_learning import GroundedMentions,SparseIdentitySpace,tokens,require

@dataclass(frozen=True)
class Step:
    cue: tuple[str,...]
    before: str
    after: str | None # explicit observed no-transition if None, never missing observation

@dataclass(frozen=True)
class Outcome:
    identity: str|None
    status: str
    path: tuple[str,...]
    failed_step: int|None=None

class CuePlanner:
    def __init__(self,identities,groundings,steps,commands):
        self.mentions=GroundedMentions(SimpleNamespace(by_id={x:None for x in identities}),groundings)
        self.cues=tuple(sorted({tokens(x.cue)for x in steps}));self.known=set(self.mentions.known)|{t for c in self.cues for t in c}
        for c in commands:self.known.update(tokens(c))
    def parse(self,text):
        text=tokens(text);ms,status=self.mentions.resolve(text)
        if status!='ok':return None,(),status
        if len(ms)!=1:return None,(),'missing_or_multiple_start_identity'
        if any(t not in self.known for t in text):return None,(),'unknown_raw_context_or_cue'
        spans=sorted((i,i+len(c),c)for i in range(len(text))for c in self.cues if text[i:i+len(c)]==c)
        if not spans:return None,(),'no_learned_relation'
        if any(a[1]>b[0]for a,b in zip(spans,spans[1:])) or any(a<=ms[0].index<b for a,b,_ in spans):return None,(),'ambiguous_raw_cue'
        allwords={t for c in self.cues for t in c};used={i for a,b,_ in spans for i in range(a,b)}
        if any(t in allwords and i not in used for i,t in enumerate(text)):return None,(),'incomplete_relation_cue'
        return ms[0].identity,tuple(c for _,_,c in spans),'ok'


def groups(identities,steps):
    out=defaultdict(list)
    require(0<len(steps)<=8192,'bounded observed step population')
    for r in steps:
        require(type(r)is Step and r.before in identities and (r.after is None or r.after in identities),'actual registered observed endpoint');tokens(r.cue);out[r.cue].append(r)
    return out


def conflicts(rows):
    outcome={}
    for r in rows:
        if r.before in outcome and outcome[r.before]!=r.after:return True
        outcome[r.before]=r.after
    return False

@dataclass(frozen=True)
class Hypothesis:
    slot:int
    values:tuple[int|bool|None,...]
    def select(self,x):return self.values[0] if self.slot==-1 else self.values[x[self.slot]]


def hypotheses(xs,ys,sizes):
    """All noncontradictory univariate partial maps, not a selected hidden role.

    A constant is admitted only if all input slot values have positive support.
    Missing source values remain None; any surviving hypothesis with missing or
    disagreeing output prevents categorical inference.
    """
    if not xs:return ()
    out=[]
    if len(set(ys))==1 and all(set(x[j]for x in xs)==set(range(k))for j,k in enumerate(sizes)):
        out.append(Hypothesis(-1,(ys[0],)))
    for j,k in enumerate(sizes):
        values={};valid=True
        for x,y in zip(xs,ys,strict=True):
            v=x[j]
            if v in values and values[v]!=y:valid=False;break
            values[v]=y
        if valid:out.append(Hypothesis(j,tuple(values.get(i)for i in range(k))))
    return tuple(out)


def consensus(hs,x):
    if not hs:return None
    outcomes={h.select(x)for h in hs}
    return next(iter(outcomes))if len(outcomes)==1 and None not in outcomes else None


@dataclass(frozen=True)
class PartialDirectionalMap:
    gate:tuple[Hypothesis,...]
    outputs:tuple[tuple[Hypothesis,...],...]
    status:str
    positive_observations:int
    negative_observations:int
    def apply(self,x):
        if self.status!='learned_hypotheses':return None,self.status
        g=consensus(self.gate,x)
        if g is None:return None,'unknown_domain'
        if not g:return None,'observed_closed_domain'
        ys=tuple(consensus(h,x)for h in self.outputs)
        if any(y is None for y in ys):return None,'ambiguous_or_unobserved_output'
        return ys,'ok'


def fit_partial(space,rows):
    pos=[r for r in rows if r.after is not None];neg=len(rows)-len(pos)
    if conflicts(rows):return PartialDirectionalMap((),(),'contradictory_observations',len(pos),neg)
    xs=[space.by_id[r.before]for r in rows];gate=hypotheses(xs,[r.after is not None for r in rows],space.sizes)
    if not gate:return PartialDirectionalMap((),(),'unsupported_domain_hypothesis',len(pos),neg)
    xp=[space.by_id[r.before]for r in pos];yp=[space.by_id[r.after]for r in pos]
    outputs=tuple(hypotheses(xp,[y[j]for y in yp],space.sizes)for j in range(len(space.sizes)))
    if pos and not all(outputs):return PartialDirectionalMap(gate,outputs,'unsupported_output_hypothesis',len(pos),neg)
    return PartialDirectionalMap(gate,outputs,'learned_hypotheses',len(pos),neg)


class ChartRelation:
    def __init__(self,chart,steps,identities):
        self.available=chart.status=='learned_chart';self.models={}
        if not self.available:return
        self.space=SparseIdentitySpace(list(chart.coordinates),chart.sizes)
        require(set(self.space.by_id)==set(identities),'actual learned chart covers observed identities')
        self.models={c:fit_partial(self.space,rs)for c,rs in groups(identities,steps).items()}
    def step(self,uid,cue):
        if not self.available:return None,'sensory_chart_unavailable'
        m=self.models[cue];y,status=m.apply(self.space.by_id[uid])
        if y is None:return None,status
        out=self.space.by_coord.get(y)
        return (out,'ok')if out is not None else (None,'unregistered_composed_identity')


class ExactGraph:
    def __init__(self,identities,steps):
        self.groups=groups(identities,steps);self.table={};self.bad=set()
        for c,rs in self.groups.items():
            if conflicts(rs):self.bad.add(c)
            for r in rs:self.table[(r.before,c)]=r.after
    def step(self,uid,cue):
        if cue in self.bad:return None,'contradictory_observations'
        if (uid,cue) not in self.table:return None,'unseen_exact_edge'
        out=self.table[uid,cue];return (out,'ok')if out is not None else (None,'observed_closed_domain')


def fit_ridge(x,y,lam=.05):
    # Fixed training-only regularization. Include intercept but do not penalize it.
    A=np.column_stack((x,np.ones(len(x))));reg=np.eye(A.shape[1])*lam;reg[-1,-1]=0
    return np.linalg.solve(A.T@A+reg,A.T@y)


class DenseSensor:
    """Same observed training edges, fixed ridge; decode nearest identity per step."""
    def __init__(self,means,steps):
        self.means=means;self.roster=tuple(sorted(means));self.X=np.stack([means[i]for i in self.roster]);self.models={};self.bad=set()
        for cue,rs in groups(means,steps).items():
            if conflicts(rs):self.bad.add(cue);continue
            xs=np.stack([means[r.before]for r in rs]);valid=np.array([r.after is not None for r in rs],dtype=float)
            guard=None if len(set(valid))==1 else fit_ridge(xs,valid)
            pos=[r for r in rs if r.after is not None]
            trans=fit_ridge(np.stack([means[r.before]for r in pos]),np.stack([means[r.after]for r in pos]))if pos else None
            self.models[cue]=(guard,float(valid[0]),trans)
    def step(self,uid,cue):
        if cue in self.bad:return None,'contradictory_observations'
        guard,default,trans=self.models[cue];u=np.append(self.means[uid],1.)
        g=float(u@guard)if guard is not None else default
        if not np.isfinite(g):return None,'dense_nonfinite'
        if g<.45:return None,'observed_closed_domain'
        if g<=.55:return None,'unknown_domain'
        if trans is None:return None,'unknown_output'
        pred=u@trans;d=np.linalg.norm(self.X-pred,axis=1);order=np.argsort(d,kind='stable')
        if not np.isfinite(d).all() or abs(float(d[order[1]]-d[order[0]]))<=1e-10:return None,'dense_unavailable_or_tied'
        return self.roster[int(order[0])],'ok'


def infer(model,planner,text):
    uid,cues,status=planner.parse(text)
    if status!='ok':return Outcome(None,status,())
    path=[uid]
    for i,c in enumerate(cues):
        next_id,status=model.step(uid,c)
        if next_id is None:return Outcome(None,status,tuple(path),i)
        uid=next_id;path.append(uid)
    return Outcome(uid,'observed_identity',tuple(path))
