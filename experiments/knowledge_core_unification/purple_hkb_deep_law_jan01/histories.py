"""Actual source-qualified HKB three-event relational histories.

Synthetic worlds, independent fit/calibration/held-prefix/held-truth owners.
The model sees only actual qualified training receipt pairs, not generator
matrices or hidden held targets. Six axes derive from typed temporal chain.
"""
from dataclasses import dataclass
from hashlib import sha256
import itertools
import numpy as np
from ..hkb.body import KnowledgeBody,_id,_receipt
from ..hkb.bound_world import paired
from ..hkb.contract import encode,require
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_compact_issuance_jan01.incidence import compact_inventory
from .models import SHAPE
FEATURES=(8,17,27,35)
ROLES=(("agent","patient"),("observer","observed"))
SCHEMA={**{f"prep-{i}":ROLES[0]for i in range(4)},
        **{f"act-{i}-{r}":ROLES[r]for i in range(4)for r in range(2)}}
FIT_N=480;CAL_N=128;HELD_N=192;INITIAL=128

@dataclass(frozen=True)
class Sample:
    cell:tuple
    ids:tuple
    context:str
    time:int
    partition:str
    states:tuple
    tag:str
    @property
    def before_pred(self):return f"prep-{self.cell[2]}"
    @property
    def middle_pred(self):return f"prep-{self.cell[3]}"
    @property
    def target_pred(self):return f"act-{self.cell[4]}-{self.cell[5]}"
@dataclass(frozen=True,slots=True)
class Request:
    first:tuple
    second:tuple
    target:tuple
    cell:tuple  # fixture evaluation only; prediction recomputes from sources
    tag:str
def addr(place,pred,left):
    a,b=SCHEMA[pred];return (*place,pred,a,left,b)
def request(s):
    place=lambda t:("lab",s.context,t)
    return Request(addr(place(s.time-2),s.before_pred,s.ids[0]),addr(place(s.time-1),s.middle_pred,s.ids[1]),
                   addr(place(s.time),s.target_pred,s.ids[2]),s.cell,s.tag)

class World:
    def __init__(self,seed):
        self.seed=seed;rng=np.random.default_rng(seed)
        matrices=[]
        for n in SHAPE:
            angles=rng.uniform(-np.pi,np.pi,n);sign=rng.choice([-1,1],n)
            matrices.append(np.array([[[np.cos(t),-np.sin(t)*r],[np.sin(t),np.cos(t)*r]]for t,r in zip(angles,sign)]))
        self.oracle_matrices=tuple(matrices)
        cells=np.array(list(itertools.product(*[range(n)for n in SHAPE])))
        z=np.tile([1.,0.],(len(cells),1))
        for i,m in enumerate(matrices):z=np.einsum("ma,mab->mb",z,m[cells[:,i]])
        tt=.5+.4*z[:,0]
        rule=.5+.10*rng.uniform(-1,1,4)[cells[:,0]]+.08*rng.uniform(-1,1,4)[cells[:,1]]+\
             .10*rng.uniform(-1,1,(4,4))[cells[:,2],cells[:,4]]+.06*rng.uniform(-1,1,(4,2))[cells[:,3],cells[:,5]]
        random=rng.uniform(.12,.88,len(cells))
        split=np.random.default_rng(seed+10007).permutation(len(cells))
        self.fit=[];self.cal=[];self.held=[]
        def state():
            out={}
            for f in FEATURES:
                p=np.roll(np.array([.62,.26,.12]),int(rng.integers(3)))+rng.uniform(-.015,.015,3)
                out[f]=tuple(map(float,p/p.sum()))
            return out
        for offset,i in enumerate(split[:FIT_N+CAL_N+HELD_N]):
            i=int(i);cell=tuple(map(int,cells[i]));p0,p1,p2=state(),state(),state();p3={}
            for j,f in enumerate(FEATURES[:3]):
                alpha=(tt[i],rule[i],random[i])[j];p=np.array(p2[f]);p3[f]=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
            p3[FEATURES[3]]=tuple(map(float,rng.dirichlet(np.ones(3))))
            part="fit" if offset<FIT_N else "validate";bucket=self.fit if offset<FIT_N else self.cal if offset<FIT_N+CAL_N else self.held
            base=100 if bucket is self.fit else 140 if bucket is self.cal else 200
            tag=f"{'f' if bucket is self.fit else 'c' if bucket is self.cal else 'h'}-{i}"
            ids=tuple(f"{tag}-{j}"for j in range(4))
            bucket.append(Sample(cell,ids,f"ctx-{cell[1]}",base+cell[0]+4*(i%3),part,(p0,p1,p2,p3),tag))
        self.calibration=KnowledgeBody(f"law-cal-{seed}",[i for s in self.fit+self.cal for i in s.ids],SCHEMA,deep_limit=2048)
        self.prefix=KnowledgeBody(f"law-prefix-{seed}",[i for s in self.held for i in s.ids],SCHEMA,deep_limit=2048)
        self.truth=KnowledgeBody(f"law-truth-{seed}",[i for s in self.held for i in s.ids],SCHEMA,deep_limit=2048)
    def install(self,body,samples,which,group_prefix):
        for s in samples:
            for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
                if j not in which:continue
                for grp in ("red","blue"):
                    body.write(paired(f"{s.tag}-event-{j}",group_prefix+"-"+grp,s.partition,s.ids[j],pred,s.ids[j+1],
                                     s.states[j],s.states[j+1],place=("lab",s.context,s.time-2+j)))
    def initial(self):
        self.install(self.calibration,self.fit[:INITIAL],(0,1,2),"fit")
        self.install(self.calibration,self.cal,(0,1,2),"cal")
        self.install(self.prefix,self.held,(0,1),"held-prefix")
        self.install(self.truth,self.held,(2,),"held-truth")
    def extend(self):self.install(self.calibration,self.fit[INITIAL:],(0,1,2),"fit")
    def oracle(self,cell):
        z=np.array([1.,0.])
        for i,j in enumerate(cell):z=z@self.oracle_matrices[i][j]
        return .5+.4*z[0]

def field(f):return {i:(level,tuple(p))for i,level,p in f.paired.rows}
def same(a,b):
    return a.keys()==b.keys() and all(a[k][0]==b[k][0] and np.max(np.abs(np.array(a[k][1])-b[k][1]))<1e-8 for k in a)
@dataclass(frozen=True)
class Qualified:
    row:object
    before:dict
    after:dict
    pins:tuple
    groups:tuple
def qualify(owner,event_id):
    view=owner._atlas.event(owner._owner,event_id)
    if view.status!="observed" or len(view.variants)!=1 or len(view.variants[0].groups)<owner._minimum:return None
    entries=owner._members_of(view);r=entries[0][1]
    require(all(x.partition==r.partition and x.chart_key==r.chart_key and x.left==r.left and x.right==r.right
                and x.before==r.before and x.after==r.after and x.before_levels==r.before_levels and x.after_levels==r.after_levels
                for _,x in entries),"disputed source history")
    roles=owner.roles[r.predicate]
    qf=_probe((r.scope,r.context,r.time,r.predicate,roles[0],r.left,roles[1]))
    qr=_probe((r.scope,r.context,r.time,r.predicate,roles[1],r.right,roles[0]))
    f=factual(owner,qf);b=factual(owner,qr);pins=tuple(sorted(_receipt(p)for p,_ in entries))
    if f.evidence.status!="observed" or b.evidence.status!="observed" or f.conflict_mask or b.conflict_mask or f.insufficient_mask or b.insufficient_mask:return None
    require(tuple(sorted(f.evidence.pins))==pins==tuple(sorted(b.evidence.pins)),"nonexact source history route")
    before=field(b);after=field(f)
    require(before.keys()==dict(r.before).keys() and after.keys()==dict(r.after).keys(),"incomplete source history field")
    return Qualified(r,before,after,pins,tuple(sorted(view.variants[0].groups)))
def alpha_of(p,q):
    p=np.asarray(p);q=np.asarray(q);v=np.roll(p,1)-p;den=float(v@v)
    if den<.01:return None
    a=float((q-p)@v/den)
    if not -1e-8<=a<=1+1e-8 or np.max(np.abs(q-p-a*v))>1e-8:return None
    return min(1.,max(0.,a))
def coordinates(first,second,target,roles):
    """Derived from exact typed rows and declared target event/role schema."""
    require(first.predicate.startswith("prep-") and second.predicate.startswith("prep-") and target[3].startswith("act-"),"law predicate schema")
    require(first.scope==second.scope==target[0] and first.context==second.context==target[1]
            and first.time+1==second.time and second.time+1==target[2] and first.right==second.left and second.right==target[5],"nonconsecutive source chain")
    require(roles.get(target[3])== (target[4],target[6]) and (target[4],target[6]) in ROLES,"unknown target role")
    try:cell=(target[2]%4,int(target[1].split("-")[1]),int(first.predicate.split("-")[1]),
              int(second.predicate.split("-")[1]),int(target[3].split("-")[1]),ROLES.index((target[4],target[6])))
    except (ValueError,IndexError):raise ValueError("outside law schema")
    require(target[1] in tuple(f"ctx-{i}"for i in range(4)) and all(0<=j<n for j,n in zip(cell,SHAPE)),"outside law schema")
    return cell

def collect(owner):
    """Source-only joined histories; no fixture sample/held arguments."""
    compact_inventory(owner);epoch=owner._atlas.epoch
    ids={_id(row.scope,row.event)for _,row in owner._active.values()}
    prefixes={};targets=[];owners={};groups={};qualified=0
    for event_id in sorted(ids):
        try:q=qualify(owner,event_id)
        except ValueError:continue # actual disputed field/event cannot be a training example
        if q is None:continue
        r=q.row;qualified+=1
        for entity in (r.left,r.right):require(owners.setdefault(entity,r.partition)==r.partition,"endpoint partition overlap")
        for group in q.groups:require(groups.setdefault(group,r.partition)==r.partition,"group overlap")
        if r.predicate.startswith("prep-"):
            prefixes.setdefault((r.scope,r.context,r.time,r.right,r.partition),[]).append(q)
        elif r.predicate.startswith("act-"):targets.append(q)
    cells={};data={f:{"fit":[],"validate":[]}for f in FEATURES};proof=[];chains=0;invalid={f:0 for f in FEATURES}
    for target in targets:
        t=target.row
        seconds=prefixes.get((t.scope,t.context,t.time-1,t.left,t.partition),())
        if len(seconds)!=1:continue
        second=seconds[0];r=second.row;firsts=prefixes.get((r.scope,r.context,r.time-1,r.left,r.partition),())
        if len(firsts)!=1:continue
        first=firsts[0]
        if not same(first.after,second.before)or not same(second.after,target.before):continue
        cell=coordinates(first.row,second.row,addr((t.scope,t.context,t.time),t.predicate,t.left),owner.roles)
        require(cell not in cells,"duplicate context cell across fit/cal histories");cells[cell]=t.partition
        chains+=1;proof.extend(first.pins+second.pins+target.pins)
        for f in FEATURES:
            if f not in target.before or f not in target.after or target.before[f][0]!=target.after[f][0]:invalid[f]+=1;continue
            alpha=alpha_of(target.before[f][1],target.after[f][1])
            if alpha is None:invalid[f]+=1;continue
            data[f][t.partition].append((cell,alpha))
    require(owner._atlas.epoch==epoch,"concurrent source history")
    proof_digest=sha256(encode([owner._owner.namespace,sorted(proof)])).hexdigest()
    result={}
    for f,parts in data.items():
        result[f]={}
        for part,rows in parts.items():
            rows.sort(key=lambda r:r[0])
            result[f][part]=(np.array([x for x,y in rows],dtype=int).reshape(-1,len(SHAPE)),np.array([y for x,y in rows]))
    return result,proof_digest,dict(chains=chains,qualified_events=qualified,invalid=invalid,source_receipts=len(proof),epoch=epoch,groups=tuple(sorted(groups)))
