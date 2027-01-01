"""Preregistered support-only selection and separate synthetic source author.
Selection never receives Sample.states, coefficient values or held answers.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from itertools import product,combinations
import numpy as np
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,Sample,FEATURES
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_local_tt_jan01.patch import Block
from ..purple_hkb_fast_tape_jan01.gate import Write
BUDGET=16
@dataclass(frozen=True,slots=True)
class Address:
    cell:tuple
    part:str
    tag:str
def select_domain(fit_cells,cal_cells):
    """Only address occupancy; independent cal labels are not accessed.
    Choose lowest fit count >=24 with cal count <12 from fixed 16 blocks."""
    x=np.asarray(fit_cells);c=np.asarray(cal_cells);rows=[]
    for p,k in product(range(4),repeat=2):
        b=Block(((0,(p,)),(1,(k,))));n=int(b.mask(x).sum());m=int(b.mask(c).sum())
        if n>=24 and m<12:rows.append((n,m,p,k,b))
    if not rows:return None,None
    n,m,p,k,b=min(rows,key=lambda a:a[:4]);return b,dict(fit_count=n,cal_count=m,phase=p,context=k)
def pool_addresses(seed,occupied):
    # Occupied coordinates only prevent collisions; never access held targets.
    cells=[c for c in product(*map(range,SHAPE))if c not in occupied]
    order=np.random.default_rng(seed+70001).permutation(len(cells))
    parts={"fit":[],"validate":[]}
    for n,i in enumerate(order):
        c=cells[int(i)];part="fit"if n%2==0 else "validate";k=int(np.ravel_multi_index(c,SHAPE))
        parts[part].append(Address(c,part,f"author-{'f'if part=='fit'else'c'}-{k}"))
    return parts
def coverage(cells,block):
    a=np.asarray(cells,dtype=int).reshape(-1,len(SHAPE));inside=a[block.mask(a)]
    levels=[len(np.unique(inside[:,i]))if len(inside)else 0 for i in range(len(SHAPE))]
    pair=sum(len({(int(v[i]),int(v[j]))for v in inside})for i,j in combinations(range(len(SHAPE)),2))
    return dict(n=len(inside),levels=levels,pairs=pair)
def select_addresses(pool,fit_cells,cal_cells,block,policy):
    result=[]
    for part,existing in (("fit",fit_cells),("validate",cal_cells)):
        addresses=pool[part]
        if policy=="passive":picked=addresses[:BUDGET]
        else:
            assert policy=="targeted"
            # Pool order is seeded before labels. Greedy lexicographic
            # address-level support counts and pair counts, ties by pool order.
            candidates=[a for a in addresses if block.contains(a.cell)]
            assert len(candidates)>=BUDGET
            seen=[tuple(x)for x in existing if block.contains(x)];picked=[]
            for _ in range(BUDGET):
                def score(a):
                    v=a.cell
                    lv=sum(sum(x[i]==v[i]for x in seen)==0 for i in range(len(SHAPE)))
                    missing=sum(not any(x[i]==v[i]and x[j]==v[j]for x in seen)for i,j in combinations(range(len(SHAPE)),2))
                    freq=sum(sum(x[i]==v[i]for x in seen)for i in range(len(SHAPE)))
                    return (lv,missing,-freq)
                a=max(candidates,key=score);candidates.remove(a);picked.append(a);seen.append(a.cell)
        result+=picked
    assert len({a.cell for a in result})==2*BUDGET
    return tuple(result)
def coefficient(w,cell,block,regime):
    if not block.contains(cell):return w.oracle(cell)
    if regime=="random":
        b=int.from_bytes(sha256(str((w.seed,cell,"active-random")).encode()).digest()[:8],"big")
        return .10+.80*(b/(2**64-1))
    R=np.array([[np.cos(1.13),-np.sin(1.13)],[np.sin(1.13),np.cos(1.13)]])
    z=np.array([1.,0.])
    for i,j in enumerate(cell):
        m=w.oracle_matrices[i][j]
        if i==1:m=R@m
        z=z@m
    return .5+.4*z[0]
def author(w,a,block,regime):
    """New entity/chain source author using independent per-address RNG.
    Only called AFTER selection, by fixture authority, never by selector."""
    k=int(np.ravel_multi_index(a.cell,SHAPE));rng=np.random.default_rng(w.seed*8192+k+(0 if a.part=="fit"else 10000000))
    # No feature17 new samples: unrelated existing rule remains exact.
    fields=(8,27,35)
    def state():
        out={}
        for f in fields:
            p=np.roll(np.array([.62,.26,.12]),int(rng.integers(3)))+rng.uniform(-.015,.015,3)
            out[f]=tuple(map(float,p/p.sum()))
        return out
    p0,p1,p2=state(),state(),state();p3={}
    for f,alpha in ((8,coefficient(w,a.cell,block,regime)),(27,float(rng.uniform(.12,.88)))):
        p=np.asarray(p2[f]);p3[f]=tuple(map(float,(1-alpha)*p+alpha*np.roll(p,1)))
    p3[35]=tuple(map(float,rng.dirichlet(np.ones(3))))
    return Sample(a.cell,tuple(f"{a.tag}-{i}"for i in range(4)),f"ctx-{a.cell[1]}",
                  (300 if a.part=="fit"else 500)+a.cell[0]+4*(k%5),a.part,(p0,p1,p2,p3),a.tag)
def filter_rule(s,block):
    return replace(s,states=tuple({f:p for f,p in state.items()if f!=17}for state in s.states))if block.contains(s.cell)else s
def drift(w,samples,block,regime,held=False):
    out=[]
    for s in samples:
        if not block.contains(s.cell):continue
        p=np.asarray(s.states[2][8]);a=coefficient(w,s.cell,block,regime)
        q=dict(s.states[3]);q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
        prefix="held-truth"if held else("fit"if s.partition=="fit"else"cal")
        for group in ("red","blue"):
            out.append(Write(paired(s.tag+"-event-2",prefix+"-"+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],q,
                                    place=("lab",s.context,s.time),revision=1),0))
    return out
def acquisition(samples,revision=0):
    out=[]
    for s in samples:
        prefix="new-fit-author"if s.partition=="fit"else"new-cal-author"
        for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
            for grp in ("red","blue"):
                out.append(Write(paired(s.tag+f"-event-{j}",prefix+"-"+grp,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],
                                        place=("lab",s.context,s.time-2+j),revision=revision),None if revision==0 else revision-1))
    return out
