"""Detached exact finite inventory qualification, not exchangeability or source authority."""
from dataclasses import dataclass,field
from fractions import Fraction
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode
from .candidate_set_calibration import RankedObservation,_array,_risk,_name

@dataclass(frozen=True)
class InventoryRankCalibration:
    risk:tuple
    observed_sizes:tuple
    group_scores:tuple
    order_rank:int
    threshold:tuple|None
    identity_sha:str
    exchangeability_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class InventoryRankSet:
    candidates:tuple
    status:str
    calibration_sha:str
    size_observed:bool
    exchangeability_verified:bool=field(default=False,init=False)
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def fit_inventory_rank(rows,*,risk=(1,10)):
    numerator,denominator=_risk(risk)
    if type(rows)is not tuple or not 1<=len(rows)<=4096:raise ValueError('bounded calibration rows')
    groups={};sizes=set();receipts=[]
    for row in rows:
        if type(row)is not RankedObservation or not _name(row.group)or row.observed not in row.candidates:raise ValueError('observed calibrated match required')
        x=_array(row.candidates,row.distances);n=len(x);k=int((x<=x[row.candidates.index(row.observed)]).sum())
        sizes.add(n);groups[row.group]=max(groups.get(row.group,Fraction(0)),Fraction(k,n))
        receipts.append((row.group,row.candidates,tuple(map(float,x)),row.observed))
    G=len(groups);rank=((G+1)*(denominator-numerator)+denominator-1)//denominator
    threshold=None if rank>G else sorted(groups.values())[rank-1]
    wire=lambda v:(v.numerator,v.denominator)
    outgroups=tuple((k,wire(v))for k,v in sorted(groups.items()));size_tuple=tuple(sorted(sizes))
    th=None if threshold is None else wire(threshold)
    digest=sha256(encode(dict(version='goa.inventory-fraction-rank.v1',risk=risk,sizes=size_tuple,groups=outgroups,rank=rank,threshold=th,observations=tuple(receipts)))).hexdigest()
    return InventoryRankCalibration(risk,size_tuple,outgroups,rank,th,digest)

def apply_inventory_rank(calibration,*,candidates,distances,guard=True):
    if type(calibration)is not InventoryRankCalibration or type(guard)is not bool:raise ValueError('typed inventory rank policy')
    x=_array(candidates,distances);n=len(x);known=n in calibration.observed_sizes
    if guard and not known:return InventoryRankSet(candidates,'unqualified_inventory_full_set',calibration.identity_sha,False)
    if calibration.threshold is None:return InventoryRankSet(candidates,'insufficient_groups_full_set',calibration.identity_sha,known)
    q=Fraction(*calibration.threshold)
    if not 0<q<=1:raise ValueError('invalid fractional rank threshold')
    # integer cross-multiply exactly, including all worst-rank ties
    ranks=np.sum(x[None,:]<=x[:,None],axis=1)
    keep=tuple(c for c,k in zip(candidates,ranks,strict=True)if int(k)*q.denominator<=n*q.numerator)
    return InventoryRankSet(keep,'numeric_inventory_set_only'if known else'exploratory_out_of_size_numeric_only',calibration.identity_sha,known)

def deterministic_subsets(rows,*,sizes=(4,6,8,10,12),seed=27601):
    """Retain observed match, sample distractors within each actor; no new truth vote."""
    if type(rows)is not tuple or type(sizes)is not tuple or not sizes or any(type(n)is not int or not 2<=n<=256 for n in sizes)or len(set(sizes))!=len(sizes)or type(seed)is not int:
        raise ValueError('bounded explicit calibration subset policy')
    out=[];rng=np.random.default_rng(seed)
    for row in rows:
        if type(row)is not RankedObservation or not _name(row.group)or row.observed not in row.candidates:raise ValueError('observed calibrated match required')
        _array(row.candidates,row.distances);n=len(row.candidates);i=row.candidates.index(row.observed)
        perm=rng.permutation([j for j in range(n)if j!=i])
        for k in sorted(set((*sizes,n))):
            if k>n:continue
            ids=sorted((i,*map(int,perm[:k-1])))
            out.append(RankedObservation(row.group,tuple(row.candidates[j]for j in ids),tuple(row.distances[j]for j in ids),row.observed))
    if len(out)>4096:raise ValueError('aggregate calibration subset cap')
    return tuple(out)
