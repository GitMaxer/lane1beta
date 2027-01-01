"""Exact budget impossibility certificate for fixed pending positive batches.
Assumptions: only a qualified actual batch advances its own cursor; every
success costs exactly nominal (FP32 contract) or ≥nominal−declared tolerance
(real-dyadic common contract). No negative/refund, bypass, alternate plan or
virtual stock shadow. Terminal refusal only, not a learned routing decision.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from hashlib import sha256
import json

def pair(x):return (x.numerator,x.denominator)
def exact_pair(v):
 if not isinstance(v,(tuple,list)) or len(v)!=2 or any(type(x) is not int for x in v) or v[1]<=0:raise ValueError('canonical dyadic/rational pair')
 return F(*v)
def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def certify(masses,cursor,spent,budget,*,tolerance=(0,1),mode='physical'):
 if mode!='physical' or len(masses)!=2 or len(cursor)!=2:raise ValueError('two physical columns only')
 m=tuple(tuple(exact_pair(x) for x in z) for z in masses);t=exact_pair(tolerance);s=exact_pair(spent);b=exact_pair(budget)
 if not 0<=s<=b or not 0<=t<=F(1,10_000_000) or any(v<=0 for z in m for v in z) or any(type(c) is not int or not 0<=c<=len(z) for c,z in zip(cursor,m,strict=True)):raise ValueError('valid nonnegative spent/budget/cursors')
 pending=tuple(tuple(max(F(0),v-t) for v in z[c:]) for z,c in zip(m,cursor,strict=True));lower=sum((v for z in pending for v in z),F(0));remaining=b-s;denial=lower>remaining
 data=dict(scope='fixed_physical_plan_lower_bound',masses=[[pair(v) for v in z] for z in m],cursor=list(cursor),spent=pair(s),budget=pair(b),tolerance=pair(t),pending_count=sum(map(len,pending)),required_lower=pair(lower),remaining=pair(remaining),deficit=pair(max(F(0),lower-remaining)),status='terminal_budget_refusal' if denial else 'not_proven_impossible')
 return dict(data,sha=digest(data))

def verify(receipt):
 r=certify(receipt['masses'],receipt['cursor'],receipt['spent'],receipt['budget'],tolerance=receipt['tolerance']);return digest(r)==digest(receipt)
