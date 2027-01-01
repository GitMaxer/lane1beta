"""Nominal one-facet proposal ranking. No actual current route authority."""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import P

def rank(p,candidates,safe):
    p=np.asarray(p,dtype=float);assert p.shape==(6,) and np.isfinite(p).all() and np.all(p>=0) and abs(p.sum()-1)<1e-10
    eligible=[c for c in candidates if safe[c['zone']]]
    if not eligible:return None
    marg=p@P
    return min(eligible,key=lambda c:(-float(marg[c['zone']]),c['current_mass_units'],c['zone']))

def oracle(eligible,active):
    good=[c for c in eligible if c['zone'] in active];return min(good,key=lambda c:(c['current_mass_units'],c['zone']),default=None)

def metric():return dict(attempts=0,proposed=0,covered=0,nominal_mass_units=0,covered_nominal_mass_units=0)
def update(row,c,active):
    row['attempts']+=1
    if c is None:return
    row['proposed']+=1;row['nominal_mass_units']+=c['current_mass_units'];hit=c['zone'] in active;row['covered']+=hit;row['covered_nominal_mass_units']+=c['current_mass_units'] if hit else 0
