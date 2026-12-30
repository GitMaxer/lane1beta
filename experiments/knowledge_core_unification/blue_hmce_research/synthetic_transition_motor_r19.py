"""Detached favorable low-rank and adverse group-local source transition fixtures."""
import numpy as np
from ordered_transition_motor_r19 import PairEvidence,raw,native_motor,sha
SEEDS=(6201,6203,6205,6207)
def fixture(seed,shared):
 rng=np.random.default_rng(seed);Q,_=np.linalg.qr(rng.normal(size=(64,64)));p=[]
 for g in range(6):
  # Both literal orderings of the same stable pair. Shared law: dominant
  # rank-one reflection and small source-specific orthogonal residual.
  # Adverse law: independent group directions, no observed transferable law.
  split='fit'if g<2 else'cal'if g<4 else'heldout';sgn=1 if g%2==0 else -1;mag=.54+.025*((g%3)-1)
  u=mag*Q[:,0]+.055*Q[:,12+g]if shared else mag*Q[:,22+g]+.055*Q[:,32+g];anchor=np.sqrt(1.-u@u)*Q[:,2+g];v=(raw(anchor+sgn*u),raw(anchor-sgn*u));keys=tuple(sorted(sha(f'{seed}:g{g}:event{i}'.encode())for i in range(2)));raws=tuple(sha(f'{seed}:g{g}:literal{i}'.encode())for i in range(2));obs=tuple(sha(f'{seed}:g{g}:synthetic-observation{i}'.encode())for i in range(2));p.append(PairEvidence(str(g),split,sha(f'{seed}:synthetic-owner'.encode()),sha(f'{seed}:synthetic-ledger'.encode()),keys,raws,v,tuple(native_motor(x)for x in v),(2*g,2*g+1),obs))
 return tuple(p)
