"""Synthetic native HKB component fixture, never a physical event receipt."""
import numpy as np
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore

def make_bank(seed=31,width=256,n=96,zones=4,roles=(24,24,16),bank_type=NativeKnowledgeCore):
    rng=np.random.default_rng(seed);lay=Layout(roles,width)
    bank=bank_type(zones,lay,capacity=n+2,seed=seed)
    # Synthetic component receipts, NOT observed Flat physical events.
    for i in range(n):
        c=HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles])
        z=i%zones;energy=[float(k==z) for k in range(zones)]
        a=bank.plan(c,energy,[0.]*zones,[.5]*4,1)
        assert bank.acquire(f'p{i:05}',c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    return bank,rng


def activation(bank,c,budget=None):
    return bank.plan(c,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones if budget is None else budget)


def records(result):
    return tuple((h.source,h.fields,h.interactions,h.score,h.zap_weight) for h in result.hits)


