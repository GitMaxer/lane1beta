"""Component-only authority/receipt overhead, without fabricated native success.

Counts native bank.pages property accesses, full bank fingerprint calls and
same-bank C page bytes. Not detached HKB KnowledgeBody.read counts. No ticks,
no geometry or language quality claim. Median paired cold wrapper entry/exit
cost, preparation separately. Tracemalloc peak is Python allocation, not RSS.
"""
from __future__ import annotations

import json
from statistics import median
from time import perf_counter_ns
import tracemalloc
from types import SimpleNamespace

import numpy as np

from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Event,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from .role_bridge import prepare_native_read,open_native_read


class CountingBank(NativeKnowledgeCore):
    def __init__(self,width,capacity):
        self.page_calls=0;self.fingerprint_calls=0
        super().__init__(2,Layout(width=width),capacity=capacity)
    @property
    def pages(self):
        self.page_calls+=1
        return super().pages
    def fingerprint(self):
        self.fingerprint_calls+=1
        return super().fingerprint()
    def reset_counts(self):
        self.page_calls=self.fingerprint_calls=0


class Owner:
    def __init__(self):
        self.moe_cortex=SimpleNamespace(n_columns=2,columns=[])


def run_one(width,n):
    bank=CountingBank(width,n);owner=Owner();rng=np.random.default_rng(width+n)
    # Synthetic Event values build a deterministic memory fixture only.
    for i in range(n):
        h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=k) for k in bank.layout.roles])
        p=bank.plan(h,[1.,1.],[0.,0.],[.5]*4,2)
        assert bank.acquire(f'p{i:04}',h,p,Event(h.fingerprint,i+1,i%2,1,1,.9,True))
    view=CoordinateView(owner,bank);adapter=NKB2GeometryPort(owner,bank,view)
    refs=tuple(view.address(f'p{i:04}',r) for i,r in enumerate(ROLES))
    bank.reset_counts();t=perf_counter_ns();read=prepare_native_read(adapter,refs,atlas_digest='a'*64)
    prep=dict(ns=perf_counter_ns()-t,page_calls=bank.page_calls,fingerprint_calls=bank.fingerprint_calls)
    before=bank.fingerprint()
    def baseline():
        with adapter.open(read.lease,mode='observe',budget=2,record_dendrites=False) as receipt:
            assert not receipt
    def bridge():
        with open_native_read(adapter,read,mode='observe',budget=2) as receipt:
            assert not receipt
        assert len(receipt)==1 and not receipt[0].windows
    arms={'existing':baseline,'goa_bridge':bridge};results={k:[] for k in arms}
    for i in range(7):
        order=list(arms) if i%2==0 else list(reversed(arms))
        for k in order:
            bank.reset_counts();t=perf_counter_ns();arms[k]();elapsed=perf_counter_ns()-t
            results[k].append(dict(ns=elapsed,page_calls=bank.page_calls,fingerprint_calls=bank.fingerprint_calls))
    summary={}
    for k,fn in arms.items():
        tracemalloc.start();fn();_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        rows=results[k];summary[k]=dict(median_ns=median(x['ns'] for x in rows),
                                       page_calls=rows[0]['page_calls'],fingerprint_calls=rows[0]['fingerprint_calls'],
                                       python_peak_bytes=peak)
        assert len({(x['page_calls'],x['fingerprint_calls']) for x in rows})==1
    assert bank.fingerprint()==before
    return dict(width=width,pages=n,bank_page_bytes=bank.page_bytes,preparation=prep,
                arms=summary,repetitions=7,bank_unchanged=True,physical_ticks=0)


def run():
    return dict(scope='synthetic bank/owner, no windows or physical claims',rows=[run_one(w,n) for w in (256,512) for n in (8,32,128)])


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
