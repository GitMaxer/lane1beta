from time import perf_counter
from ..purple_hkb_fast_tape_jan01.bench import memory as base_tape_memory
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_patch_bank_jan01.bank import heap
from .authority import Issuer

def tape_memory(g):
    m=base_tape_memory(g)
    if type(g)is Issuer:
        seen=set();owner=heap(g.owner,seen);guard=heap(g.guard,seen);incidence=heap(g.incidence,seen);tape=heap(g.tape,seen);backing=g.backing_heap(seen)
        m.update(owner_heap=owner,guard_heap=guard,incidence_heap=incidence,tape_additional_heap=tape+backing,
                 private_backing_heap=backing,total_heap=owner+guard+incidence+tape+backing)
    return m
def source_summary_metered(bundles,prior,report):
    r=source_summary(bundles,prior,report)
    for row,b in zip(r["owners"],bundles):row["source_memory"]=tape_memory(b.gate)
    r["source_heap_total"]=sum(row["source_memory"]["total_heap"]for row in r["owners"])
    return r
def wrap(bundle):
    t=perf_counter();old=tape_memory(bundle.gate);bundle.gate=Issuer(bundle.gate);new=tape_memory(bundle.gate)
    meta=dict(target_ms=(perf_counter()-t)*1000,old_heap=old["total_heap"],new_heap=new["total_heap"],extra_heap=new["total_heap"]-old["total_heap"])
    if bundle.guard is not None:
        t=perf_counter();old=tape_memory(bundle.guard);bundle.guard=Issuer(bundle.guard);new=tape_memory(bundle.guard)
        meta.update(guard_ms=(perf_counter()-t)*1000,guard_old_heap=old["total_heap"],guard_new_heap=new["total_heap"],guard_extra_heap=new["total_heap"]-old["total_heap"])
    return meta

