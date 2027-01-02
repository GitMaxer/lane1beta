"""Actual stock Flat snapshots; full canonical vs limited registered scan."""
from json import dumps
from statistics import median
from time import perf_counter
from unittest.mock import patch
from ..goa_orange_native_comparability.test_comparability import actual
from .state_pins import registered_weight_pin,runtime_export_pin
from ziwago.organism import trainer_handoff as handoff
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.memory import native_role_resonance as rr,native_knowledge_port as port


def measure(fun):
    chunks=handoff._tensor_chunks;counts=[0,0]
    def counted(t):
        for b in chunks(t):counts[0]+=b.nbytes;counts[1]+=1;yield b
    with patch.object(handoff,'_tensor_chunks',counted):
        start=perf_counter();out=fun();elapsed=(perf_counter()-start)*1000
    return out,elapsed,tuple(counts)


def run():
    rows=[]
    for seed in (47021,47023,47027,47029,47031):
        with actual(seed)as(q,a,h,other):
            clock=(q.chemistry.tick,q.moe_cortex.global_clock_tick);bank=a.bank.fingerprint()
            with rr.role_session(q,a.bank,source=h,mode='observe',record_dendrites=False):
                # Both actual owner-local source-only snapshots start from
                # initialized canonical exporter and the same paused context.
                capture_native_checkpoint(q) # explicit stock preparation outside observer timing
                expected=runtime_export_pin(q,requested=True);weight=registered_weight_pin(q)
                assert expected.runtime_sha and weight.weight_sha
                full_ms=[];compact_ms=[];counts=[]
                for j in range(5):
                    if j%2:
                        c,cm,cb=measure(lambda:registered_weight_pin(q));f,fm,fb=measure(lambda:runtime_export_pin(q,requested=True))
                    else:
                        f,fm,fb=measure(lambda:runtime_export_pin(q,requested=True));c,cm,cb=measure(lambda:registered_weight_pin(q))
                    assert f==expected and c==weight and cb[0]==weight.logical_bytes
                    full_ms.append(fm);compact_ms.append(cm);counts.append((fb,cb))
                assert len(set(counts))==1 and not port._SESSION.get().events and not port._SESSION.get().windows
            assert (q.chemistry.tick,q.moe_cortex.global_clock_tick)==clock and a.bank.fingerprint()==bank and not a.bank.pages
            rows.append(dict(seed=seed,repeats=5,exact_runtime_sha=expected.runtime_sha,registered_weight_sha=weight.weight_sha,slots=len(weight.slots),
                 full_scanned_tensor_bytes=fb[0],registered_scanned_tensor_bytes=cb[0],full_tensor_chunks=fb[1],registered_tensor_chunks=cb[1],
                 full_export_median_ms=median(full_ms),registered_only_median_ms=median(compact_ms),clock_labels=clock,physical_ticks=0))
    return dict(rows=rows,exact_repeated_full_digests=25,exact_repeated_registered_digests=25,physical_ticks=0,
                caveat='5 independent actual fresh small Flat owners, source-only explicit synthetic C in already-open stock observe scope (no learned/source authority). Alternating 5 repeats; actual stock _tensor_chunks bytes count tensor payload only, not metadata/export scalar work or RSS. Registered inventory is exact within named subset, never equivalent to complete runtime or weight state.')


if __name__=='__main__':print(dumps(run(),indent=2))
