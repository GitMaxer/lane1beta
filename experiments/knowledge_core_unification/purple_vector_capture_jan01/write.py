"""Detached exact candidate under the original one-commit persistent gate.
No new source authority, no monkeypatch or double commit/replay.
"""
from collections import Counter
from dataclasses import asdict
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_hkb_delta_issuance_jan01.issuance import Pending
from ..purple_hkb_public_interface_jan01.interface import SourceChange
from ..purple_concrete_shared_body_jan01.body import op_proofs
from ..purple_persistent_shared_jan01.body import Body,valid_gate
from .capture import revise
class Writer:
    def __init__(self,body,mode='vector'):
        require(type(body)is Body and valid_gate(body.gate)and mode in('ordinary','sorted','vector'),'explicit detached candidate writer');self.body=body;self.mode=mode;self.stats=Counter()
    def write(self,ops):
        b=self.body;g=b.gate;require(valid_gate(g)and g.issued.current(),'source pending or invalid');proofs=op_proofs(b.owner,ops);t=perf_counter_ns();d=g.commit(g.prepare(g.issued,ops));self.stats['commit_ns']+=perf_counter_ns()-t;self.stats['commit_calls']+=1;b._pending_operations=proofs;b.consume();return self.resume()
    def resume(self):
        b=self.body;g=b.gate;d=g.pending;require(valid_gate(g)and type(d)is Pending,'no current pending source');b.last_recovery={};t=perf_counter_ns()
        try:
            if self.mode=='ordinary':c=g.build_candidate(d)
            else:
                try:c=revise(g.issued,d.root,d.affected,g.cache,self.stats,self.mode)
                except (ValueError,TypeError,OverflowError,AttributeError,KeyError):self.stats['candidate_fallback']+=1;c=g.build_candidate(d)
            self.stats['candidate_ns']+=perf_counter_ns()-t;b.last_recovery=dict(c[1]);t=perf_counter_ns();x=g.issue(c,d);self.stats['issue_ns']+=perf_counter_ns()-t;self.stats['issue_calls']+=1
        except (ValueError,TypeError,OverflowError)as exc:
            self.stats['pending']+=1;b.last_recovery=b.last_recovery|dict(refusal=str(exc));return SourceChange(d.epoch,None,d.source_seal,'source_committed_memory_pending',d.affected,b._pending_operations,str(exc))
        try:b.last_audit=b.adapter.refresh();reason=None
        except (ValueError,TypeError,AttributeError)as exc:b.last_audit=dict(refused=str(exc));reason='query certificate pending: '+str(exc)
        result=SourceChange(x.epoch,x.generation,x.source_seal,'source_and_memory_current',d.affected,b._pending_operations,reason);b._pending_operations=()
        if b.tape is not None:
            now=asdict(b.tape.status());b.last_tape=(b.last_tape or{})|{k:now[k]for k in('status','source_epoch','memory_generation','tape_current','law_ready','reason')}
        return result
    def accounting(self):return dict(self.stats)
