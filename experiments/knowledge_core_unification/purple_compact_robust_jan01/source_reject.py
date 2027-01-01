"""Replay held source-invalid geometric proposal through actual RepairGate.
No content substitution; refusal must retain damaged M as stale.
"""
from pathlib import Path
import json
import numpy as np
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..hkb.compact_hybrid import CompactPage,FIXED
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.carrier import CodecPolicy,CompactM,raw_cost
from .gate import RepairGate
from .benchmark import correlated,group,damage,mutated,validate
from . import structured,parity

def run():
    seed=22941;regime='correlated-skew';width=512;b,states,places,_=correlated(seed,regime);ss=group(b,states,places,width,regime);g=RepairGate(b,CodecPolicy(('sense',),seed,'compact','sticky',48*4096+65536,1<<20,128<<10),1<<30);target_keys={s.key for s in ss};rest=[]
    for w in states:
        k=key(w,places[w])
        if k not in target_keys:rest.append(Slot.from_facts(k,factual(b,_probe(k))))
    old=g.issued;w='datum-0000';d=g.commit(g.prepare(old,(Write(report('obs-single-extra','red',w,states[w],place=('lab','unqualified',7)),None),)));p=CompactPage.capture(b,ss,width,seed,'bound',policy=FIXED);assert p is not None;pages=[p]+[CompactPage.capture(b,(s,),256,seed,'hybrid')for s in rest];assert all(pages);pages=tuple(sorted(pages,key=lambda q:min(s.key for s in q.slots)));m=CompactM.assemble(b,g.policy,d.epoch,pages);assert sum(raw_cost(q.slots,q.width,q.geo)for q in pages)<=g.policy.layout_budget;g.issue(m,d);index=next(i for i,q in enumerate(g.issued.pages)if q is p);old=g.issued;budget=max(640,len(p.payload)//4+320);ticket=g.enroll_repair(index,method='structured',extra_cap=budget);h=ticket.header;rng=np.random.default_rng(seed+width+600+20000+6400+2);missing=damage(len(p.payload),rng,'word',64);damaged=mutated(p.payload,missing);symbols=parity.unpack9(ticket.redundancy,h.anchor_r);status,candidate=structured.repair(ticket.desc,h,damaged,missing,symbols,ticket.block_hashes);assert status=='semantic_proposal'and candidate is not None;valid,fields=validate((ticket.desc,),candidate);assert not valid
    object.__setattr__(p,'payload',damaged);assert not old.current();r=g.repair_page(ticket,missing,allow_semantic=True);assert r['status']=='repair_refused'and g.issued is old and not old.current()and old.read_batch((ss[0].key,))[0][1]is None
    result=dict(seed=seed,regime=regime,width=width,geo='bound',missing=len(missing),source_free_status=status,source_qualified=valid,fields_before_mismatch=fields,actual_gate=r['status'],old_stale=True,source_epoch=old.epoch,source_root=old.source_seal,source_unchanged=g.guard.current(),ticket_still_pending=g._repair_ticket is ticket)
    Path(__file__).with_name('source_reject_results.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':run()
