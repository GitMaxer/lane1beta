"""Severe churn benchmark: fixed tight cap, pending and explicit same-cap repair."""
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
from dataclasses import asdict
import json,sys,resource
import numpy as np
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy,raw_cost
from ..purple_compact_sole_jan01.gate import CompactGate,combined_cost
from ..purple_compact_scale_jan01.gate import ScaleGate
from ..purple_compact_scale_jan01.planner import ScalePolicy
from ..purple_compact_structure_jan01.benchmark import check,structural_cap
from .gate import ChurnGate
from .planner import ChurnPolicy
from .world import world,preregister,CYCLES
MODES=('context','v4','bounded2','bounded3','flat')
HELD=((22611,128,'dense'),(22617,256,'mixed'))

def ms(fn):
    t=perf_counter();r=fn();return r,(perf_counter()-t)*1e3

def raw_bytes(g):return sum(raw_cost(p.slots,p.width,p.geo)for p in g.issued.pages if p.geo!='flat')
def make_gate(mode,seed,n,regime,layout,cap):
    b,_,_,_=world(seed,n,regime);p=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else'context'if mode=='context'else'sticky',layout,256<<10,128<<10)
    if mode=='v4':return ScaleGate(b,p,cap)
    if mode in ('bounded2','bounded3'):return ChurnGate(b,p,cap,ChurnPolicy(absorb_triples=8 if mode=='bounded3'else 0,max_local_checks=512,max_local_slots=48,allow_global=False))
    return CompactGate(b,p,cap)

def cap_preflight(seed,n,regime,specs):
    # Fixed control storage only, not a held read/answer outcome. The complete
    # flat control source trajectory gives a common durable-wire ceiling.
    ctl=make_gate('context',seed,n,regime,structural_cap(n,regime),1<<30);initial_context=ctl.allocation()['combined'];raw=raw_bytes(ctl);layout=raw+4096
    flat=make_gate('flat',seed,n,regime,layout,1<<30);initial_flat=flat.allocation()['combined'];peak=initial_flat;roots=[]
    for spec in specs:
        delta=flat.commit(flat.prepare(flat.issued,spec.ops(flat.owner)));m=flat.build_candidate(delta);r=flat.issue(m,delta);peak=max(peak,flat.allocation()['combined']);roots.append((r.epoch,r.source_seal))
    allowance=max(0,initial_context-initial_flat)+8192;cap=peak+allowance
    return dict(raw_context_initial=raw,layout=layout,flat_initial=initial_flat,context_initial=initial_context,flat_peak=peak,allowance=allowance,combined_cap=cap,roots=roots)

class Arm:
    def __init__(self,mode,seed,n,regime,layout,cap):self.mode=mode;self.gate,self.build_ms=ms(lambda:make_gate(mode,seed,n,regime,layout,cap));self.stopped=None
    def advance(self,spec):
        g=self.gate;old=g.issued;before_cap=g.combined_budget;before_raw=g.policy.layout_budget;before_epoch=old.epoch;before_generation=old.generation;before_root=old.source_seal
        delta,cms=ms(lambda:g.commit(g.prepare(old,spec.ops(g.owner))));assert not old.current()and g.pending is delta
        expected=records(delta.root);unchanged={id(p):p.seal for p in old.pages if all(s.key in expected and tuple(expected[s.key])==(hex(s.mask),s.proof)for s in p.slots)}
        # Every operation first attempts the normal mode; failure must leave
        # pending intact and never answers from retired M. Explicit same-cap
        # full rebuild is measured separately, not hidden in local latency.
        pending=False;reason=None;terminal=False;recovery_ms=0.;build_ms=0.;issue_ms=0.;candidate=None;new=None;normal_need=None;recovery_need=None;t=perf_counter()
        try:
            candidate,build_ms=ms(lambda:g.build_candidate(delta));assert sum(raw_cost(p.slots,p.width,p.geo)for p in candidate.pages if p.geo!='flat')<=before_raw
            normal_need=combined_cost(candidate,g.incidence,delta.root)['combined'];new,issue_ms=ms(lambda:g.issue(candidate,delta))
        except (ValueError,TypeError,OverflowError)as exc:
            pending=True;reason=str(exc);assert g.pending is delta and g.issued is old and not old.current()and old.read_batch((spec.affected[0],))[0][1]is None and g.combined_budget==before_cap and g.policy.layout_budget==before_raw
        normal_ms=(perf_counter()-t)*1e3
        local_checks=getattr(getattr(g,'geometry',None),'local_checks',None)
        if pending:
            t=perf_counter()
            try:
                candidate=g.build_candidate(delta,rebuild=True);assert sum(raw_cost(p.slots,p.width,p.geo)for p in candidate.pages if p.geo!='flat')<=before_raw;recovery_need=combined_cost(candidate,g.incidence,delta.root)['combined'];new=g.issue(candidate,delta,budget=before_cap)
            except (ValueError,TypeError,OverflowError)as exc:
                terminal=True;self.stopped=str(exc);assert g.pending is delta and g.issued is old and not old.current()and g.combined_budget==before_cap and g.policy.layout_budget==before_raw
            recovery_ms=(perf_counter()-t)*1e3
        if terminal:return dict(status='terminal_pending',reason=reason,recovery_reason=self.stopped,commit_ms=cms,normal_ms=normal_ms,recovery_ms=recovery_ms,total_ms=cms+normal_ms+recovery_ms,local_checks=local_checks,normal_candidate_wire=normal_need,recovery_candidate_wire=recovery_need,epoch=delta.epoch,root=delta.source_seal,unchanged=len(unchanged),reused=0,cap=before_cap,raw_cap=before_raw)
        assert new.current()and g.pending is None and not old.current()and g.combined_budget==before_cap and g.policy.layout_budget==before_raw and g.allocation()['combined']<=before_cap
        assert set(new.memory._index)==set(expected)
        reused={id(p)for p in new.pages}&{id(p)for p in old.pages};assert reused<=set(unchanged)
        absorbed=set(candidate.stats.get('absorbed_page_seals',()));actual={pid for pid,seal_ in unchanged.items()if seal_ in absorbed};assert len(actual)==len(absorbed)
        auto=candidate.stats.get('global_fallback',False)
        if self.mode in ('v4','bounded2','bounded3')and not pending and not auto:assert reused==set(unchanged)-actual,(self.mode,spec.label,'unrelated pages rebuilt')
        if self.mode.startswith('bounded'):assert not auto,'hidden global repack'
        if spec.label.endswith('single-witness'):assert new.generation==before_generation and new.source_seal==before_root and new.epoch>before_epoch,'source-only M changed'
        return dict(status='recovered_pending'if pending else'current',reason=reason,commit_ms=cms,build_ms=build_ms,issue_ms=issue_ms,normal_ms=normal_ms,recovery_ms=recovery_ms,total_ms=cms+normal_ms+recovery_ms,local_checks=local_checks,normal_candidate_wire=normal_need,recovery_candidate_wire=recovery_need,epoch=new.epoch,root=new.source_seal,unchanged=len(unchanged),reused=len(reused),absorbed=len(absorbed),auto_global=auto,explicit_rebuild=pending,metrics=dict(new.metrics),plan=dict(candidate.stats),combined=g.allocation()['combined'],raw_cost=raw_bytes(g),pages=len(new.pages),cap=before_cap,raw_cap=before_raw)

def run(seed,n,regime):
    specs,keys,pin=preregister(seed,n,regime);print(seed,'preregister',len(specs),pin,flush=True);caps=cap_preflight(seed,n,regime,specs);print(seed,'caps',{k:v for k,v in caps.items()if k!='roots'},flush=True);layout,cap=caps['layout'],caps['combined_cap']
    arms={};failed_bootstrap={}
    for mode in MODES:
        try:arms[mode]=Arm(mode,seed,n,regime,layout,cap)
        except ValueError as exc:failed_bootstrap[mode]=str(exc);print(seed,mode,'bootstrap refusal',exc,flush=True)
        else:print(seed,mode,'built',round(arms[mode].build_ms,1),arms[mode].gate.allocation()['combined'],raw_bytes(arms[mode].gate),flush=True)
    assert 'flat'in arms;ref=arms['flat'];initial={m:dict(build_ms=a.build_ms,combined=a.gate.allocation()['combined'],raw=raw_bytes(a.gate),pages=len(a.gate.issued.pages),planner=a.gate.geometry.accounting()if hasattr(a.gate,'geometry')else {})for m,a in arms.items()};rows=[];rng=np.random.default_rng(seed+995);t=perf_counter()
    for i,spec in enumerate(specs):
        phase={};ordered=['flat']+[m for m in rng.permutation(MODES)if m!='flat'and m in arms]
        for mode in ordered:
            a=arms[mode]
            if a.stopped is None:phase[mode]=a.advance(spec)
        # Reference flat preflight must remain live at the exact same fixed cap.
        assert ref.stopped is None;source=ref.gate.owner.dumps();root=ref.gate.issued.source_seal;epoch=ref.gate.issued.epoch;assert (epoch,root)==tuple(caps['roots'][i])
        # Full source inventory audit every cycle and at every acquisition;
        # otherwise affected + 16 deterministic old/negative keys. Issuance
        # itself verifies all changed source fields + old page seals each phase.
        full=i%7==6 or spec.label.endswith(('acquire','qualify')) or i==len(specs)-1
        query=keys if full else tuple(dict.fromkeys(spec.affected+tuple(keys[int(j)]for j in rng.choice(len(keys),16,replace=False))))
        truth={k:factual(ref.gate.owner,_probe(k)).paired for k in query if factual(ref.gate.owner,_probe(k)).paired.rows}
        for mode,a in arms.items():
            if mode not in phase:continue
            row=phase[mode];assert a.gate.owner.dumps()==source and row['epoch']==epoch and row['root']==root
            if a.stopped is not None:continue
            p=q=0;t0=perf_counter()
            for j in range(0,len(query),32):x,y=check(query[j:j+32],a.gate.issued.read_batch(query[j:j+32]),truth);p+=x;q+=y
            row.update(audit_positive=p,audit_negative=q,audit_ms=(perf_counter()-t0)*1e3,full_audit=full)
        rows.append(dict(index=i,label=spec.label,affected=spec.affected,epoch=epoch,source_root=root,rows=phase,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if i%7==6 or any(v['status']!='current'or v.get('auto_global')for v in phase.values()):print(seed,i,spec.label,[(m,v['status'],round(v['normal_ms'],1),round(v['recovery_ms'],1),v.get('auto_global'),v.get('absorbed'))for m,v in phase.items()],flush=True)
        path=Path(__file__).with_name(f'held_{seed}.json');path.write_text(json.dumps(dict(seed=seed,n=n,regime=regime,preregister_sha=pin,spec_count=len(specs),caps=caps,bootstrap_refusals=failed_bootstrap,initial=initial,phases=rows,elapsed_s=perf_counter()-t,complete=False),indent=2,allow_nan=False)+'\n')
    result=dict(seed=seed,n=n,regime=regime,preregister_sha=pin,spec_count=len(specs),caps=caps,bootstrap_refusals=failed_bootstrap,initial=initial,phases=rows,elapsed_s=perf_counter()-t,complete=True);path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result
if __name__=='__main__':run(*HELD[int(sys.argv[1])])
