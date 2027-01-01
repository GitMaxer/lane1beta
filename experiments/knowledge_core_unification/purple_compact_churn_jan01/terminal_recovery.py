"""Diagnose terminal raw-cap refusal without expanding caps or source replay.
Explicit alternative search is not an implicit runtime fallback.
"""
from pathlib import Path
from dataclasses import replace
from time import perf_counter
import json,sys
from ..hkb.contract import encode
from ..hkb.superposition import Slot,_probe
from ..hkb.joint import factual
from ..purple_hkb_delta_issuance_jan01.directory import records,seal
from ..purple_compact_sole_jan01.carrier import CompactM,raw_cost,materialize as minimum_materialize
from ..purple_compact_sole_jan01.gate import combined_cost
from ..purple_compact_structure_jan01.planner import PlanPolicy
from ..purple_compact_scale_jan01.planner import ScaleGeometry,ScalePolicy,materialize as scale_materialize
from ..purple_compact_structure_jan01.benchmark import check
from .benchmark import Arm
from .world import preregister
D=Path(__file__).parent

def run(seed):
    prior=json.loads((D/f'held_{seed}.json').read_text());n,regime=prior['n'],prior['regime'];specs,keys,pin=preregister(seed,n,regime);assert pin==prior['preregister_sha'];caps=prior['caps'];layout,cap=caps['layout'],caps['combined_cap'];terminal=next(x['index']for x in prior['phases']if x['rows'].get('bounded3',{}).get('status')=='terminal_pending');a=Arm('bounded3',seed,n,regime,layout,cap);t=perf_counter();path=D/f'terminal_recovery_{seed}.json'
    for i,spec in enumerate(specs[:terminal+1]):
        r=a.advance(spec);assert (r['epoch'],r['root'])==tuple(caps['roots'][i]);assert (r['status']=='terminal_pending')==(i==terminal)
    g=a.gate;d=g.pending;assert d is not None and not g.issued.current()and g.combined_budget==cap and g.policy.layout_budget==layout
    ss=[Slot(k,int(v[0],16),v[1])for k,v in records(d.root).items()];facet_count=sum(s.mask.bit_count()for s in ss)
    # Strictly conservative lower bound: raw 4 floats per facet + the
    # independent serialized key/mask/proof components (no punctuation/page headers).
    lower=32*facet_count+sum(len(encode(s.key))+len(encode(hex(s.mask)))+len(encode(s.proof))for s in ss)
    result=dict(seed=seed,n=n,regime=regime,terminal_index=terminal,terminal_label=specs[terminal].label,raw_cap=layout,combined_cap=cap,facet_count=facet_count,slots=len(ss),necessary_raw_lower_bound=lower,terminal_root=d.source_seal,terminal_reason=a.stopped,replay_s=perf_counter()-t,attempts=[],continued=[]);path.write_text(json.dumps(result,indent=2)+'\n');print(seed,'terminal',terminal,'lower',lower,'cap',layout,flush=True)
    for mode in ('wider-neighborhood','global-minimum'):
        t=perf_counter();candidate=None;need=None;raw=None
        try:
            if mode=='wider-neighborhood':
                cache=ScaleGeometry(seed,ScalePolicy(plan=PlanPolicy(max_slots=24,work_budget=8<<20,headroom=0.),chunk_slots=48,reserve_pages=0));candidate=scale_materialize(g.owner,g.policy,d.root,cache,g.issued.memory,rebuild=True)
            else:
                c=minimum_materialize(g.owner,g.policy,d.root,g.issued.memory,rebuild=True)
                candidate=CompactM.assemble(g.owner,g.policy,c.epoch,c.pages,None,dict(c.stats)) # do not retain extra planner geometry cache
            raw=sum(raw_cost(p.slots,p.width,p.geo)for p in candidate.pages);need=combined_cost(candidate,g.incidence,d.root)['combined'];new=g.issue(candidate,d,budget=cap);assert new.current()and g.combined_budget==cap and g.policy.layout_budget==layout
        except (ValueError,TypeError,OverflowError)as exc:
            assert g.pending is d and not g.issued.current()and g.combined_budget==cap and g.policy.layout_budget==layout
            r=dict(mode=mode,status='pending',reason=str(exc),raw=raw,combined_need=need,elapsed_ms=(perf_counter()-t)*1e3);result['attempts'].append(r);path.write_text(json.dumps(result,indent=2)+'\n');print(seed,r,flush=True);continue
        truth={k:factual(g.owner,_probe(k)).paired for k in keys if factual(g.owner,_probe(k)).paired.rows};p=q=0
        for i in range(0,len(keys),32):x,y=check(keys[i:i+32],new.read_batch(keys[i:i+32]),truth);p+=x;q+=y
        r=dict(mode=mode,status='admitted',raw=raw,combined_need=need,elapsed_ms=(perf_counter()-t)*1e3,pages=len(new.pages),positive=p,negative=q);result['attempts'].append(r);print(seed,r,flush=True);a.stopped=None
        for i,spec in enumerate(specs[terminal+1:],terminal+1):
            v=a.advance(spec);assert (v['epoch'],v['root'])==tuple(caps['roots'][i]);result['continued'].append(dict(index=i,label=spec.label,row=v))
            if a.stopped is not None:break
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');break
    return result
if __name__=='__main__':run(int(sys.argv[1]))
