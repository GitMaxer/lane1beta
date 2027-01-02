"""Bounded recurrent targeted reasoning vs static full and minimal role extraction.

Uses the exact pinned HKB Ultimate core loaded by benchmark_proofs_hkb. All
arms share one immutable Map, query, declared Law, owner/version, one ceiling,
and exact supporting rows. This is detached epistemic search, not native.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark_proofs_hkb import load_core, OWNER, PIN
from .extraction import (ExtractionBudget, GraphRequest, extract_view,
                         verify_current_view)
from .proofs import Query, reason_recurrently_hkb

SCOPE='scope'
CEILING=100_000


def world_of(core,width):
    entities={x:'T' for x in ('a','b','c','d',*(f'n{i}' for i in range(width)))}
    roles=tuple(core.Role(name,'T','T',name!='noise') for name in ('h','p','q','u','noise'))
    triples=[('a','p','b'),('b','q','c'),('c','u','d')]
    for i in range(width):
        triples.append(('a','noise',f'n{i}'))
        for j in range(min(8,width)):
            triples.append((f'n{i}','noise',f'n{(i+j+1)%width}'))
    facts=tuple(core.Fact(f'row{i}',SCOPE,a,p,b,f's{i%7}') for i,(a,p,b) in enumerate(triples))
    return core.Map(entities,roles,facts)


def extraction_work(c):
    return c.candidate_reads+c.role_checks+c.schema_reads+c.lookups+c.rows_inspected


def run(core):
    cases=[]
    eb=ExtractionBudget(max_roles=8,max_role_checks=4096,max_lookups=4096,
                        max_rows=4096,max_edges=4096,max_nodes=1024)
    inc=ExtractionBudget(max_roles=8,max_role_checks=16,max_lookups=16,
                         max_rows=64,max_edges=64,max_nodes=64)
    for width in (0,4,16,64,256):
        world=world_of(core,width)
        laws=(core.Law('law',('p','q','u'),'h'),)
        before=world.version
        native=core.read(world,laws,SCOPE,'a')
        assert native.status=='inferred' and native.values==('d',)
        arms={}
        witnesses=[]
        for name,depth,roles,rounds in (
                ('static_full_roles',3,('h','p','q','u','noise'),1),
                ('static_minimal_roles',3,('h','p','q','u'),1),
                ('targeted_recurrent',1,('h','p','q','u','noise'),4),
                ('targeted_minimal_recurrent',1,('h','p','q','u'),4)):
            req=GraphRequest(OWNER,before,SCOPE,roles,depth=depth,subjects=('a',))
            v=extract_view(world,req,eb,owner=OWNER)
            cost=extraction_work(v.cost)
            result=reason_recurrently_hkb(world,v,Query('a','h'),laws,owner=OWNER,
                                          verification_budget=eb,extension_budget=inc,
                                          budget=CEILING-cost,max_rounds=rounds)
            assert result.reason is not None
            assert result.reason.final.status=='derived'
            assert result.work+cost<=CEILING
            assert not result.execution_permitted and world.version==before
            assert verify_current_view(world,result.view,eb,owner=OWNER).ok
            witnesses.append(result.reason.final.witnesses)
            arms[name]={'total_work':result.work+cost,'initial_extraction_work':cost,
                       'wrapper_work':result.work,'initial_verification_work':result.initial_verification_work,
                       'final_edges':len(result.view.edges),'final_slots':len(result.view.slots),
                       'round_statuses':[r.status for r in result.reason.rounds],
                       'extension_extraction_work':sum(r.extraction_work for r in result.extensions),
                       'extension_verification_work':sum(r.verification_work for r in result.extensions),
                       'unresolved_target_counts':[len(r.targets) for r in result.extensions]}
        assert all(w==witnesses[0] for w in witnesses)
        cases.append({'noise_width':width,'arms':arms})

    # Version revision, malformed provenance, wrong query type, and tiny budget
    # cannot authorize a result even when a prior view had a real witness.
    world=world_of(core,4)
    laws=(core.Law('law',('p','q','u'),'h'),)
    view=extract_view(world,GraphRequest(OWNER,world.version,SCOPE,('h','p','q','u'),depth=1,subjects=('a',)),eb,owner=OWNER)
    revised=world.revise(retract=('row0',))
    stale=reason_recurrently_hkb(revised,view,Query('a','h'),laws,owner=OWNER,
                                  verification_budget=eb,extension_budget=inc,budget=CEILING)
    wrong=reason_recurrently_hkb(world,view,Query('absent','h'),laws,owner=OWNER,
                                  verification_budget=eb,extension_budget=inc,budget=CEILING)
    tiny=reason_recurrently_hkb(world,view,Query('a','h'),laws,owner=OWNER,
                                 verification_budget=eb,extension_budget=inc,budget=1)
    assert stale.reason is wrong.reason is tiny.reason is None
    assert stale.stop=='initial_view_stale_view' and wrong.stop=='ill_typed_request' and tiny.stop=='type_check_budget'
    # Directly hide a later-slot functional contradiction until recurrent fetch;
    # expansion must revise the hypothesis to refusal, not keep a cached proof.
    changed=world.revise(add=(core.Fact('conflicting',SCOPE,'b','q','d','conflict'),))
    view=extract_view(changed,GraphRequest(OWNER,changed.version,SCOPE,('h','p','q','u'),depth=1,subjects=('a',)),eb,owner=OWNER)
    conflict=reason_recurrently_hkb(changed,view,Query('a','h'),laws,owner=OWNER,
                                    verification_budget=eb,extension_budget=inc,budget=CEILING)
    assert conflict.reason.final.status=='refused'
    assert [r.status for r in conflict.reason.rounds]==['hypothesis','refused']
    assert core.read(changed,laws,SCOPE,'a').status=='map_conflict'
    return {'hkb_blob_git_sha1':PIN,'same_ceiling_logical_work':CEILING,
            'equal_ordered_witness_cases':len(cases)*4,'cases':cases,
            'adversarial':{'stale_rejected':stale.stop,'wrong_type_rejected':wrong.stop,
                           'tiny_budget_rejected':tiny.stop,'revealed_conflict':[r.status for r in conflict.reason.rounds]},
            'scope':'synthetic facts on exact external HKB Map; no native, geometry, autonomous law acquisition, or speech claim'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    result=run(load_core(args.hkb_core));content=json.dumps(result,indent=2,sort_keys=True)+'\n'
    if args.output: Path(args.output).write_text(content)
    print(content,end='')

if __name__=='__main__': main()
