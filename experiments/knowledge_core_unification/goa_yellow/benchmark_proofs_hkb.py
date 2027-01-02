"""Compare GOA proof reachability with the actual HKB Ultimate core API.

Usage: python -m ...goa_yellow.benchmark_proofs_hkb --hkb-core /authorized/core.py
No HKB source code or fact store is imported into the GOA branch. Source blob
is pinned to avoid replacing the independent oracle with a local imitation.
This panel is synthetic facts on the actual HKB implementation, not native
spikes, HKB learning, or an equivalence theorem about all possible laws.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha1
import importlib.util
import json
from pathlib import Path
import random
import sys

from .extraction import (ExtractionBudget, GraphRequest, extract_view,
                         verify_current_view)
from .proofs import Query, Rule, reason

PIN = "c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31"
OWNER = "proof-panel-owner"


def load_core(path):
    p = Path(path)
    data = p.read_bytes()
    if sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest() != PIN:
        raise ValueError("unexpected HKB core Git blob")
    spec = importlib.util.spec_from_file_location("goa_independent_hkb_core", p)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    return core


def fixture(core, rows, *, functional=('h',), fit_versions=False):
    names = {x:'T' for x in ('a','b','c','d','e','f','yes','no')}
    roles = tuple(core.Role(p,'T','T',p in functional) for p in ('p','q','h','g','u'))
    facts = tuple(core.Fact(f'row{i}',scope,a,p,b,s) for i,(scope,a,p,b,s) in enumerate(rows))
    world = core.Map(names,roles,facts)
    return world


def run(core):
    s = 'scope'
    row = lambda a,p,b,src: (s,a,p,b,src)
    base = [row('a','p','b','body1'),row('b','q','c','body2')]
    h = lambda obj,src: row('a','h',obj,src)
    guard = lambda obj,src: row('a','g',obj,src)
    simple = lambda core: (core.Law('law',('p','q'),'h'),)
    guarded = lambda core: (core.Law('law',('p','q'),'h',guard=('g','yes')),)
    world_cases = [
        ('inferred',base,('p','q','h'),simple),
        ('supported',base+[h('c','independent')],('p','q','h'),simple),
        ('dependent_match',base+[h('c','body1')],('p','q','h'),simple),
        ('collision',base+[h('d','independent')],('p','q','h'),simple),
        ('dependent_mismatch',base+[h('d','body1')],('p','q','h'),simple),
        ('premise_conflict',base+[row('a','p','d','other')],('p','q','h'),simple),
        ('head_conflict',base+[h('c','x'),h('d','y')],('p','q','h'),simple),
        ('path_conflict',base+[row('a','p','d','other'),row('d','q','e','other2')],('h','q'),simple),
        ('nonfunctional_multi',base+[row('a','p','d','other'),row('d','q','e','other2'),h('d','external')],('q',),simple),
        ('missing_path',base[:1],('p','q','h'),simple),
        ('unknown_guard',base,('p','q','h','g'),guarded),
        ('inactive_guard',base+[guard('no','gs')],('p','q','h','g'),guarded),
        ('active_guard',base+[guard('yes','gs')],('p','q','h','g'),guarded),
        ('conflicting_guard',base+[guard('yes','gs'),guard('no','gs2')],('p','q','h','g'),guarded),
        ('stale_law',base,('p','q','h'),lambda c:(c.Law('law',('p','q'),'h',fit_versions=((s,'stale'),)),)),
        ('competing_laws',base+[row('a','u','d','us')],('p','q','h','u'),lambda c:(*simple(c),c.Law('alt',('u',),'h'))),
        # HKB checks body before head. GOA deliberately refuses a *visible* head
        # conflict even if all declared chains are missing or inactive.
        ('head_conflict_missing_path',base[:1]+[h('c','x'),h('d','y')],('p','q','h'),simple),
        ('head_conflict_unknown_guard',base+[h('c','x'),h('d','y')],('p','q','h','g'),guarded),
    ]
    rng=random.Random(9205)
    for i in range(256):
        functional=tuple(p for p in ('p','q','h','u','g') if rng.random()<.58)
        rows=[]
        for a in ('a','b','c','d'):
            for p in ('p','q','h','u'):
                for b in ('a','b','c','d'):
                    if rng.random()<.10:
                        rows.append(row(a,p,b,rng.choice(('s1','s2','s3'))))
        # Keep scope present even in the improbable zero-row world.
        if not rows:
            rows.append(row('f','u','f','unrelated'))
        world_cases.append((f'random-{i}',rows,functional,
                            lambda c:(*simple(c),c.Law('alt',('u',),'h'))))
    counts=Counter()
    mismatches=[]
    conservative=[]
    outcomes={}
    total_work=0
    for case,rows,functional,law_factory in world_cases:
        world=fixture(core,rows,functional=functional)
        laws=law_factory(core)
        before=world.version
        native=core.read(world,laws,s,'a',budget=4096)
        rules=tuple(Rule.from_hkb(world,l,'a') for l in laws)
        request=GraphRequest(OWNER,before,s,('h','p','q','g','u'),depth=3,subjects=('a',))
        eb=ExtractionBudget(max_lookups=128,max_edges=512,max_rows=512)
        view=extract_view(world,request,eb,owner=OWNER)
        assert verify_current_view(world,view,eb,owner=OWNER).ok
        assert view.complete
        goa=reason(view,Query('a','h'),rules,current_owner=OWNER,
                   current_generation=before,current_scope_version=world.scope_versions[s],
                   current_law_versions=world.scope_versions,force_rules=True,budget=20000)
        total_work+=goa.work
        assert world.version==before  # no inference writes to the HKB Map
        assert not goa.execution_permitted
        counts[(native.status,goa.status)] += 1
        expect = ('derived' if native.status in ('inferred','supported','dependent_match') else
                  'unknown' if native.status=='unknown' else 'refused')
        values=tuple(w.object for w in goa.witnesses) if goa.status=='derived' else ()
        if goa.status!=expect or (goa.status=='derived' and values!=native.values):
            if native.status=='unknown' and goa.status=='refused' and goa.reason=='conflicting_conclusion':
                conservative.append(case)
            else:
                mismatches.append((case,native.status,native.values,goa.status,goa.reason,values))
        if not case.startswith('random-'):
            outcomes[case]={'hkb':native.status,'goa':goa.status,'goa_reason':goa.reason,
                            'hkb_values':len(native.values),'goa_values':len(values)}

    # Incomplete observed geometry must not hide a contradictory slot.
    conflict=fixture(core,base+[row('a','p','d','other')],functional=('p','q','h'))
    req=GraphRequest(OWNER,conflict.version,s,('h','p','q'),depth=2,subjects=('a',))
    view=extract_view(conflict,req,ExtractionBudget(max_rows=1),owner=OWNER)
    result=reason(view,Query('a','h'),(Rule.from_hkb(conflict,simple(core)[0],'a'),),
                  current_owner=OWNER,current_generation=conflict.version,
                  current_scope_version=conflict.scope_versions[s],force_rules=True)
    assert result.status=='hypothesis' and not result.execution_permitted
    assert core.read(conflict,simple(core),s,'a').status=='map_conflict'

    # Typed Law adapter delegates domain/target validation to HKB itself.
    typed=core.Map({'a':'A','b':'B','c':'C'},
                   (core.Role('p','A','B'),core.Role('q','C','B'),core.Role('h','A','B')),
                   (core.Fact('r',s,'a','p','b','source'),))
    rejected=0
    for bad in (core.Law('bad',('q',),'h'),core.Law('bad2',('p','q'),'h')):
        try: Rule.from_hkb(typed,bad,'a')
        except ValueError: rejected+=1
    assert rejected==2
    return {'hkb_blob_git_sha1':PIN,'complete_world_cases':len(world_cases),
            'exact_semantic_status_and_value_agreement':len(world_cases)-len(conservative)-len(mismatches),
            'conservative_refusals_against_hkb_unknown':len(conservative),
            'other_mismatches':mismatches,'complete_case_pairs':{
                f'{a}->{b}':n for (a,b),n in sorted(counts.items())},
            'named_cases':outcomes,'logical_reasoner_work':total_work,
            'truncated_conflict_hypothesis_refusal':True,'hkb_type_checks_refused':rejected,
            'scope':'synthetic facts on exact pinned external HKB core, no native or learned-law efficacy'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--hkb-core',required=True)
    ap.add_argument('--output')
    args=ap.parse_args()
    results=run(load_core(args.hkb_core))
    content=json.dumps(results,indent=2,sort_keys=True)+'\n'
    if args.output: Path(args.output).write_text(content)
    print(content,end='')
    if results['other_mismatches']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
