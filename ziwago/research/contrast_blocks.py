"""Input-only complete contrast-block acquisition under a fixed case budget.

Given externally supplied stimulus blocks, infer their common atom set
from input tokens, not labels. Select complete 8-case families and
complementary 4-case partials by exact bounded graph coverage search.
This is acquisition design, never a native inference router.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import random
import time

from ziwago.organism.trainer_handoff import data_sha256
from .active_coverage import InputOption,_blocks

BLOCK_ARMS=('complete_random','complete_graph','hybrid_graph','full')


def _edges(nodes):
    return set(combinations(sorted(nodes),2))


def block_atoms(core,options):
    """Intersection within a family minus input-global constant tokens."""
    options=tuple(options);groups=_blocks(options)
    by=defaultdict(list)
    for (family,_mode),g in groups.items():by[family].extend(g.values())
    if not by or any(len(v)!=8 for v in by.values()):raise ValueError('complete eight-case blocks required')
    all_ids=[];family_ids={}
    for family,rows in by.items():
        tokens=[set(core.encode_text(o.prompt)) for o in rows]
        if any(not t or any(type(i) is not int or i<0 for i in t) for t in tokens):
            raise ValueError('invalid block token inventory')
        family_ids[family]=set.intersection(*tokens);all_ids.extend(tokens)
    common=set.intersection(*all_ids)
    atoms={f:tuple(sorted(t-common)) for f,t in family_ids.items()}
    if any(len(x)!=3 for x in atoms.values()) or len(set.union(*(set(v) for v in atoms.values())))!=11:
        raise ValueError('not the predeclared common-atom contrast fixture')
    return atoms


def _validate_graph(prior,nodes):
    if prior is None:return {n:0 for n in nodes},set()
    if not isinstance(prior,dict) or set(prior)!={'nodes','weighted_degree','edges'} or prior['nodes']!=tuple(sorted(nodes)):
        raise ValueError('unbound graph history')
    degrees=prior['weighted_degree'];edges=prior['edges']
    if (not isinstance(degrees,tuple) or any(not isinstance(x,tuple) or len(x)!=2 or type(x[1]) is not int or x[1]<0 for x in degrees)
            or tuple(x[0] for x in degrees)!=tuple(sorted(nodes)) or not isinstance(edges,tuple)):
        raise ValueError('invalid graph degree history')
    if any(not isinstance(e,tuple) or len(e)!=2 or not e[0]<e[1] or not set(e)<=nodes for e in edges) or tuple(sorted(set(edges)))!=edges:
        raise ValueError('invalid graph edge history')
    return dict(degrees),set(edges)


def _largest_component(nodes,edges):
    unseen=set(nodes);largest=0
    while unseen:
        cluster={unseen.pop()};frontier=set(cluster)
        while frontier:
            adjacent={b for a,b in edges if a in frontier}|{a for a,b in edges if b in frontier}
            frontier=adjacent&unseen;cluster|=frontier;unseen-=frontier
        largest=max(largest,len(cluster))
    return largest


def objective(atoms,full,partial,prior_degrees,prior_edges):
    """Lexicographic coverage, connection, anchors, cumulative balance.

    Co-occurrence graph on input atoms only; it is not the graph of
    effective gold operands. Full contributes twice partial exposure.
    """
    chosen=tuple(full)+tuple(partial);covered=set().union(*(set(atoms[f]) for f in chosen))
    anchors=set().union(*(set(atoms[f]) for f in full)) if full else set()
    edges=set().union(*(_edges(atoms[f]) for f in chosen))
    degrees=dict(prior_degrees)
    for f in chosen:
        for i in atoms[f]:degrees[i]+=2 if f in full else 1
    score=(len(covered),_largest_component(covered,edges),len(anchors),min(degrees.values()),
           len(edges-prior_edges),-sum(i*i for i in degrees.values()))
    return score,degrees,edges


def exact_block_choice(atoms,*,full_count,partial_count,prior=None):
    if (not isinstance(atoms,dict) or not atoms or any(type(f) is not int or f<0 or not isinstance(v,tuple)
            or len(v)!=3 or any(type(i) is not int or i<0 for i in v) or tuple(sorted(set(v)))!=v for f,v in atoms.items())):
        raise ValueError('invalid atom graph')
    nodes=set().union(*(set(v) for v in atoms.values()))
    if (type(full_count) is not int or type(partial_count) is not int or full_count<0 or partial_count<0
            or not 1<=full_count+partial_count<=len(atoms)<=11):
        raise ValueError('invalid bounded block budget')
    d,e=_validate_graph(prior,nodes);best=None;choices=0
    families=tuple(sorted(atoms))
    for full in combinations(families,full_count):
        remaining=tuple(f for f in families if f not in full)
        for partial in combinations(remaining,partial_count):
            score,_,_=objective(atoms,full,partial,d,e);choices+=1
            if best is None or score>best[0]:best=(score,full,partial)
    if best is None:raise RuntimeError('no feasible block selection')
    return best[1],best[2],choices


def _graph_receipt(atoms,full,partial,prior):
    nodes=set().union(*(set(v) for v in atoms.values()));d,e=_validate_graph(prior,nodes)
    score,degree,edges=objective(atoms,full,partial,d,e)
    state=dict(nodes=tuple(sorted(nodes)),weighted_degree=tuple(sorted(degree.items())),edges=tuple(sorted(e|edges)))
    return state,dict(objective=score,current_atom_coverage=score[0],largest_component=score[1],full_anchor_atoms=score[2],
                      cumulative_min_weighted_degree=score[3],new_cooccurrence_edges=score[4],
                      cumulative_degree_square_sum=-score[5],graph_sha256=data_sha256(state))


def select_blocks(core,options,*,arm,seed,stage,prior=None):
    if arm not in BLOCK_ARMS or type(seed) is not int or type(stage) is not int or stage<1:
        raise ValueError('invalid contrast block selection')
    options=tuple(options);groups=_blocks(options)
    before=data_sha256(core.export_runtime_state());tick=core.chemistry.tick;start=time.monotonic()
    with core.evaluation_context():
        atoms=block_atoms(core,options)
        families=tuple(sorted(atoms));nodes=set().union(*(set(v) for v in atoms.values()))
        _validate_graph(prior,nodes)
        if arm=='full':full,partial,choices=families,(),1
        elif arm=='complete_random':
            chosen=random.Random(seed*1009+stage).sample(families,6)
            full,partial,choices=tuple(sorted(chosen[:5])),(chosen[5],),1
        else:
            counts=(5,1) if arm=='complete_graph' else (2,7)
            full,partial,choices=exact_block_choice(atoms,full_count=counts[0],partial_count=counts[1],prior=prior)
        selected=[];mode_order=sorted({key[1] for key in groups})
        for key,g in sorted(groups.items()):
            family,mode=key;ops=sorted({x[0] for x in g})
            if family in full:chosen=[g[op,ori] for op in ops for ori in (0,1)]
            elif family in partial:
                first=(family+mode_order.index(mode)+stage)%2
                chosen=[g[ops[0],first],g[ops[1],1-first]]
            else:chosen=[]
            selected.extend(chosen)
        if core.chemistry.tick!=tick:raise RuntimeError('input block selector advanced native physical clock')
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('block selector mutated native owner')
    selected_ids={o.case_id for o in selected}
    if len(selected_ids)!=len(selected) or len(selected)!=(88 if arm=='full' else 44):
        raise RuntimeError('contrast block budget violated')
    ordered=tuple(o.case_id for o in options if o.case_id in selected_ids)
    state,graph=_graph_receipt(atoms,full,partial,prior)
    return dict(selected_ids=ordered,state=state,report=dict(
        arm=arm,candidate_count=len(options),selected_count=len(selected),complete_blocks=len(full),
        partial_blocks=len(partial),covered_blocks=len(full)+len(partial),complete_block_ids=full,partial_block_ids=partial,
        graph=graph,enumerated_choices=choices,selector_physical_ticks=0,selected_sha256=data_sha256(ordered),
        elapsed_seconds=time.monotonic()-start,release_permitted=False))


def audit_distributed(core,options,selected_ids,prior=None):
    """Apply the same graph audit to a dispersed reference, without changing its selection."""
    options=tuple(options);selected_ids=tuple(selected_ids);ids=set(selected_ids)
    if len(ids)!=len(selected_ids) or not ids<={o.case_id for o in options}:raise ValueError('unbound distributed acquisition')
    before=data_sha256(core.export_runtime_state());tick=core.chemistry.tick
    with core.evaluation_context():
        atoms=block_atoms(core,options)
        by={f:sum(o.block==f and o.case_id in ids for o in options) for f in atoms}
        if any(v not in (0,4,8) for v in by.values()):raise ValueError('unaligned distributed audit')
        full=tuple(sorted(f for f,n in by.items() if n==8));partial=tuple(sorted(f for f,n in by.items() if n==4))
        state,graph=_graph_receipt(atoms,full,partial,prior)
        if core.chemistry.tick!=tick:raise RuntimeError('graph audit advanced clock')
    if data_sha256(core.export_runtime_state())!=before:raise RuntimeError('graph audit mutated owner')
    return state,dict(complete_blocks=len(full),partial_blocks=len(partial),covered_blocks=len(full)+len(partial),
                      complete_block_ids=full,partial_block_ids=partial,graph=graph)


def closure_metrics(cases,report):
    """All eight cases in a true contrast block, plus matched orientation exactness."""
    rows={r['case_id']:r for r in report['rows']}
    if len(rows)!=len(report['rows']) or set(rows)!={c.sequence.case_id for c in cases}:
        raise ValueError('unmatched contrast closure inventory')
    by=defaultdict(dict)
    for c in cases:
        r=rows[c.sequence.case_id]
        if tuple(r['expected_ids'])!=c.sequence.target_ids:raise ValueError('closure target mismatch')
        k=(c.mode,c.operation,c.family%2)
        if k in by[c.family//2]:raise ValueError('duplicate direction contrast')
        by[c.family//2][k]=r
    complete=orientation_exact=0
    for block in by.values():
        if len(block)!=8 or set(block)!={(m,o,i) for m in ('note','scope') for o in ('copy','swap') for i in (0,1)}:
            raise ValueError('incomplete evaluation contrast block')
        complete+=int(all(r['completed_exact'] for r in block.values()))
        orientation_exact+=sum(block[m,o,0]['completed_exact'] and block[m,o,1]['completed_exact']
                               for m in ('note','scope') for o in ('copy','swap'))
    return dict(complete_blocks=len(by),complete_blocks_exact=complete,orientation_pairs=4*len(by),
                orientation_pair_exact=orientation_exact,release_permitted=False)
