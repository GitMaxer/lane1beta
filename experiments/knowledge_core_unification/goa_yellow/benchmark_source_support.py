"""Independent actual-HKB source-group support oracle and scaling controls."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

from .benchmark_proofs_hkb import load_core,OWNER,PIN,fixture
from .extraction import ExtractionBudget,GraphRequest,extract_view
from .proofs import Query
from .source_support import support_hkb

SCOPE='scope'
BASE=ExtractionBudget(max_roles=16,max_role_checks=4096,max_lookups=4096,
                      max_rows=4096,max_edges=4096,max_nodes=2048)
MODES={'scalar':(False,False),'bitset':(True,False),
       'complement_scalar':(False,True),'complement_bitset':(True,True)}


def expected(native):
    if native.status in ('inferred','dependent_match','supported'):
        labels={}
        for obj in native.values:
            statuses={t.status for t in native.traces if t.expected==obj}
            labels[obj]='supported' if 'supported' in statuses else 'dependent_match' if 'dependent_match' in statuses else 'inferred'
        return 'conditional_'+native.status,labels
    if native.status=='unknown':return 'unknown',{}
    if native.status=='deferred':return 'deferred',{}
    return 'refused',{}


def actual(result):return result.status,{x.object:x.status for x in result.values} if result.complete else {}


def check_witness(world,laws,value):
    w=value.witness
    if value.status!='supported':assert w is None;return
    assert w is not None and w.object==value.object
    law=next(l for l in laws if l.key==w.law)
    head=world.records[w.head.id]
    assert (head.scope,head.subject,head.role,head.obj,head.source)==(SCOPE,'a',law.head,value.object,w.head.source)
    body=[];subject='a'
    for hop,p in zip(w.path,law.path,strict=True):
        assert len(hop.receipts)==1
        f=world.records[hop.receipts[0].id]
        assert (f.scope,f.subject,f.role,f.obj,f.source)==(SCOPE,subject,p,hop.object,hop.receipts[0].source)
        body.append(f.source);subject=f.obj
    assert subject==value.object
    if law.guard:
        assert w.guard is not None and len(w.guard.receipts)==1
        f=world.records[w.guard.receipts[0].id]
        assert (f.scope,f.subject,f.role,f.obj)==(SCOPE,'a',*law.guard)
        body.append(f.source)
    else:assert w.guard is None
    assert not set(body)&set(law.sources)
    assert head.source not in set(body)|set(law.sources)


def view_for(world,laws):
    roles=tuple(sorted({'h',*(p for l in laws for p in l.path),*(l.guard[0] for l in laws if l.guard)}))
    depth=max(len(l.path) for l in laws)
    v=extract_view(world,GraphRequest(OWNER,world.version,SCOPE,roles,depth=depth,subjects=('a',)),BASE,owner=OWNER)
    assert v.complete
    return v


def trial(world,laws,v,mode,budget=100000):
    b,c=MODES[mode]
    r=support_hkb(world,v,Query('a','h'),laws,owner=OWNER,
                  verification_budget=BASE,extension_budget=BASE,budget=budget,
                  bitset=b,complement=c)
    assert r.work<=budget and not r.execution_permitted
    if r.complete:
        for value in r.values:check_witness(world,laws,value)
    return r


def named(core):
    s=SCOPE;row=lambda a,p,b,g:(s,a,p,b,g)
    base=[row('a','p','b','body1'),row('b','q','c','body2')]
    h=lambda obj,g:row('a','h',obj,g)
    def make(name,rows,func=('p','q','h','g'),sources=(),guard=None,laws=None):
        return name,fixture(core,rows,functional=func),laws or (core.Law('law',('p','q'),'h',guard=guard,sources=sources),)
    return [
        make('inferred',base),
        make('supported',base+[h('c','external')]),
        make('dependent_head',base+[h('c','body1')]),
        make('dependent_training',base+[h('c','external')],sources=('body1',)),
        make('alternate_independent',base+[row('a','p','b','alternative'),h('c','external')],sources=('body1',)),
        make('head_training',base+[h('c','external')],sources=('external',)),
        make('guard_overlap',base+[row('a','g','yes','g'),h('c','g')],guard=('g','yes')),
        make('guard_alternative',base+[row('a','g','yes','g'),row('a','g','yes','g2'),h('c','g')],guard=('g','yes')),
        make('multi_inferred',base+[row('a','p','d','s'),row('d','q','e','s2'),h('c','external')],func=('q','g')),
        make('multi_dependent',base+[row('a','p','d','s'),row('d','q','e','s2'),h('c','external'),h('e','s')],func=('q','g')),
        make('mismatch',base+[h('d','external')]),
        make('conflict',base+[row('a','p','d','s')]),
        make('missing',base[:1]),
        make('stale',base,laws=(core.Law('law',('p','q'),'h',fit_versions=((s,'stale'),)),)),
        make('competing_support',base+[row('a','u','c','other'),h('c','external')],laws=(core.Law('law',('p','q'),'h',sources=('body1',)),core.Law('alt',('u',),'h'))),
    ]


def random_world(core,seed):
    rng=random.Random(seed);names=('a','b','c','d','e','f','yes','no')
    functional=tuple(p for p in ('p','q','h','u') if rng.random()<.35)+('g',)
    rows=[];groups=tuple(f's{i}' for i in range(rng.randint(2,8)))
    for a,p,b in product(names[:6],('p','q','h','u'),names[:6]):
        if rng.random()<.09:
            for k in range(1+int(rng.random()<.25)):
                rows.append((SCOPE,a,p,b,rng.choice(groups)))
    for b in ('yes','no'):
        if rng.random()<.45:rows.append((SCOPE,'a','g',b,rng.choice(groups)))
    if not rows:rows.append((SCOPE,'f','u','f',groups[0]))
    world=fixture(core,rows,functional=functional)
    train=tuple(rng.sample(groups,rng.randrange(len(groups)+1)))
    guard=('g','yes') if rng.random()<.4 else None
    laws=(core.Law('law',('p','q'),'h',guard=guard,sources=train),)
    if rng.random()<.45:laws+=(core.Law('alt',('u',),'h',sources=tuple(rng.sample(groups,rng.randrange(len(groups)+1)))),)
    return world,laws


def scale_world(core,family,n):
    names={'a':'A','b':'B','c':'C','d':'D'}
    roles=(core.Role('p','A','B',False),core.Role('q','B','C',True),core.Role('u','C','D',True),core.Role('h','A','D',family!='many_outputs'))
    triples=[]
    def add(a,p,b,s):triples.append((a,p,b,s))
    if family in ('many_head_easy','training_blocked'):
        add('a','p','b','s0');add('b','q','c','common');add('c','u','d','common')
        for i in range(n):add('a','h','d',f's{i:04d}')
        training=('common',) if family=='training_blocked' else ()
    else:
        # Many outputs with head source equal to primary final premise.
        # Only every fifth has an alternate final observation source.
        names.pop('b');names.pop('c');names.pop('d')
        for i in range(n):
            b=f'b{i:04d}';c=f'c{i:04d}';d=f'd{i:04d}';s=f's{i:04d}'
            names.update({b:'B',c:'C',d:'D'})
            add('a','p',b,'common');add(b,'q',c,'common');add(c,'u',d,s)
            if i%5==0:add(c,'u',d,'alternate')
            add('a','h',d,s)
        training=()
    facts=tuple(core.Fact(f'r{i:05d}',SCOPE,a,p,b,s) for i,(a,p,b,s) in enumerate(triples))
    return core.Map(names,roles,facts),(core.Law('law',('p','q','u'),'h',sources=training),)


def run(core):
    cases=named(core)+[(f'random-{i}',*random_world(core,99100+i)) for i in range(240)]
    counts=Counter();mismatch=[];conservative=[];deferred=[];witnesses=0
    for name,w,laws in cases:
        native=core.read(w,laws,SCOPE,'a',budget=20000);expect=expected(native)
        if expect[0]=='deferred':deferred.append(name);continue
        v=view_for(w,laws)
        outcomes={}
        for mode in MODES:
            r=trial(w,laws,v,mode);got=actual(r);outcomes[mode]=got
            witnesses+=sum(x.witness is not None for x in r.values)
            if got!=expect:
                if native.status=='unknown' and got==('refused',{}) and r.base.reason and r.base.reason.final.reason=='conflicting_conclusion':
                    conservative.append((name,mode))
                else:mismatch.append((name,mode,expect,got))
            counts[(native.status,r.status)]+=1
        assert len({str(x) for x in outcomes.values()})==1
    scaling={}
    for family,n in product(('many_head_easy','training_blocked','many_outputs'),(4,16,64,128)):
        w,laws=scale_world(core,family,n);native=core.read(w,laws,SCOPE,'a',budget=20000);expect=expected(native);v=view_for(w,laws)
        full={mode:trial(w,laws,v,mode,budget=500000) for mode in MODES}
        assert all(actual(r)==expect for r in full.values())
        # Equal prospective cap set from strong complement scalar baseline,
        # not from a candidate's later output. No incomplete support claim.
        cap=full['complement_scalar'].work-1
        tight={mode:trial(w,laws,v,mode,budget=cap) for mode in MODES}
        for mode,r in tight.items():
            if r.complete:assert actual(r)==expect
        scaling[f'{family}-{n}']={'hkb_status':native.status,'values':len(native.values),
                                 'common_cap':cap,'full_work':{m:r.work for m,r in full.items()},
                                 'support_only_work':{m:r.support_work for m,r in full.items()},
                                 'tight_complete':{m:r.complete for m,r in tight.items()},
                                 'tight_status':{m:r.status for m,r in tight.items()}}
    return {'hkb_blob_git_sha1':PIN,'oracle_worlds':len(cases),'oracle_modes':len(MODES),
            'oracle_qualified_comparisons':(len(cases)-len(deferred))*len(MODES),
            'deferred_hkb_retained':deferred,'conservative_unknown_refusals':len(conservative),
            'other_mismatches':mismatch,'status_pairs':{f'{a}->{b}':n for (a,b),n in sorted(counts.items())},
            'independent_receipt_witnesses_checked':witnesses,'scaling':scaling,
            'scope':'actual pinned HKB with synthetic facts; declared source-group witness diagnostics only, no verified-law promotion or native execution'}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hkb-core',required=True);ap.add_argument('--output');args=ap.parse_args()
    r=run(load_core(args.hkb_core));content=json.dumps(r,indent=2,sort_keys=True)+'\n'
    if args.output:Path(args.output).write_text(content)
    print(content,end='')
    if r['other_mismatches']:raise SystemExit(1)

if __name__=='__main__':main()
