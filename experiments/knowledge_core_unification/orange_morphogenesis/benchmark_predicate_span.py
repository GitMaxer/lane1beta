"""Held one-shot and multi-token participant intervals on native BPE views.

Source-disjoint grammar fit names vs 96 new four-name groups; predicate
surface affordances are independently declared observed source packets.
Oracle boundaries are independent evaluator receipts, never parser input.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json
from time import perf_counter
import numpy as np
from .benchmark_scope_operator import Native,NAMES,ASSETS
from .benchmark_scope_polarity import corpus,VERBS,gap,SEEDS
from .benchmark_predicate_grounding import packet
from .scope_operator import fit
from .predicate_grounding import Owner,fingerprint
from .predicate_span import SpanGrammar,SpanWitness,verify_intervals


def build(n,seed):
    pool=[x for x in dict.fromkeys(NAMES.split()) if len(n.ids(x))==1]
    pool=np.random.default_rng(seed+49133).permutation(pool)
    assert len(pool)>=336
    fresh=pool[144:336].reshape(24,4,2)
    assert not set(fresh.ravel())&set(pool[:144])
    rows=[]
    def add(text,ns,orient,kind):
        ids=n.ids(text);views=n.views(ids)
        found=[]
        for name in ns:
            part=n.ids(name)
            hits=[(i,i+len(part)) for i in range(len(ids)-len(part)+1)
                  if ids[i:i+len(part)]==part]
            assert len(hits)==1,(name,text,hits)
            found.append(hits[0])
        witnesses=[]
        for i,o in enumerate(orient):
            pair=tuple(found[i*2:i*2+2])
            if o%2:pair=pair[::-1]
            witnesses.append(tuple(SpanWitness(span,fingerprint(views[span[0]:span[1]])) for span in pair))
        rows.append((views,tuple(witnesses),orient,kind,sha256(text.encode()).hexdigest()))
    for i,ns0 in enumerate(fresh):
        root,past,part,root2,past2,part2=VERBS["test"][i%len(VERBS["test"])]
        for kind,ns in (("one_shot_single",tuple(x[0] for x in ns0)),
                        ("one_shot_multi",tuple(" ".join(x) for x in ns0))):
            a,b,c,d=ns
            for oa in range(4):
                for ob in range(4):
                    add(f"{a} {gap(oa,root,past,part)} {b}; {c} {gap(ob,root2,past2,part2)} {d}.",ns,(oa,ob),kind)
        ns=tuple(" ".join(x) for x in ns0);a,b,c,d=ns
        # These are independently witnessed scope boundaries, incl. filler.
        add(f"{a} {past} {b} beyond dusk; {c} {past2} {d}.",ns,(0,0),"trailing")
        add(f"Yesterday {a} {past} {b}; {c} {past2} {d}.",ns,(0,0),"prefix")
        add(f"{a} {past} {b} {past2}; {c} {past2} {d}.",ns,(0,0),"multi_predicate")
        add(f"{a} discovered {b}; {c} {past2} {d}.",ns,(0,0),"unknown_predicate")
        add(f"{a} equaled {b}; {c} {past2} {d}.",ns,(0,0),"unsupported_predicate")
        add(f"{a} was {part} not by {b} but by someone else; {c} {past2} {d}.",ns,(3,0),"contrastive_scope")
    assert len({r[-1] for r in rows})==len(rows)
    return rows,dict(held_names=96,held_name_token_overlap=0,
                     single_token_each=1,multi_token_each=2)


def assess(parser,owner,rows):
    groups={}
    start=perf_counter()
    for views,witnesses,orient,kind,sid in rows:
        result=groups.setdefault(kind,dict(n=0,candidate=0,exact=0,wrong_candidate=0,
                                           witness_mismatch=0,refused=0,flat_parity=0))
        result["n"]+=1
        a=parser.parse(owner,views);b=parser.parse(owner,views,flat=True)
        assert a==b,(a,b)
        result["flat_parity"]+=1
        if a.status!="candidate":
            result["refused"]+=1;continue
        result["candidate"]+=1
        correct=(tuple(x.orientation for x in a.clauses)==orient
                 and verify_intervals(a,views,witnesses))
        result["exact" if correct else "wrong_candidate"]+=1
        if not verify_intervals(a,views,witnesses):result["witness_mismatch"]+=1
    return dict(groups=groups,wall_seconds=perf_counter()-start)


def run(seed,width,assets):
    n=Native(assets,seed)
    data,_,_=corpus(n,seed);grammar=fit(data["fit"],data["cal"],mode="slots")
    parser=SpanGrammar.learn(grammar,data["fit"])
    rows,stats=build(n,seed)
    forms=sorted({x for row in VERBS["test"] for x in row});names=forms+["equaled"]
    ids={word:f"predicate-{i:03d}" for i,word in enumerate(names)}
    o=Owner(tuple(ids.values()),width=width,seed=seed)
    before=assess(parser,o,rows[:32])
    for word in names:
        cue=n.views(n.ids(word))
        for g in ("external-a","external-b"):
            o.write(packet(ids[word],g,word in forms),cue)
    result=assess(parser,o,rows)
    assert n.initial==n.pins()
    return dict(seed=seed,width=width,input=stats,before=before,after=result,
                grammar_signatures=len(grammar.signatures),terminals=len(parser.terminals),
                encoder_pins=n.pins())

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",default=SEEDS);a=cli.parse_args()
    output=dict(scope="actual_native_input_only_predicate_first_participant_span_candidates",
                assets=ASSETS,panels=[])
    for seed in a.seeds:
        for width in (256,512):
            d=run(seed,width,a.assets);output["panels"].append(d);print(seed,width,d["after"],flush=True)
    a.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
