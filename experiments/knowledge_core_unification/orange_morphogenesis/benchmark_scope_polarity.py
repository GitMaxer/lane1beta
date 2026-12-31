"""Learned wildcard binding for negation placement and grammatical orientation.

Same actual native tokenizer/encoder, source-disjoint lexical entities and
predicates. Contrastive-agent negation ('was greeted not by B but ...') is
not the same scope as event negation ('was not greeted by B'). The learner
receives four role/polarity types only; anonymous content slots are learned
from recurrent-view contrast, no lexical token IDs or labels at inference.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json
from time import perf_counter
import numpy as np
from .benchmark_scope_operator import Native,NAMES,ASSETS
from .scope_operator import Example,fit,assess

SEEDS=(17759,17761,17773)
VERBS={
"fit":(("greet","greeted","greeted","call","called","called"),
       ("notice","noticed","noticed","welcome","welcomed","welcomed"),
       ("help","helped","helped","follow","followed","followed"),
       ("see","saw","seen","invite","invited","invited")),
"cal":(("contact","contacted","contacted","assist","assisted","assisted"),
       ("encourage","encouraged","encouraged","observe","observed","observed")),
"test":(("approach","approached","approached","telephone","telephoned","telephoned"),
        ("encounter","encountered","encountered","congratulate","congratulated","congratulated"),
        ("meet","met","met","visit","visited","visited"))}
HARD={"cal":("resembled","was standing by","did not resemble","was not standing by"),
      "test":("equaled","was sitting by","did not equal","was not sitting by")}
MODES=("slots","ordered","bag","length","full")


def gap(o,root,past,part):
    return (past,f"was {part} by",f"did not {root}",f"was not {part} by")[o]


def corpus(c,seed):
    pool=[n for n in dict.fromkeys(NAMES.split()) if len(c.ids(n))==1]
    names=np.random.default_rng(seed+49133).permutation(pool)[:144].reshape(72,2)
    assert len({c.ids(n)[0] for n in names.ravel()})==144
    rows={s:[] for s in ("fit","cal","test","hard_cal","hard_test")}
    truth={};input_hash=sha256()
    def add(part,group,text,o,ns):
        sid=sha256(text.encode()).hexdigest()
        assert sid not in truth
        ids=c.ids(text);expected={c.ids(n)[0] for n in ns}
        ix=tuple(i for i,t in enumerate(ids) if t in expected)
        assert len(ix)==4,(text,ix)
        v=c.views(ids);r=Example(f"{seed}:{group}",sid,v,o)
        rows[part].append(r);truth[sid]=ix
        input_hash.update(bytes.fromhex(sid));input_hash.update(np.asarray(ids,dtype="<u4").tobytes());input_hash.update(np.asarray(v,dtype="<f4").tobytes())
    for i,ns in enumerate(names):
        a,b=ns;split="fit" if i<24 else "cal" if i<48 else "test"
        root,past,part,root2,past2,part2=VERBS[split][i%len(VERBS[split])]
        x,y=(a,b) if i%2 else (b,a)
        # 16 complete combinations with independent orientation and polarity.
        for oa in range(4):
            for ob in range(4):
                add(split,i,f"{a} {gap(oa,root,past,part)} {b}; {x} {gap(ob,root2,past2,part2)} {y}.",(oa,ob),ns)
        # Same recurring marker bag as event-negation, but NOT modifies the
        # agent constituent, not the event. Also contrastive active variants.
        add(split,i,f"{a} was {part} not by {b} but by someone else; {x} {past2} {y}.",(-1,0),ns)
        add(split,i,f"{a} {past} not {b} but someone else; {x} {past2} {y}.",(-1,0),ns)
        add(split,i,f"{a} was near {b}; {x} {past2} {y}.",(-1,0),ns)
        if split!="fit":
            for g in HARD[split]:
                add("hard_"+split,i,f"{a} {g} {b}; {x} {past2} {y}.",(-1,0),ns)
    return rows,truth,dict(texts_by_split={k:len(v) for k,v in rows.items()},
         source_sha=input_hash.hexdigest(),name_token_count=144,name_token_overlap=0,
         predicate_families_held_disjoint=True)


def evaluate(rows,truth):
    results={}
    for mode in MODES:
        results[mode]={}
        for label,cal in (("contrastive_scope",rows["cal"]),("hard_semantic_controls",rows["cal"]+rows["hard_cal"])):
            model=fit(rows["fit"],cal,mode=mode)
            results[mode][label]=dict(common=len(model.common),separators=len(model.separators),
                signatures=len(model.signatures),calibration=assess(model,cal,truth),
                held=assess(model,rows["test"],truth),
                semantic_ood=assess(model,rows["hard_test"],truth))
    return results

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,default=SEEDS);args=cli.parse_args()
    output=dict(scope="actual_native_input_only_role_polarity_scope_fixture_not_semantic_truth",
                assets=ASSETS,seeds={})
    for seed in args.seeds:
        t=perf_counter();native=Native(args.assets,seed)
        rows,truth,stats=corpus(native,seed);assert native.initial==native.pins()
        results=evaluate(rows,truth)
        output["seeds"][str(seed)]=dict(input=stats,encoder_pins=native.pins(),
            results=results,wall_seconds=perf_counter()-t)
        print(seed,[(k,v["contrastive_scope"]["held"],v["hard_semantic_controls"]["semantic_ood"])
                    for k,v in results.items()],flush=True)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
