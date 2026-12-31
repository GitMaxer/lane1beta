"""Input-only actual native GPT2 tokenizer and VSA projection; no Flat physics.

This is a deliberately bounded authored two-clause repeated-name fixture.
Names and verbs are held disjoint between splits. Semantic OOD includes
active-like stative and passive-like progressive gaps indistinguishable by
learned recurrent function-view signatures. Report restrictive calibration,
not claim agency or general language understanding.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import argparse,json
from time import perf_counter
import numpy as np
from ..hmce.vsa2_projector.role_order_bpe import NAMES
from ..hmce.vsa2_projector.native_probe import ASSETS
from .scope_operator import Example,fit,assess

SEEDS=(17731,17737,17749)
VERBS={
    "fit":(("greeted","greeted","called","called"),
           ("noticed","noticed","welcomed","welcomed"),
           ("helped","helped","followed","followed"),
           ("saw","seen","invited","invited")),
    "cal":(("contacted","contacted","assisted","assisted"),
           ("encouraged","encouraged","observed","observed")),
    "test":(("approached","approached","telephoned","telephoned"),
            ("encountered","encountered","congratulated","congratulated"),
            ("met","met","visited","visited")),
}
# Distinct action predicates in training, calibration and held tests.
BAD={
    "fit":("was near","walked by","did not greet","was waiting beside","'s friend greeted"),
    "cal":("was beside","stood by","did not contact","was staying near","'s friend contacted"),
    "test":("was around","sat by","did not visit","was living near","'s friend visited"),
}
HARD={
    "cal":("resembled","was standing by"),
    "test":("equaled","was sitting by"),
}
MODES=("ordered","bag","length","full")


class Native:
    def __init__(self,assets,seed):
        import torch
        from ziwago.app import tokenizer
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        torch.set_num_threads(1)
        self.t=tokenizer;self.assets=assets
        for f,expected in ASSETS.items():
            assert sha256((assets/"data/gpt2"/f).read_bytes()).hexdigest()==expected
        v,m=(str(assets/"data/gpt2"/f) for f in ("vocab.json","merges.txt"))
        tokenizer._init_bpe_worker(v,m)
        self.owner=CompositionalVSABPEEncoder(v,m,n_base=2048,n_sdr=2048,
                     n_modules=8,active_per_module=5,d_out=64,seed=seed)
        self.initial=self.pins()
        self.cache={}
    def ids(self,text):
        vocab,merges,cache=self.t._worker_bpe_state()
        out=[]
        for piece in self.t._GPT2_PAT.findall(" "+text.strip()):
            out.extend(self.t._bpe_encode_piece(piece,vocab,merges,cache))
        return out
    def views(self,ids):
        result=[]
        for i in ids:
            if i not in self.cache:
                v=self.owner.project_token_to_cortex(i).detach().float().cpu().contiguous().numpy()
                self.cache[i]=tuple(map(float,v))
            result.append(self.cache[i])
        return tuple(result)
    def pins(self):
        pin=lambda x:sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        return dict(micro_weights=pin(self.owner.hashed_sdr.micro_weights),
            w_proj=pin(self.owner.w_proj),base_bins=pin(self.owner.base_active_bins),
            updates=self.owner.hashed_sdr.learn_updates)


def corpus(c,seed):
    pool=[n for n in dict.fromkeys(NAMES.split()) if len(c.ids(n))==1]
    rng=np.random.default_rng(seed+49131)
    names=rng.permutation(pool)[:144].reshape(72,2)
    assert len({c.ids(n)[0] for n in names.ravel()})==144
    rows={s:[] for s in ("fit","cal","test","hard_cal","hard_test")}
    truth={};input_hash=sha256();counts={}
    def add(part,group,text,o,ns):
        sid=sha256(text.encode()).hexdigest()
        if sid in truth:raise ValueError("duplicate text")
        ids=c.ids(text);expected={c.ids(n)[0] for n in ns}
        ix=tuple(i for i,t in enumerate(ids) if t in expected)
        if len(ix)!=4:raise ValueError((text,ids,ix))
        v=c.views(ids);r=Example(f"{seed}:{group}",sid,v,o)
        rows[part].append(r);truth[sid]=ix
        input_hash.update(bytes.fromhex(sid));input_hash.update(np.asarray(ids,dtype="<u4").tobytes())
        input_hash.update(np.asarray(v,dtype="<f4").tobytes())
    for i,ns in enumerate(names):
        a,b=ns
        split="fit" if i<24 else "cal" if i<48 else "test"
        v,p,u,q=VERBS[split][i%len(VERBS[split])]
        # Mention order is kept fixed in matched voice counterfactuals.
        # Half of source groups reverse the second occurrence ordering.
        x,y=(a,b) if i%2 else (b,a)
        for oa in (0,1):
            for ob in (0,1):
                gap0=v if oa==0 else f"was {p} by"
                gap1=u if ob==0 else f"was {q} by"
                add(split,i,f"{a} {gap0} {b}; {x} {gap1} {y}.",(oa,ob),ns)
        # Match unknown scope operators with known second clause.
        for gap in BAD[split]:
            text=f"{a}{gap} {b}; {x} {u} {y}." if gap.startswith("'") else f"{a} {gap} {b}; {x} {u} {y}."
            add(split,i,text,(-1,0),ns)
        if split!="fit":
            # Unseen predicates with identical learned function signature:
            # explicitly outside the authored agent/patient acquisition goal.
            for gap in HARD[split]:
                add("hard_"+split,i,f"{a} {gap} {b}; {x} {u} {y}.",(-1,0),ns)
    for k,v in rows.items():counts[k]=len(v)
    return rows,truth,dict(texts_by_split=counts,source_sha=input_hash.hexdigest(),
        name_token_count=144,split_group_counts=(24,24,24),name_token_overlap=0,
        verb_split_disjoint=True)


def evaluate(rows,truth):
    results={}
    for mode in MODES:
        results[mode]={}
        for label,cal in (("grammar_controls",rows["cal"]),("hard_semantic_controls",rows["cal"]+rows["hard_cal"])):
            model=fit(rows["fit"],cal,mode=mode)
            results[mode][label]=dict(common=len(model.common),separators=len(model.separators),
                signatures=len(model.signatures),calibration=assess(model,cal,truth),
                held=assess(model,rows["test"],truth),
                semantic_ood=assess(model,rows["hard_test"],truth))
    return results

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--assets",required=True,type=Path);cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=cli.parse_args()
    output=dict(scope="actual_native_GPT2_tokenizer_and_CompositionalVSABPEEncoder_no_Flat_or_physical_ticks",
                assets=ASSETS,seeds={})
    for seed in args.seeds:
        t=perf_counter();native=Native(args.assets,seed)
        rows,truth,stats=corpus(native,seed)
        assert native.initial==native.pins()
        results=evaluate(rows,truth)
        output["seeds"][str(seed)]=dict(input=stats,encoder_pins=native.pins(),
            results=results,wall_seconds=perf_counter()-t)
        print(seed,[(k,v["grammar_controls"]["held"],v["hard_semantic_controls"]["semantic_ood"])
                    for k,v in results.items()],flush=True)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
