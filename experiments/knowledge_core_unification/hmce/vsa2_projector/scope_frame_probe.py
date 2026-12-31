"""Matched native predicate contrast, known anchor retention vs novel semantics."""
from pathlib import Path
from hashlib import sha256
import argparse,json
import numpy as np
from .scope_contrast import span,ContrastPair
from .scope_frame import fit_frames
from .scope_microfield_probe import BY,TR,T
from .scoped_orientation_benchmark import observations
from . import role_orientation as ro

# Positive/negative pair shares markers and local content. Four pairs for
# ordinary relations and six transfer verbs, repeated on independent names.
PAIRS={
 BY:[("was helped by","was standing by"),("was seen by","was sitting by"),("was called by","was waiting by"),
     ("had helped","had stood"),("had seen","had waited"),("had called","had sat")],
 TR:[("gave a book to","looked at a book next to"),("accepted a book from","kept a book from"),
     ("sent a note to","looked at a note next to"),("received a note from","hid a note from"),
     ("handed a parcel to","looked at a parcel next to"),("collected a parcel from","kept a parcel from")]
}
# Explicitly held lexical polysemy and role-change stress; the anchor alone
# must NOT be treated as proof even when it recognizes a known word.
POLY={"hard_known_word_unknown":[
 "called for","had called for","was called after","had seen a sign near",
 "had helped to avoid","had helped before",
 "gave up on","sent away from","received no reply from",
 "accepted without asking","handed over near","collected information about",
]}
def experiment(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    n=np.random.default_rng(seed+74111).permutation(pool)[:312]
    if len(n)!=312 or len({core.encode_text(x)[0] for x in n})!=312:raise RuntimeError("independent names")
    i=0;h=sha256();pairs=[]
    def obs(phrase):
        nonlocal i
        a,b=n[i:i+2];i+=2
        text=f"{a} {phrase} {b} yesterday."
        v,k,p=observations(core,text)
        if len(k)!=2:raise RuntimeError("mention boundary")
        h.update(bytes.fromhex(p));h.update(v.astype("<f4").tobytes())
        return span(v,k),p
    # Three independently sourced pairs/template, all raw text different.
    for scope,rows in PAIRS.items():
        for j,(pos,neg) in enumerate(rows):
            for rep in range(3):
                x,p=obs(pos);y,q=obs(neg)
                pairs.append(ContrastPair(f"{scope}-{j}-{rep}",scope,p,q,x,y))
    # 72 source clauses/144 names fit, then 72 held clauses/144 names,
    # and 12 known-word stress/24 names, all independently split.
    router=fit_frames(pairs)
    out={}
    for phase in ("held","recombined","unseen","hard_unknown"):
        stats=dict(correct=0,wrong=0,refused=0,unknown_rejected=0,unknown_accepted=0)
        for scope,forms in T[phase].items():
            for phrase in forms:
                x,_=obs(phrase);q=router.read(x)
                if scope is None:stats["unknown_rejected" if q.context is None else "unknown_accepted"]+=1
                else:stats["refused" if q.context is None else "correct" if q.context==scope else "wrong"]+=1
        out[phase]=stats
    x=POLY["hard_known_word_unknown"];bad=0
    for p in x:
        v,_=obs(p);bad+=router.read(v).context is not None
    out["known_word_role_change"]=dict(unknown_rejected=len(x)-bad,unknown_accepted=bad)
    assert i==312
    return dict(name_count=i,source_pairs=len(pairs),model_pin=router.digest(),input_sha=h.hexdigest(),anchors=len(router.lexical.anchors),frames=len(router.frames),stats=out)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out={}
    for f,h in ro.ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    for seed in (9883,9887,9901,9907):
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def pins():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
            before,pin=clocks(),pins()
            r=experiment(core,seed);assert before==clocks() and pin==pins()
            out[str(seed)]={**r,"clocks":before,"encoder_pins":pin};print(seed,r["stats"],flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="paired_typed_ordered_frame_candidate_only",assets=ro.ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
