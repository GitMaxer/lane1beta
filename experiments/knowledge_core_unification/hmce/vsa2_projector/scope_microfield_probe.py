"""Actual native 64D BPE predicate scope, held templates and same-marker stress."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .scope_microfield import feature,ScopeExample,fit_router
from . import role_orientation as ro
from .scoped_orientation_benchmark import observations

# Scope supervision is explicit only during fit/cal. Each pattern is
# independent across novel-family test; seen templates and changed names
# isolate lexical retention, while held same-marker negatives probe failure.
BY="ordinary-agent-patient"
TR="transfer-agent-recipient"
T={
"fit":{
 BY:["had already helped","was helped by","had seen","was seen by","had called","was called by"],
 TR:["gave a book to","accepted a book from","sent a note to","received a note from","handed a parcel to","collected a parcel from"],
 None:["stood by","kept the news from","talked to","walked from","waited beside","looked at"]},
"cal":{
 BY:["had already helped","was helped by","had called","was called by","has recently seen","was recently helped by"],
 TR:["gave a book to","accepted a book from","sent a note to","received a note from","gave a gift to","received a gift from"],
 None:["waited by","hid the truth from","spoke to","drove from","stayed beside","glanced at"]},
"held":{
 BY:["had already helped","was helped by","had seen","was seen by","had called","was called by"],
 TR:["gave a book to","accepted a book from","sent a note to","received a note from","handed a parcel to","collected a parcel from"],
 None:["sat by","kept a secret from","waved to","traveled from","stood beside","stared at"]},
"recombined":{
 BY:["had already called","was recently seen by","had recently helped","had been helped by","was recently called by","will be seen by"],
 TR:["sent a book to","received a book from","gave a parcel to","accepted a parcel from","handed a note to","collected a note from"],
 None:["watched by","kept a letter from","turned to","came from","leaned beside","pointed at"]},
"unseen":{
 BY:["had watched","was watched by","has now visited","will be visited by","had followed","was followed by"],
 TR:["forwarded a message to","obtained a message from","delivered an invitation to","received an invitation from","offered a ticket to","got a ticket from"],
 None:["stood close by","concealed the report from","listened to","moved from","remained beside","laughed at"]},
}
# Additional same-marker/auxiliary contrasts were specified after the first
# panel but are *held only*; no threshold or training record changes.
T["hard_unknown"]={None:[
    "was standing by","had been waiting by","was sitting by","was walking by",
    "had just stood by","will soon wait by","kept a book from","hid a note from",
    "kept a parcel from","withheld a message from","was close to","looked to",
    "was talking to","had recently moved to","was traveling from","stayed away from",
    "had a book from","had a card from",
]}
MODES=("binding","bag","last","recode","reverse","shuffled","length")
def run_seed(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    # 5 phases * 18 authored forms * 2 independently held names * two
    # repetitions would exceed the fixed one-token pool. One fresh name pair
    # per form and phase suffices; no same name or raw text across splits.
    a=np.random.default_rng(seed+73109).permutation(pool)[:216].reshape(108,2)
    if len({core.encode_text(n)[0] for n in a.ravel()})!=216:raise RuntimeError("name alias")
    rows={m:{} for m in MODES};h=sha256();i=0
    for phase,scopes in T.items():
        for m in MODES:rows[m][phase]=[]
        for scope,forms in scopes.items():
            for phrase in forms:
                n1,n2=a[i];text=f"{n1} {phrase} {n2} yesterday."
                v,spans,pin=observations(core,text)
                if len(spans)!=2:raise RuntimeError("two observed mentions")
                h.update(bytes.fromhex(pin));h.update(v.astype("<f4").tobytes())
                for m in MODES:
                    point=feature(v,spans,m)
                    rows[m][phase].append(ScopeExample(f"{phase}-{i}",pin,scope,tuple(point)))
                i+=1
    out={}
    for m in MODES:
        model=fit_router(rows[m]["fit"],rows[m]["cal"],mode=m)
        stats={}
        for phase in ("fit","cal","held","recombined","unseen","hard_unknown"):
            c=dict(correct=0,wrong=0,known_refused=0,unknown_rejected=0,unknown_accepted=0)
            raw=dict(correct=0,wrong=0,unknown=0,unknown_accepted=0)
            for r in rows[m][phase]:
                q=model.read(r.point);p,_,_=model.raw(r.point)
                if r.scope is None:
                    c["unknown_rejected" if q.context is None else "unknown_accepted"]+=1
                    raw["unknown" if p in (None,"") else "unknown_accepted"]+=1
                else:
                    c["known_refused" if q.context is None else "correct" if q.context==r.scope else "wrong"]+=1
                    raw["correct" if p==r.scope else "wrong"]+=1
            stats[phase]=dict(gated=c,raw=raw)
        out[m]=dict(radius=model.radius,margin=model.margin,model_pin=model.digest(),prototypes=len(model.prototypes),stats=stats)
    assert out["binding"]["stats"]==out["recode"]["stats"],"orthogonal recode mismatch"
    return dict(name_count=216,source_count=i,input_sha=h.hexdigest(),results=out)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    for f,h in ro.ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    out={}
    for seed in (9801,9811,9821,9833):
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def pins():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
            before,pin=clocks(),pins()
            result=run_seed(core,seed)
            assert before==clocks() and pin==pins()
            out[str(seed)]={**result,"clocks":before,"encoder_pins":pin}
            print(seed,{m:result["results"][m]["stats"]["unseen"]["gated"] for m in MODES},flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="native64_source_typed_microfield_candidate_only",assets=ro.ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
