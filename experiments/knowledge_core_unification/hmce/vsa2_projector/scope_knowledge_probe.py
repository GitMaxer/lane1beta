"""Native input A->B scope memory acquisition with fixed frame computation."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .scope_knowledge import ScopeKnowledge,ScopeCheck
from .scope_contrast import span,ContrastPair
from .scope_contrast_probe import PAIRS,POLY
from .scope_microfield_probe import BY,TR,T
from .scoped_orientation_benchmark import observations
from . import role_orientation as ro

def experiment(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    n=np.random.default_rng(seed+74823).permutation(pool)[:312]
    if len(n)!=312 or len({core.encode_text(x)[0] for x in n})!=312:raise RuntimeError("names")
    i=0;h=sha256()
    def obs(phrase):
        nonlocal i
        a,b=n[i:i+2];i+=2
        text=f"{a} {phrase} {b} yesterday."
        v,k,p=observations(core,text)
        if len(k)!=2:raise RuntimeError("mentions")
        h.update(bytes.fromhex(p));h.update(v.astype("<f4").tobytes())
        return span(v,k),p
    def fit(scope):
        pairs=[]
        for j,(pos,neg) in enumerate(PAIRS[scope]):
            for rep in range(2):
                x,p=obs(pos);y,q=obs(neg)
                pairs.append(ContrastPair(f"{scope}-fit-{j}-{rep}",scope,p,q,x,y))
        return pairs
    def checks(scope,tag,known,unknown):
        out=[]
        for expected,rows in ((scope,known),(None,unknown)):
            for j,phrase in enumerate(rows):
                x,p=obs(phrase)
                out.append(ScopeCheck(f"{tag}-{expected}-{j}",p,expected,x))
        return out
    a_fit,b_fit=fit(BY),fit(TR) # independent lexical sources / names
    a_check=checks(BY,"a-cal",T["held"][BY],["was standing by","was sitting by","was waiting by"])
    b_check=checks(TR,"b-cal",T["held"][TR],["kept a book from","hid a note from","kept a parcel from"])
    a_held=checks(BY,"a-held",T["held"][BY]+T["recombined"][BY],["was walking by","had seen a sign near","had called for"])
    b_held=checks(TR,"b-held",T["recombined"][TR],["kept a letter from","gave up on","received no reply from"])
    untouched=checks(TR,"b-untouched",T["unseen"][TR],["had a book from","was close to","concealed the report from"])
    zero=ScopeKnowledge()
    a,qa=zero.extend(a_fit,a_check,expected_digest=zero.digest())
    # Before B, independently observed B held positive inputs are unknown,
    # but do not assert "known absence" into the protection ledger.
    before_a=[a.read(r.span) for r in a_held]
    before_b=[a.read(r.span) for r in b_held]
    ab,qb=a.extend(b_fit,b_check,expected_digest=a.digest())
    after_a=[ab.read(r.span) for r in a_held]
    after_b=[ab.read(r.span) for r in b_held]
    assert before_a==after_a,"old held role reads changed"
    restored=ScopeKnowledge.restore(ab.snapshot(),expected_digest=ab.digest())
    assert restored.snapshot()==ab.snapshot()
    def metrics(held,qs):
        out=dict(correct=0,wrong=0,refused=0,unknown_rejected=0,unknown_accepted=0)
        for r,q in zip(held,qs):
            if r.expected is None:out["unknown_rejected" if q.context is None else "unknown_accepted"]+=1
            else:out["refused" if q.context is None else "correct" if q.context==r.expected else "wrong"]+=1
        return out
    return dict(name_count=i,input_sha=h.hexdigest(),a_pin=a.digest(),ab_pin=ab.digest(),a_cal=qa,b_cal=qb,
                old_a=metrics(a_held,before_a),old_a_retained=len(after_a),before_b=metrics(b_held,before_b),
                after_b=metrics(b_held,after_b),untouched=metrics(untouched,[ab.read(r.span) for r in untouched]),
                knowledge_bytes=len(ab.snapshot().encode()),restored_exact=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out={}
    for f,h in ro.ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    for seed in (9911,9923,9931,9941):
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            def pins():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            def clocks():return int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)
            before,pin=clocks(),pins()
            r=experiment(core,seed);assert before==clocks() and pin==pins()
            out[str(seed)]={**r,"clocks":before,"encoder_pins":pin};print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="paired_typed_scope_knowledge_A_to_B_candidate_only",assets=ro.ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
