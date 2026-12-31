"""Matched source-curriculum test for learned role orientation.

Same fit/cal example count, same held names and clauses. Baseline only sees
ordinary active/passive 'by' clauses; mixed sees half ordinary and half
transfer expressions with to/from. No model or threshold changed. Domain
guard replaces all structural unknown calibration rows with same-marker
unknown-domain rows at equal budget. Wrong-meaning held counterfactual uses
actor-first 'kept a secret from' vs actor-first 'sent a note to' clauses.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from . import role_orientation as ro

SEEDS=(8911,8923,8933)
ARMS=("last","mean","all","full","length","graph","last_shuffled","last_recode")
TRANSFER={
 "fit":(("sent a note to","received a note from","near dawn","delivered a letter to","obtained a letter from","after lunch"),
        ("handed a parcel to","collected a parcel from","outside","forwarded a message to","got a message from","afterward")),
 "cal":(("gave a card to","accepted a card from","yesterday","forwarded a record to","received a record from","today"),
        ("offered a ticket to","obtained a ticket from","near the station","passed a document to","received a document from","later")),
 "test":(("placed a call to","received a call from","outside the building","sent an invitation to","received an invitation from","shortly before sunset"),
         ("passed a request to","got a request from","during the meeting","delivered a package to","obtained a package from","that evening"),
         ("sent a letter to","received a letter from","on the road","gave a gift to","accepted a gift from","after dusk"))
}

def label(names,pattern,v1,v2):
    x=[names[k] for k in pattern]
    first=x[1::-1] if v1 else x[:2];second=x[3:1:-1] if v2 else x[2:]
    return (2 if first[0]==first[1] and second[0]==second[1] else
            0 if first==second else 1 if first==second[::-1] else -1)

def transfer_clause(a,b,active,reverse,tail,voice):
    return f"{a} {reverse if voice else active} {b} {tail}"

def wrong_clause(a,b,marker,half):
    # Both are actor-first. Same markers have different roles depending on
    # lexical relation predicate. No marker itself determines agency.
    forms=(("kept a secret from","sent a message to"),("hid the news from","gave a note to"))
    return f"{a} {forms[half][0] if marker else forms[half][1]} {b} {'yesterday' if half==0 else 'later'}"


def panel(core,seed):
    pool=[n for n in dict.fromkeys(ro.NAMES.split()) if len(core.encode_text(n))==1]
    if len(pool)<288:raise RuntimeError("single-token name inventory")
    names=np.random.default_rng(seed+61019).permutation(pool)[:288].reshape(72,4)
    name_ids=np.array([[core.encode_text(n)[0] for n in row] for row in names])
    if len(set(name_ids.ravel()))!=288:raise RuntimeError("name token alias")
    base={s:[] for s in ("fit","cal","test")}
    mixed={s:[] for s in ("fit","cal","test")}
    guard_cal=[];held_transfer=[];held_wrong=[];h=sha256();cache={}
    def add(i,text,y):
        receipt=sha256(text.encode()).hexdigest()
        if receipt not in cache:
            ids=core.encode_text(text)
            v=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids]).astype(float)
            mask=np.array([core.decode_token(t).strip().isalpha() and
                           core.decode_token(t).strip()[:1].isupper() for t in ids],bool)
            if mask.sum()!=4:raise RuntimeError("authored mention boundaries")
            p=np.random.default_rng(seed*10000+i).permutation(len(ids))
            feats={arm:ro.feature(v,mask,arm,permutation=p if arm=="last_shuffled" else None) for arm in ARMS}
            cache[receipt]=feats
            h.update(bytes.fromhex(receipt));h.update(np.asarray(ids,dtype="<u4").tobytes());h.update(v.astype("<f4").tobytes());h.update(mask.tobytes())
        return (i,y,cache[receipt],receipt)
    for i,ns in enumerate(names):
        split="fit" if i<24 else "cal" if i<48 else "test"
        c=ro.CLAUSES[split][i%len(ro.CLAUSES[split])]
        tr=TRANSFER[split][i%len(TRANSFER[split])]
        for j,pat in enumerate(ro.KNOWN+ro.UNKNOWN):
            x=[ns[k] for k in pat]
            for v1 in (False,True):
                for v2 in (False,True):
                    y=label(ns,pat,v1,v2)
                    standard=ro.clause(*x[:2],*c[:2],v1,split,i)+"; "+ro.clause(*x[2:],*c[2:],v2,split,i)+"."
                    sr=add(i,standard,y);base[split].append(sr)
                    if split=="test" or i%2==0:mr=sr
                    else:
                        transfer=transfer_clause(*x[:2],*tr[:3],v1)+"; "+transfer_clause(*x[2:],*tr[3:],v2)+"."
                        mr=add(i,transfer,y)
                    mixed[split].append(mr)
                    if split=="cal":
                        if j>=3:
                            pat2=ro.KNOWN[j-3];z=[ns[k] for k in pat2]
                            wrong=wrong_clause(*z[:2],v1,0)+"; "+wrong_clause(*z[2:],v2,1)+"."
                            guard_cal.append(add(i,wrong,-1))
                        else:guard_cal.append(mr)
                    if split=="test":
                        transfer=transfer_clause(*x[:2],*tr[:3],v1)+"; "+transfer_clause(*x[2:],*tr[3:],v2)+"."
                        held_transfer.append(add(i,transfer,y))
                        wrong=wrong_clause(*x[:2],v1,0)+"; "+wrong_clause(*x[2:],v2,1)+"."
                        # Both grammatical actors are first despite marker.
                        held_wrong.append(add(i,wrong,label(ns,pat,False,False)))
    guarded={**mixed,"cal":guard_cal}
    curricula={"by_only":base,"mixed":mixed,"mixed_domain_guard":guarded}
    lengths={k:{s:len(v) for s,v in rows.items()} for k,rows in curricula.items()}
    if len({tuple(v.values()) for v in lengths.values()})!=1:raise RuntimeError("unequal curriculum dose")
    results={}
    for name,data in curricula.items():
        transfer={**data,"paraphrase":held_transfer};wrong={**data,"paraphrase":held_wrong}
        arms={}
        for arm in ARMS:
            a=ro.evaluate(transfer,arm);b=ro.evaluate(wrong,arm)
            if a.get("held")!=b.get("held") or a.get("radius")!=b.get("radius") or a.get("margin")!=b.get("margin"):
                raise RuntimeError("held stress altered fitted gate")
            arms[arm]={**a,"transfer_held":a.pop("paraphrase",None),
                       "wrong_meaning_held":b.get("paraphrase")}
            arms[arm].pop("paraphrase",None)
        for field in ("held","transfer_held","wrong_meaning_held"):
            if arms["last"].get(field)!=arms["last_recode"].get(field):raise RuntimeError("equal-info recode mismatch")
        results[name]=arms
    return dict(groups={"fit":24,"cal":24,"test":24},name_count=288,name_token_overlap=0,
        input_sha=h.hexdigest(),unique_source_views=len(cache),dose=lengths,held_transfer_n=len(held_transfer),
        held_wrong_n=len(held_wrong),results=results)


def run(root,seeds):
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    torch.set_num_threads(1)
    for f,h in ro.ASSETS.items():
        if sha256((root/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    out={}
    for seed in seeds:
        core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            def enc_hash():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            before=clock();pins=enc_hash();updates=core.vsa_encoder.hashed_sdr.learn_updates
            r=panel(core,seed);after=clock()
            if before!=after or pins!=enc_hash() or updates!=core.vsa_encoder.hashed_sdr.learn_updates:
                raise RuntimeError("physical/encoder state changed")
        finally:core.close()
        out[str(seed)]={**r,"clocks_before":before,"clocks_after":after,"encoder_pins":pins}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    result={"scope":"actual_native_flat_BPE_input_only_matched_grammar_curricula","assets":ro.ASSETS,"seeds":run(a.assets,a.seeds)}
    raw=json.dumps(result,indent=2,allow_nan=False)
    if a.out is None:print(raw)
    else:a.out.write_text(raw+"\n")
