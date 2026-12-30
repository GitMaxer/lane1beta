"""Actual native Flat BPE input-only test on source-disjoint authored clauses.

The task is observed mention-order topology, NOT semantic agency. The
passive-voice control intentionally changes grammatical agency without
changing the mention graph; evaluate as out-of-domain for any role claim.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .role_order_producer import Example, sequence_feature, fit, assess
from .native_probe import ASSETS

SEEDS=(8817,8821,8831)
NAMES="Alice Bob Carol Dave Erin Frank Grace Henry Irene Jack Kate Leo Mary Nina Oscar Paul Quinn Rose Sam Tina Uma Victor Wendy Xavier Yvonne Zoe Adam Amy Alex Andrew Anna Anthony Arthur Audrey Barbara Ben Betty Brian Bruce Carl Cathy Charles Chris Clara Daniel David Deborah Dennis Diana Donna Doris Dylan Edward Eleanor Elizabeth Emily Emma Eric Eva Evelyn Fred George Gloria Hannah Harry Helen Howard Ian Isaac Jacob James Jane Janet Jared Jason Jean Jeff Jeffrey Jennifer Jerry Jessica Jim Joan Joe John Jonathan Joseph Josh Joyce Judy Julia Karen Kathy Kevin Kim Kyle Laura Lauren Linda Lisa Logan Lori Louis Lucas Lucy Luke Maria Mark Martin Matthew Megan Michael Michelle Mike Nancy Natalie Neil Nick Nicole Noah Nora Oliver Olivia Owen Patrick Peter Philip Rachel Ralph Rebecca Richard Rick Robert Roger Ronald Ruth Ryan Sally Sandra Sarah Scott Sean Sharon Simon Sophia Stephen Steve Susan Taylor Teresa Thomas Timothy Tom Tony Tyler Vanessa Vera Veronica Victoria Vincent Walter William Zach Aaron Abigail Alan Albert Alicia Amanda Amber Angela Anita Annie April Arnold Ashton Austin Autumn Bailey Barry Beatrice Belinda Benjamin Bernard Beth Blake Brendan Brittany Calvin Cameron Candace Carla Carmen Carrie Cassandra Cecil Celia Chad Chelsea Cheryl Christian Christina Christine Cindy Claire Colin Connor Courtney Craig Cynthia Dale Dana Danielle Darren Dawn Dean Derek Devin Diane Dominic Donald Dorothy Douglas Edgar Edna Elaine Elena Ellen Elliot Ellis Elsie Ernest Esther Ethan Eugene Evan Felicia Felix Fiona Florence Francis Frances Franklin Gabrielle Gavin Geoffrey Gerald Gina Gordon Greg Gregory Gretchen Harold Harvey Hazel Heather Holly Hope Hugh Isabel Isabella Jackie Jackson Jade Jamie Janice Jasmine Jasper Jill Joanna Joanne Joel Jordan Josephine Joy Julian Julie Justin Kara Karl Katherine Kathleen Katie Kayla Kelly Kenneth Kerry Kirsten Krista Kurt Lacey Lance Larry Leah Leonard Lesley Lewis Lily Louise Lydia Marcus Margaret Marie Marjorie Martha Mason Max Maxwell Melanie Melissa Melody Mia Miranda Mitchell Molly Monica Morgan Neil Nelson Nicholas Nigel Norman Paige Pamela Patricia Paula Perry Phoebe Preston Priscilla Raymond Reginald Renee Rita Rob Robin Rosa Roy Ruby Russell Sabrina Sadie Samantha Samuel Sara Scott Selena Seth Sheila Shirley Sidney Sierra Sonia Stacy Stanley Stella Stephanie Stuart Sylvia Tammy Tanya Terrence Terry Theodore Tiffany Todd Tracy Travis Trevor Troy Valerie Vivian Wallace Warren Wayne Wesley Will Wyatt Zack Zoey"
ACTIVE={
 "fit":("{0} saw {1} near dawn; {2} called {3} after lunch.",
        "{0} greeted {1} outside; {2} noticed {3} afterward.",
        "{0} followed {1} before noon; {2} reached {3} later.",
        "{0} invited {1} to dinner; {2} welcomed {3} inside."),
 "cal":("{0} contacted {1} yesterday; {2} assisted {3} today.",
        "{0} observed {1} near the station; {2} encouraged {3} later."),
 "test":("{0} approached {1} outside the building; {2} telephoned {3} shortly before sunset.",
         "{0} encountered {1} during the meeting; {2} congratulated {3} that evening.",
         "{0} met {1} on the road; {2} visited {3} after dusk.")}
PASSIVE={
 "cal":("{0} was contacted by {1} yesterday; {2} assisted {3} today.",
        "{0} was observed by {1} near the station; {2} encouraged {3} later."),
 "test":("{0} was approached by {1} outside the building; {2} telephoned {3} shortly before sunset.",
         "{0} was encountered by {1} during the meeting; {2} congratulated {3} that evening.",
         "{0} was met by {1} on the road; {2} visited {3} after dusk.")}
KNOWN=((0,1,0,1),(0,1,1,0),(0,0,1,1))
UNKNOWN=((0,1,0,2),(0,1,2,3),(0,0,0,1))
ARMS=("stock_native","ordered","bag","ordered_shuffled","ordered_recode",
      "topology","topology_shuffled","topology_recode")


def corpus(core,seed):
    # Predeclared single-token names only. This is a deliberately bounded
    # lexical fixture, not evidence that arbitrary/multi-token names work.
    pool=[n for n in dict.fromkeys(NAMES.split()) if len(core.encode_text(n))==1]
    if len(pool)<288:raise RuntimeError("single-token name inventory insufficient")
    rng=np.random.default_rng(seed+41001)
    names=rng.permutation(pool)[:288].reshape(72,4)
    token_ids=np.array([[core.encode_text(n)[0] for n in row] for row in names])
    if len(set(token_ids.ravel()))!=288:raise RuntimeError("name token alias")
    rows={s:[] for s in ("fit","cal","test","passive_cal","passive_test")}
    input_hash=sha256();counts={s:[] for s in rows};seen=set()
    def prepare(split,group,text,label,passive=False):
        receipt=sha256(text.encode()).hexdigest()
        if receipt in seen:raise RuntimeError("duplicate source clause")
        seen.add(receipt);ids=core.encode_text(text)
        v=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
        stock=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy()
        p=np.random.default_rng(seed*10000+group).permutation(len(ids))
        key="passive_"+split if passive else split;counts[key].append(len(ids))
        input_hash.update(bytes.fromhex(receipt));input_hash.update(np.asarray(ids,dtype="<u4").tobytes())
        input_hash.update(v.astype("<f4").tobytes());input_hash.update(stock.astype("<f4").tobytes())
        features={"stock_native":tuple(map(float,stock))}
        for arm in ARMS[1:]:
            features[arm]=sequence_feature(v,arm,permutation=p if arm.endswith("_shuffled") else None)
        rows[key].append({arm:Example(f"{seed}:{group}",receipt,x,label) for arm,x in features.items()})
    for i,n in enumerate(names):
        split="fit" if i<24 else "cal" if i<48 else "test"
        template=ACTIVE[split][i%len(ACTIVE[split])]
        for j,pattern in enumerate(KNOWN+UNKNOWN):
            label=f"mention-{j}" if j<3 else None
            prepare(split,i,template.format(*(n[k] for k in pattern)),label)
        if split!="fit":
            template=PASSIVE[split][i%len(PASSIVE[split])]
            for pattern in KNOWN[:2]:
                prepare(split,i,template.format(*(n[k] for k in pattern)),None,passive=True)
    stats=dict(single_token_pool=len(pool),names_used=288,groups_by_split={"fit":24,"cal":24,"test":24},
               name_token_overlap=0,template_counts={s:len(t) for s,t in ACTIVE.items()},
               input_sha=input_hash.hexdigest(),texts=len(seen),
               token_lengths={s:{"n":len(v),"min":min(v),"max":max(v)} for s,v in counts.items()},
               name_split_sha={s:sha256(token_ids[a:b].astype("<u4").tobytes()).hexdigest()
                               for s,a,b in (("fit",0,24),("cal",24,48),("test",48,72))})
    return rows,stats


def evaluate(rows):
    results={}
    for arm in ARMS:
        data={s:[r[arm] for r in rr] for s,rr in rows.items()}
        train=[r for r in data["fit"] if r.type_id is not None]
        item={}
        for scope,cal in (("mention_structure",data["cal"]),
                          ("passive_unknown_control",data["cal"]+data["passive_cal"])):
            try:model=fit(train,cal)
            except ValueError as e:
                item[scope]={"fit_refused":str(e)}
                continue
            held=assess(model,data["test"])
            passive=assess(model,data["passive_test"])
            gate=held["correct"]>=.8*held["known"] and not held["wrong"] and not held["accepted_unknown"]
            item[scope]={"gate_enabled":model.radius is not None,"radius":model.radius,"margin":model.margin,
                         "cal_coverage":model.cal_coverage,"cal":assess(model,cal),"held":held,
                         "passive_ood":passive,"held_structure_gate":gate,
                         "held_passive_gate":gate and not passive["accepted_unknown"]}
        results[arm]=item
    for a,b in (("ordered","ordered_recode"),("topology","topology_recode")):
        for scope in ("mention_structure","passive_unknown_control"):
            for field in ("held","passive_ood"):
                if results[a][scope].get(field)!=results[b][scope].get(field):
                    raise RuntimeError("equal-information coordinate recode changed decisions")
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for f,expected in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("stock GPT2 asset mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual_native_flat_bpe_input_only_authored_mention_order_not_semantic_agency",
            "assets":ASSETS,"seeds":{}}
    for seed in a.seeds:
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            def clock():return (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            def enc_hash():
                v=core.vsa_encoder
                return tuple(sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for t in (v.hashed_sdr.micro_weights,v.w_proj,v.base_active_bins))
            before=clock();pins=enc_hash();updates=core.vsa_encoder.hashed_sdr.learn_updates
            rows,stats=corpus(core,seed);after=clock()
            if before!=after or pins!=enc_hash() or updates!=core.vsa_encoder.hashed_sdr.learn_updates:
                raise RuntimeError("physical clock/encoder mutation")
            mode=core.temporal_mode
        finally:core.close()
        output["seeds"][str(seed)]={"input":stats,"clocks_before":before,"clocks_after":after,
                                     "encoder_pins":pins,"temporal_mode":mode,"arms":evaluate(rows)}
    raw=json.dumps(output,indent=2,allow_nan=False)
    if a.out is not None:a.out.write_text(raw+"\n")
    else:print(raw)


if __name__=="__main__":main()
