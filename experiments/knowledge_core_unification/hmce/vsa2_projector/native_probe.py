"""Actual stock Flat VSA/BPE input-only experiment (no ticks or decoder writes).

Small authored challenge, not a corpus benchmark. Group-disjoint scenarios,
explicit surveyed unknowns. Tests native feature acquisition, not language
generation or neural readout. A null result is reported as such.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import numpy as np
from .projector import Annotation, Example, Projector, Policy
from .benchmark import assess
from .contextual import sequence_views, STOCK, JOINT

ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}

# Each scenario group has four distinct statements: present, specifically
# denied, unresolved/withheld, and an explicit both-sided disagreement.
# Split scene nouns AND phrasing families. No level annotation is invented.
TOPICS=(
    ("fit",("boiler","winch","elevator","radiator","switchboard","compressor","gate","circuit","turbine","furnace","rail","valve")),
    ("cal",("crane","generator","pump","silo","filter","drill","engine","hose")),
    ("test",("conveyor","bridge","scanner","battery","cooler","fan","hoist","loom")),
)
TEMPLATES={
 "warning":{
  "fit":("Keep clear of the {x}; it may injure someone.","Inspection confirms the {x} poses no hazard.",
         "The {x} has a serial number.","One inspector says stop using the {x}; another says there is no danger."),
  "cal":("Do not touch the {x} while it is running; injury is possible.","The {x} is safe to operate; no caution is needed.",
         "The owner painted the {x} blue.","The notice on the {x} urges caution, but the technician explicitly denies any risk."),
  "test":("Stay away from the {x}, or you could be hurt.","There is explicitly nothing hazardous about the {x}.",
          "A receipt lists the {x} by its model number.","The crew disagrees: a supervisor calls the {x} dangerous while a colleague calls it harmless.")},
 "hypothesis":{
  "fit":("Perhaps friction explains the vibration of the {x}; this is untested.","A repeated controlled trial has already established the explanation for the {x}, not a conjecture.",
         "The {x} is made of steel.","The proposed explanation of the {x} remains speculative to one team, but another rejects it explicitly as no longer a hypothesis."),
  "cal":("We tentatively propose that heat causes the {x} to expand; no test yet.","The mechanism of the {x} is experimentally established rather than hypothetical.",
         "Someone moved the {x} yesterday.","One report calls the account of the {x} an untested guess; another explicitly says it has been established."),
  "test":("It might be pressure that changes the motion of the {x}; that suggestion awaits verification.","The cause of the {x}'s motion has been conclusively measured, not merely proposed.",
          "The catalog includes a drawing of the {x}.","Researchers disagree whether the explanation of the {x} is still a conjecture or a demonstrated result.")},
 "forecast":{
  "fit":("Tomorrow we expect the {x} to operate more slowly.","No prediction is being made about the {x}; this describes yesterday's measured result.",
         "The {x} is beside a wooden shelf.","One bulletin predicts a fault in the {x} next week; a second explicitly disclaims any forecast."),
  "cal":("The engineers estimate that the {x} will require repair next month.","This record of the {x} explicitly contains historical observations only, no forecast.",
         "A label is attached to the {x}.","The notes give a projection for the future of the {x}, but the editor says the statement is not a prediction."),
  "test":("By the end of the year the {x} is expected to consume less energy.","The account of the {x} reports past results and explicitly makes no claim about the future.",
          "A mechanic recognizes the {x}.","One part of the report anticipates future failure of the {x}; a second part explicitly rejects a predictive reading.")},
 "metaphor":{
  "fit":("The {x} is the hungry heart of the factory.","The description of the {x} is literal, with no figurative meaning.",
         "A person wrote the word '{x}'.","One author calls the {x} a sleeping giant figuratively, while another insists the usage is literal."),
  "cal":("The {x} is a stubborn mule in the workshop.","The writer expressly uses the word {x} in its ordinary nonfigurative sense.",
         "The clerk copied the label '{x}'.","The phrase about the {x} is presented both as figurative imagery and as explicitly literal description."),
  "test":("The {x} is a dragon that swallows the hours.","The term {x} refers exactly to a physical device, not a figure of speech.",
          "The index contains the entry '{x}'.","Readers disagree: one interprets the image of the {x} figuratively and the other explicitly denies a metaphor.")}
}
TRIADS=((0,0,1),(1,0,0),None,(.5,0,.5))


def corpus(core):
    out={s:[] for s,_ in TOPICS}
    texts=set()
    shuffled={s:[] for s,_ in TOPICS}
    repeated={s:[] for s,_ in TOPICS}
    h=sha256(); token_total=0; temporal_events=0
    for label,groups in TEMPLATES.items():
        for split,nouns in TOPICS:
            for i,noun in enumerate(nouns):
                group=f"{split}/{label}/{noun}"
                for j,template in enumerate(groups[split]):
                    text=template.format(x=noun)
                    if text in texts: raise RuntimeError("duplicate authored text")
                    texts.add(text)
                    ids=core.encode_text(text)
                    stim=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy()
                    if stim.shape!=(64,) or not np.isfinite(stim).all(): raise RuntimeError("stock input vector")
                    identity=sha256(text.encode()).hexdigest()
                    tokens=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
                    observed=sequence_views(stim,tokens)
                    # Preserve the identical stock view and same sequence bag;
                    # scramble only the two order-sensitive views.
                    rng=np.random.default_rng(int(identity[:16],16))
                    order=rng.permutation(len(ids))
                    if np.array_equal(order,np.arange(len(ids))): order=np.roll(order,1)
                    scrambled=sequence_views(stim,tokens,permutation=order)
                    annotation={label:Annotation(TRIADS[j])}
                    out[split].append(Example(identity,group,observed,annotation))
                    shuffled[split].append(Example(identity,group,scrambled,annotation))
                    repeated[split].append(Example(identity,group,{k:stim for k in JOINT},annotation))
                    h.update(bytes.fromhex(identity));h.update(stim.astype("<f4").tobytes())
                    h.update(tokens.astype("<f4").tobytes())
                    token_total+=len(ids)
                    temporal_events+=int((getattr(core,"last_temporal_report",None) or {}).get("event_count",0))
    return out,shuffled,repeated,dict(input_receipt_sha256=h.hexdigest(),token_count=token_total,
                                     temporal_encoded_events=temporal_events)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--assets",type=Path,default=Path(__file__).resolve().parents[4])
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for f,h in ASSETS.items():
        if sha256((a.assets/"data"/"gpt2"/f).read_bytes()).hexdigest()!=h:
            raise RuntimeError("GPT2 asset SHA mismatch: "+f)
    torch.set_num_threads(1)
    output={"evidence_class":"actual_flat_vsa_bpe_input_only_authored_four_axis",
            "device":"cpu","assets":ASSETS,"labels":list(TEMPLATES),"seeds":{},
            "native_training":False,"memory_write_grant":False,
            "note":"No output token targets, full GPT2 input assets; no actual dendritic or speech test."}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            rows,shuffled,repeated,receipt=corpus(core)
            after=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            if after!=before: raise RuntimeError("input-only contract advanced physical clocks")
            receipt.update(chemistry_tick_before=before[0],chemistry_tick_after=after[0],
                           cortex_tick_before=before[1],cortex_tick_after=after[1])
        finally:
            core.close()
        # Smaller calibration inventory than synthetic task, declared in report.
        policy=Policy(min_fit_groups=8,min_withhold_groups=6,min_cal_groups=6)
        arms={}
        for name,data,views,arm_policy in (
            ("stock64",rows,(STOCK,),policy),
            ("contextual192",rows,JOINT,policy),
            ("scrambled_order192",shuffled,JOINT,policy),
            # Three identical standardized copies reduce the effective ridge
            # by three, so multiply the penalty to maintain the same objective.
            ("repeat_stock192",repeated,JOINT,Policy(ridge=policy.ridge*3,
               ordinal_ridge=policy.ordinal_ridge*3,min_fit_groups=8,min_withhold_groups=6,min_cal_groups=6)),
        ):
            sliced={k:[Example(r.identity,r.group,{v:r.views[v] for v in views},dict(r.annotations))
                       for r in rr] for k,rr in data.items()}
            model=Projector(views,arm_policy).fit(sliced["fit"],sliced["cal"])
            measured=assess(model,sliced["test"])
            measured["split_sizes"]={k:len(v) for k,v in sliced.items()}
            measured["calibration"]=model.audit
            arms[name]=measured
            print(seed,name,{k:measured[k] for k in ("admitted_axes","coverage","selective_risk","raw_tv","raw_mixed_tv")},flush=True)
        output["seeds"][str(seed)]=dict(arms=arms,input_receipt=receipt)
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":main()
