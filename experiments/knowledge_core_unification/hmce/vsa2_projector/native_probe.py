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
                    out[split].append(Example(sha256(text.encode()).hexdigest(),group,
                        {"native_vsa64":stim},{"%s"%label:Annotation(TRIADS[j])}))
    return out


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
            "physical_ticks":0,"native_training":False,"memory_write_grant":False,
            "note":"No output token targets, full GPT2 input assets; no actual dendritic or speech test."}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),
                  speech_representation="coincidence",collect_telemetry=False)
        try:
            rows=corpus(core)
        finally:
            core.close()
        # Smaller calibration inventory than synthetic task, declared in report.
        policy=Policy(min_fit_groups=8,min_withhold_groups=6,min_cal_groups=6)
        model=Projector(("native_vsa64",),policy).fit(rows["fit"],rows["cal"])
        measured=assess(model,rows["test"])
        measured["split_sizes"]={k:len(v) for k,v in rows.items()}
        measured["calibration"]=model.audit
        output["seeds"][str(seed)]=measured
        print(seed,{k:measured[k] for k in ("admitted_axes","coverage","selective_risk","raw_tv","raw_mixed_tv")},flush=True)
    a.out.write_text(json.dumps(output,indent=2,allow_nan=False))

if __name__=="__main__":main()
