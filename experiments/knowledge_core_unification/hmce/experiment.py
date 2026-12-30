"""Fixed authored bilingual-ish controlled panel; not natural-language benchmark.
Train/cal/test rows are distinct; labels never used by inference. No native state.
"""
import json
import random
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from classifier import Atlas, Observation, AXES, LABELS

# Each side represents a *local annotated reading*, not world truth.
# FIT 0:4; CAL 4:7; TEST 7:10. Explicit counterlabels in this small panel only.
# Labels and text authored independently of classifier code; held sentences
# avoid exact copies, but share lexical markers (see report).
PANEL = [
 ("topology.hub","topology.leaf",
  ["a hub links several clusters","the network hub joins many paths","a central hub connects communities","the hub links multiple domains",
   "a hub connects distinct clusters","this hub joins many communities","a network hub links routes",
   "the hub links distant groups","a hub connects diverse communities","a central hub joins routes"],
  ["a leaf ends a branch","the peripheral leaf has no children","a terminal leaf ends the path","a leaf has no outgoing branches",
   "the leaf ends this branch","a terminal leaf has no descendants","a peripheral leaf ends a route",
   "a leaf ends a distant branch","the terminal leaf has no children","a peripheral leaf ends the branch"]),
 ("role.agent","role.patient",
  ["the agent initiates an action","an agent acts on a target","the agent performs the action","an agent initiates change",
   "the agent performs a task","an agent initiates movement","the agent acts on an object",
   "an agent performs a transfer","the agent initiates a process","an agent acts on a device"],
  ["the patient receives the action","a patient is affected by the agent","the patient undergoes a change","the patient receives a transfer",
   "a patient undergoes the process","the patient receives a stimulus","a patient is affected by an action",
   "the patient undergoes a transformation","a patient receives a gift","the patient is affected by a process"]),
 ("semiotics.literal","semiotics.metaphor",
  ["the phrase is literal and direct","a literal expression describes the object","the literal meaning is direct","a literal reading names the object",
   "the literal meaning names the thing","a literal description is direct","the phrase has a literal meaning",
   "the literal reading describes a device","the phrase has a literal direct meaning","a literal expression names a particle"],
  ["this metaphor transfers meaning","a metaphor compares unlike things","the metaphor is a figurative analogy","a metaphor transfers a property",
   "a metaphor compares two concepts","this is a metaphor and figurative analogy","the metaphor transfers a meaning",
   "this metaphor compares a city to a machine","a metaphor transfers an abstract property","the metaphor is a figurative comparison"]),
 ("epistemics.hypothesis","epistemics.opinion",
  ["a hypothesis requires testing","the hypothesis awaits verification","this hypothesis is a testable conjecture","a hypothesis may be tested",
   "a hypothesis requires experimental testing","the hypothesis awaits a test","a testable hypothesis needs verification",
   "the hypothesis requires further testing","a hypothesis awaits experimental verification","a testable hypothesis addresses this issue"],
  ["an opinion expresses personal taste","this opinion is subjective","a personal opinion expresses preference","the opinion reflects subjective taste",
   "a subjective opinion reflects preference","the opinion expresses personal preference","a personal opinion reflects taste",
   "this subjective opinion expresses taste","an opinion reflects personal preference","a personal opinion reflects a subjective judgment"]),
 ("time.archive","time.forecast",
  ["an archive records a past event","the archival record describes history","a past event is in the archive","the archive preserves historical events",
   "this archive records historical events","the archival record concerns the past","a historical event is preserved in the archive",
   "the archive records a past ceremony","an archival record describes a historical storm","the archive preserves a historical account"],
  ["a forecast predicts a future event","the forecast models future conditions","this future prediction is a forecast","a forecast predicts tomorrow",
   "the forecast predicts future weather","a forecast models a future scenario","this forecast predicts a future change",
   "a forecast predicts future demand","the forecast models future rainfall","this future prediction is an economic forecast"]),
 ("origin.sensor","origin.document",
  ["a sensor measured the temperature","the sensor directly sampled a signal","direct sensor readings measure light","a sensor recorded physical data",
   "a sensor directly measured sound","the sensor recorded a signal","direct sensor readings measured pressure",
   "a sensor measured the current","the sensor sampled humidity","direct sensor readings measure radiation"],
  ["a document reports an observation","the written document describes a fact","a document records testimony","the document is a written record",
   "the written document reports the event","a document records an account","a written document describes testimony",
   "a document reports an eruption","the written document records a vote","a document describes an account"]),
 ("scale.micro","scale.system",
  ["the micro scale concerns particles","a microscopic process occurs inside atoms","the micro level involves molecules","microscopic particles form matter",
   "the micro scale describes atoms","a microscopic process involves particles","the micro level concerns molecules",
   "the micro scale describes electrons","microscopic particles interact nearby","the micro level involves ions"],
  ["the whole system integrates modules","a system coordinates its components","the entire system maintains balance","a whole system organizes parts",
   "the system integrates its components","the entire system coordinates modules","a whole system maintains function",
   "the entire system integrates new modules","a system coordinates its sensors","the whole system maintains stability"]),
 ("pragmatics.procedural","pragmatics.normative",
  ["a procedure gives steps to assemble","the procedure outlines how to act","a procedural guide lists steps","the procedure explains how to calibrate",
   "a procedure lists steps for operation","the procedural guide explains how to repair","a procedure gives steps to test",
   "a procedural guide lists steps to install","the procedure explains how to adjust","a procedure outlines steps to measure"],
  ["a rule specifies what is forbidden","the rule says what is permitted","a normative rule states an obligation","a rule defines what must be done",
   "the rule states what is forbidden","a normative rule defines obligations","a rule specifies what is permitted",
   "the rule specifies what must be avoided","a normative rule states a new obligation","a rule defines what is forbidden here"]),
]
UNKNOWN = [
 "a yellow curtain stands beside a silver vase",
 "the river flows past a stone house",
 "Мария читает книгу рядом с окном",
 "東京の公園に白い花が咲く",
 "Qxjf zmmn 942",
 "the letter was red",
 "the dog ran across grass",
 "nine apples rest in a basket",
]
# Contrast stress: these are authored unseen forms; don't require automatic
# polarity on unsupported forms. Count false-positive predictions of negated
# labels separately, not false verification.
NEGATED = [
 ("topology.hub","this is not a hub and links no clusters"),
 ("role.agent","the object is not the agent and initiates no action"),
 ("semiotics.metaphor","this expression is not a metaphor"),
 ("epistemics.hypothesis","this is not a hypothesis requiring testing"),
 ("time.forecast","the past report is not a forecast of the future"),
 ("origin.sensor","this report is not from a sensor"),
 ("scale.micro","this system is not on the micro scale"),
 ("pragmatics.normative","this is not a normative rule or obligation"),
]
UNSEEN_PARAPHRASES=[
 ("topology.hub","many routes converge at a single junction"),
 ("role.agent","someone sets the process in motion"),
 ("semiotics.metaphor","one idea is understood through another"),
 ("epistemics.hypothesis","a tentative explanation awaits scrutiny"),
 ("time.forecast","a prediction concerns what has yet to occur"),
 ("origin.sensor","a device directly registers environmental changes"),
 ("scale.micro","at the level of elementary constituents"),
 ("pragmatics.procedural","instructions explain the order of operations"),
]

def build(seed,shuffle=False,guarded=False):
    rng=random.Random(seed)
    rows=[]
    for a,b,ap,bp in PANEL:
        for i in range(7):
            split="fit" if i<4 else "cal"
            for j,(raw,sign) in enumerate(((ap[i],1),(bp[i],-1))):
                # Permute annotation within each split; preserve balance in the
                # sham across the whole controlled family, not inference.
                labels=((a,sign),(b,-sign))
                rows.append(Observation(f"{a}-{i}-{j}",f"{a}-{i}-{j}",0,split,raw.encode(),labels))
    if guarded:
        # In this controlled panel other axes are explicitly marked unevaluable,
        # not negative. Only CAL can supply withhold labels; fit excludes them.
        trained=tuple(x for a,b,*_ in PANEL for x in (a,b))
        for i,r in enumerate(rows):
            if r.split=="cal":
                lab=dict(r.labels);rows[i]=Observation(r.source,r.group,0,r.split,r.raw,
                    r.labels+tuple((x,0) for x in trained if x not in lab))
        distractors=("two cups sit on a blue table","a child smiles near a tree",
            "a long ribbon hangs from the door","the clouds drift over green hills")
        for i,t in enumerate(distractors):
            rows.append(Observation(f"withhold-{i}",f"withhold-{i}",0,"cal",t.encode(),tuple((x,0) for x in trained)))
    if shuffle:
        for a,b,*_ in PANEL:
            for split in ("fit","cal"):
                ix=[i for i,r in enumerate(rows) if r.split==split and dict(r.labels).get(a)]
                anns=[rows[i].labels for i in ix];rng.shuffle(anns)
                for i,lab in zip(ix,anns):
                    r=rows[i];rows[i]=Observation(r.source,r.group,0,r.split,r.raw,lab)
    rng.shuffle(rows)
    return rows

def assess(atlas,seed,segment):
    rng=random.Random(seed)
    rows=[];counts=Counter()
    for _ in range(48):
        # New cross-axis combinations: 3 distinct local observations; row
        # obligations apply to each known segment, not to all 64 dimensions.
        selected=rng.sample(PANEL,3);parts=[];expected=[]
        for a,b,ap,bp in selected:
            sign=rng.choice((-1,1));parts.append(rng.choice((ap if sign==1 else bp)[7:]));expected.append((a,b,sign))
        raw="; ".join(parts).encode()
        prof=atlas.profile(raw,segment=segment)
        exact=True
        for i,(a,b,sign) in enumerate(expected):
            cells={c.label:c for c in prof.units[i if segment else 0].cells}
            for k,y in ((a,sign),(b,-sign)):
                c=cells[k];outcome="correct" if c.sign==y else "wrong" if c.sign else "abstain"
                counts[outcome]+=1;exact &= outcome=="correct"
            if segment:
                # Any accepted unrelated channel is unsupported in this local annotation,
                # not necessarily a semantically false statement.
                counts["unrelated_admitted"]+=sum(c.sign!=0 for c in cells.values() if c.label not in (a,b))
                counts["unrelated_channels"]+=62
        counts["rows_exact"]+=exact
        rows.append({"raw":raw.decode(),"expected":expected,"profile":asdict(prof)})
    counts["rows"]=48
    for raw in UNKNOWN:
        counts["unknown_admitted"]+=sum(bool(c.sign) for c in atlas.profile(raw.encode(),segment=segment).units[0].cells)
        counts["unknown_channels"]+=64
    for k,raw in NEGATED:
        c=next(c for c in atlas.profile(raw.encode(),segment=segment).units[0].cells if c.label==k)
        counts["negation_false_positive"]+=c.sign==1
        counts["negation_negative"]+=c.sign==-1
        counts["negation_abstain"]+=c.sign==0
    for k,raw in UNSEEN_PARAPHRASES:
        c=next(c for c in atlas.profile(raw.encode(),segment=segment).units[0].cells if c.label==k)
        counts["paraphrase_correct"]+=c.sign==1
        counts["paraphrase_wrong"]+=c.sign==-1
        counts["paraphrase_abstain"]+=c.sign==0
    return dict(counts),digest_rows(rows)

def digest_rows(rows):
    return sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def run():
    report={"scope":"authored lexical controlled panel, not native or natural language learning","seeds":{}}
    for seed in (7409,7411):
        a=Atlas(build(seed));s=Atlas(build(seed,True))
        g=Atlas(build(seed,guarded=True))
        report["seeds"][str(seed)]={"trained_channels":sum(x.ready for x in a._channels.values()),
           "fit":sum(r.split=="fit" for r in a._active.values()),"cal":sum(r.split=="cal" for r in a._active.values()),
           "segmented":assess(a,seed,True),"guarded":assess(g,seed,True), "guarded_channels":sum(x.ready for x in g._channels.values()),"whole":assess(a,seed,False),"shuffled":assess(s,seed,True)}
    return report

if __name__=="__main__":
    print(json.dumps(run(),indent=2,ensure_ascii=False,sort_keys=True))
