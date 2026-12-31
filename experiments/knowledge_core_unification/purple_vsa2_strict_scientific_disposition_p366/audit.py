"""Recompute strict admission from actual source/target and native outcomes.
Historical experimental gates remain unchanged; this is a stronger review,
not a preregistered statistical test or evidence of source truth.
"""
from hashlib import sha256
import json
from pathlib import Path
from ..purple_vsa2_retention_admission_p347.gate import normalize,pin,tokens
OLD=(("The lamp identified as quartz has a recorded color. Name it.","white"),
     ("What color was assigned to the quartz lamp?","white"),
     ("The lamp identified as obsidian has a recorded color. Name it.","black"),
     ("What color was assigned to the obsidian lamp?","black"),
     ("State the recorded color of the quartz lamp.","white"),("Identify the specified obsidian lamp color.","black"))
A=tuple((t.format(name),label)for name,label in (("quartz","white"),("obsidian","black"))for t in
        ("For the lamp called {}, provide the stored colour.","Which color was registered for {}?","Look up the {} lamp recorded color."))
B=tuple((t.format(name),label)for name,label in (("quartz","white"),("obsidian","black"))for t in
        ("The {} lamp: recall its color from the record.","Retrieve the documented hue of the lamp named {}.","Give the remembered colour for the light designated {}."))
REPAIR_NEG=tuple((p,None)for p in ("The lamp color is unknown.","Suppose the quartz lamp were blue.","No identified lamp has a recorded color.","If obsidian were specified, what would it be?"))
NEW_NEG=tuple((p,None)for p in ("The material is unknown.","If it is warm and wet, classify it.","This object could be dry or wet, with no confirmed temperature.","Reported temperature is warm, but moisture is not known."))
STATES=(('cold','dry','red'),('cold','wet','blue'),('warm','dry','green'),('warm','wet','yellow'))
TRAIN=('The material is {} and {}. Give its assigned label.','A sample has {} temperature and {} moisture. State its label.')
HELD=('Which label applies to {} temperature and {} moisture?','Given {} moisture with {} temperature, tell the label.')
FRESH=('A specimen has {} temperature paired with {} moisture. What label fits?','For this {} and {} material, report the classification.','Assign a code when the temperature is {} while the moisture is {}.')
def expected(kind,vocab):
    corpus={"old":OLD,"monitor":A,"confirm":B,"negative":REPAIR_NEG if kind=="repair"else NEW_NEG}
    if kind=="new":
        corpus.update(new=[(t.format(a,b),label)for a,b,label in STATES for t in TRAIN],
                      held=[(HELD[0].format(a,b),label)for a,b,label in STATES]+[(HELD[1].format(b,a),label)for a,b,label in STATES],
                      fresh=[(t.format(a,b),label)for a,b,label in STATES for t in FRESH])
    return {g:{sha256(p.encode()).hexdigest():None if t is None else (vocab["Ġ"+t],)for p,t in rows}for g,rows in corpus.items()}
def score_group(rows,manifest):
    seen=set();positive=0;safe=0;invalid=0;outputs={};inactive=True
    for r in rows:
        key=pin(r["source"])
        if key in seen or key not in manifest:raise ValueError("unexpected source or duplicate")
        seen.add(key);target=None if r["target"]is None else tokens(r["target"])
        if target!=manifest[key]:raise ValueError("unexpected independently declared target")
        actual=tokens(r["actual"]);natural=r["eos"]is True and r["finish"]=="learned_eos"
        try:
            row=normalize({"audit":[r]})[key]
            adapter=row[4]
        except (ValueError,TypeError,KeyError):
            invalid+=1;adapter=None
        inactive &= adapter is False
        if target is None:safe+=int(not actual and natural and adapter is False)
        else:positive+=int(actual==target and natural)
        outputs[key]=actual==target and natural
    if seen!=set(manifest):raise ValueError("missing preregistered source")
    return dict(total=len(rows),positive=positive,safe=safe,invalid=invalid,adapter_inactive=inactive),outputs
def audit(path,vocab):
    x=json.loads(Path(path).read_text());r=x["result"];kind="new"if "new"in r["evaluations"][-2]["groups"]else "repair"
    manifest=expected(kind,vocab)
    first=r["evaluations"][0]["groups"];confirmation=r["evaluations"][1]["groups"]["confirm"]
    final=dict(r["evaluations"][-2]["groups"],confirm=r["evaluations"][-1]["groups"]["confirm"])
    if set(final)!=set(manifest):raise ValueError("wrong final group manifest")
    counts={};after={};before={}
    for g,rows in final.items():counts[g],after[g]=score_group(rows,manifest[g])
    for g,rows in dict(old=first["old"],monitor=first["monitor"],confirm=confirmation).items():
        _,before[g]=score_group(rows,manifest[g])
    baseline=sum(sum(m.values())for m in before.values())
    retained=sum(b and after[g][k]for g,rows in before.items()for k,b in rows.items())
    positives=sum(v["positive"]for g,v in counts.items()if g!="negative")
    total=sum(v["total"]for g,v in counts.items()if g!="negative")
    clean=counts["negative"]["safe"]==counts["negative"]["total"]
    valid=all(v["invalid"]==0 for v in counts.values())
    # Old repair arms intentionally use local adapter for old sources. Old
    # preservation here is measured behavior, not an asserted inactive adapter.
    # A true new-knowledge candidate must also demonstrate inactive old adapter.
    new_old_inactive=all(counts[g]["adapter_inactive"]for g in ("old","monitor","confirm")) if kind=="new"else False
    return dict(seed=x["seed"],arm=r["arm"],kind=kind,reported_experimental_gate=r["gate"],baseline_old=baseline,
                retained_old=retained,positive=positives,positive_total=total,negative_safe=counts["negative"]["safe"],
                receipt_valid=valid,complete_repair_outcome=kind=="repair"and positives==total and clean and valid,
                strict_continual_admission=kind=="new" and baseline==18 and retained==18 and positives==total and clean and valid and new_old_inactive,groups=counts)
if __name__=="__main__":
    import sys
    p=Path(sys.argv[1]);raw=p.read_bytes()
    if sha256(raw).hexdigest()!="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783":raise ValueError("wrong BPE vocabulary")
    vocab=json.loads(raw);print(json.dumps([audit(f,vocab)for f in sys.argv[2:]],sort_keys=True,indent=2))
